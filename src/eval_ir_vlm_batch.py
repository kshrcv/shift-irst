import os
import re
import json
import time
import random
import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from train_ir_vlm import (
    QWEN_CKPT,
    IR_IMG_SIZE,
    SYSTEM_PROMPT,
    USER_PROMPT,
    load_ir_encoder,
    IRVisionAdapter,
    load_qwen,
    patch_model,
    _set_ir_batch,
    _extract_json,
)


REQUIRED_TOP_KEYS = ["horizon_y", "scene", "conditions", "regions", "vessels"]
REQUIRED_REGION_KEYS = ["sky", "sea", "coast", "land"]


def load_gt_json(cache_dir: str, stem: str):
    txt_path = os.path.join(cache_dir, f"{stem}_desc.txt")
    if not os.path.isfile(txt_path):
        return None
    with open(txt_path, encoding="utf-8") as f:
        text = f.read()
    raw = _extract_json(text)
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None


def schema_ok(obj):
    if not isinstance(obj, dict):
        return False
    for k in REQUIRED_TOP_KEYS:
        if k not in obj:
            return False
    regions = obj.get("regions")
    if not isinstance(regions, dict):
        return False
    for rk in REQUIRED_REGION_KEYS:
        if rk not in regions:
            return False
    if not isinstance(obj.get("vessels"), list):
        return False
    return True


def _valid_bbox4(v):
    if not isinstance(v, list) or len(v) != 4:
        return False
    try:
        x1, y1, x2, y2 = [float(x) for x in v]
    except Exception:
        return False
    if not (0.0 <= x1 <= 1.0 and 0.0 <= y1 <= 1.0 and 0.0 <= x2 <= 1.0 and 0.0 <= y2 <= 1.0):
        return False
    if x2 <= x1 or y2 <= y1:
        return False
    return True


def normalize_schema(obj):
    """Return a schema-normalized JSON dict for stable downstream use."""
    if not isinstance(obj, dict):
        obj = {}

    out = {}

    # horizon_y
    hy = obj.get("horizon_y", 0.5)
    try:
        hy = float(hy)
    except Exception:
        hy = 0.5
    hy = max(0.0, min(1.0, hy))
    out["horizon_y"] = hy

    # scene / conditions
    scene = obj.get("scene", "unknown")
    out["scene"] = str(scene) if scene is not None else "unknown"
    cond = obj.get("conditions", "")
    out["conditions"] = str(cond) if cond is not None else ""

    # regions
    regions = obj.get("regions", {})
    if not isinstance(regions, dict):
        regions = {}
    norm_regions = {}
    for k in REQUIRED_REGION_KEYS:
        rv = regions.get(k, None)
        norm_regions[k] = [float(x) for x in rv] if _valid_bbox4(rv) else None
    out["regions"] = norm_regions

    # vessels
    vessels = obj.get("vessels", [])
    if not isinstance(vessels, list):
        vessels = []
    norm_vessels = []
    for i, v in enumerate(vessels, 1):
        if not isinstance(v, dict):
            continue
        bbox = v.get("bbox")
        if not _valid_bbox4(bbox):
            continue
        vid = v.get("id", i)
        try:
            vid = int(vid)
        except Exception:
            vid = i
        norm_vessels.append({
            "id": vid,
            "bbox": [float(x) for x in bbox],
            "identity": str(v.get("identity", "vessel")),
            "note": str(v.get("note", "")),
        })
    out["vessels"] = norm_vessels

    return out


def extract_first_json_object(text: str):
    """Return the first balanced JSON object found in text, else None."""
    start = text.find("{")
    if start < 0:
        return None

    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue

        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def parse_model_answer(answer: str):
    """Parse model answer robustly and return best dict candidate or None."""
    # Strip Qwen3 thinking block: real JSON is after </think>
    if "</think>" in answer:
        answer = answer.split("</think>", 1)[1].strip()

    candidates = []

    # 1) raw full text
    candidates.append(answer.strip())

    # 2) first balanced {...}
    first_obj = extract_first_json_object(answer)
    if first_obj:
        candidates.append(first_obj)

    # 3) answer starts with " (forced { was in input_ids, already prepended by caller)
    if answer.startswith('"'):
        wrapped = "{" + answer
        if not wrapped.rstrip().endswith("}"):
            wrapped += "}"
        candidates.append(wrapped)

    # Try parsing all and choose the richest dict (most keys).
    parsed_dicts = []
    for c in candidates:
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                parsed_dicts.append(obj)
        except Exception:
            continue

    if not parsed_dicts:
        return None

    parsed_dicts.sort(key=lambda d: len(d.keys()), reverse=True)
    return parsed_dicts[0]


def build_generate_inputs(processor, device):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": USER_PROMPT},
            ],
        },
    ]
    dummy_rgb = Image.new("RGB", (IR_IMG_SIZE, IR_IMG_SIZE), color=128)

    # Training targets are rendered (via apply_chat_template with a plain-string
    # assistant turn) as "...<|im_start|>assistant\n<think>\n\n</think>\n\n{json}...".
    # The default add_generation_prompt=True boundary is exactly a prefix of that
    # ("...assistant\n<think>\n"), leaving an *open* think tag for the model to fill
    # in with real reasoning -- but the LoRA (small rank, ~150 examples, teacher-forced
    # only) doesn't reliably suppress the 32B base model's strong free-running "think
    # out loud" prior from an open tag, so it drifts into long verbose reasoning and
    # gets cut off by max_time/max_new_tokens before ever reaching "{". Forcing only a
    # bare "{" right after the open tag (the original approach) avoids that, but skips
    # the "\n</think>\n\n" the model actually learned, so it isn't reliably in "answer
    # mode" -- it sometimes free-associates a JSON while still conceptually "thinking",
    # then still emits a genuine </think> per training habit, then starts a second,
    # budget-truncated JSON afterwards.
    # Fix: force the exact continuation "\n</think>\n\n{" so the token context exactly
    # matches what appeared right before the JSON at training time.
    chat_text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    inputs = processor(
        text=[chat_text],
        images=[dummy_rgb],
        return_tensors="pt",
    )
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}

    forced_ids = processor.tokenizer.encode("\n</think>\n\n{", add_special_tokens=False)
    if forced_ids:
        forced = torch.tensor([forced_ids], dtype=inputs["input_ids"].dtype, device=device)
        inputs["input_ids"] = torch.cat([inputs["input_ids"], forced], dim=1)
        ones = torch.ones((inputs["attention_mask"].shape[0], forced.shape[1]),
                          dtype=inputs["attention_mask"].dtype,
                          device=device)
        inputs["attention_mask"] = torch.cat([inputs["attention_mask"], ones], dim=1)

    return inputs


def main():
    ap = argparse.ArgumentParser(description="Batch eval for IR-adapted Qwen3-VL")
    ap.add_argument("--img_dir", default="infrared")
    ap.add_argument("--cache_dir", default="vlm_desc")
    ap.add_argument("--adapter_ckpt", default="checkpoints/ir_vlm/best_stage2.pth")
    ap.add_argument("--mae_ckpt", default="checkpoints/best.pth")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--max_time", type=float, default=12.0,
                    help="sample 당 generation 최대 시간(초)")
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--out_jsonl", default="results/ir_vlm_stage2_eval_500.jsonl")
    ap.add_argument("--out_metrics", default="results/ir_vlm_stage2_eval_500_metrics.json")
    ap.add_argument("--input_jsonl", default=None,
                    help="기존 결과 jsonl 재평가 모드(재추론 없이 metrics만 계산)")
    args = ap.parse_args()

    os.makedirs(Path(args.out_jsonl).parent, exist_ok=True)
    os.makedirs(Path(args.out_metrics).parent, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Postprocess-only mode: recompute metrics from existing JSONL ───────
    if args.input_jsonl:
        total = 0
        n_parse = 0
        n_schema_raw = 0
        n_schema_norm = 0
        n_horizon_raw = 0
        n_horizon_norm = 0
        n_gt = 0
        n_scene_match_raw = 0
        n_scene_match_norm = 0
        h_abs_raw = 0.0
        h_abs_norm = 0.0

        with open(args.input_jsonl, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                total += 1
                rec = json.loads(line)
                fname = rec.get("file", "")
                stem = Path(fname).stem if fname else None
                answer = rec.get("answer", "")

                parsed = parse_model_answer(answer)
                if parsed is None:
                    continue
                n_parse += 1

                raw_ok = schema_ok(parsed)
                if raw_ok:
                    n_schema_raw += 1
                hy_raw = parsed.get("horizon_y")
                if isinstance(hy_raw, (int, float)) and 0.0 <= float(hy_raw) <= 1.0:
                    n_horizon_raw += 1

                norm = normalize_schema(parsed)
                if schema_ok(norm):
                    n_schema_norm += 1
                hy_norm = norm.get("horizon_y")
                if isinstance(hy_norm, (int, float)) and 0.0 <= float(hy_norm) <= 1.0:
                    n_horizon_norm += 1

                if stem:
                    gt = load_gt_json(args.cache_dir, stem)
                else:
                    gt = None
                if gt is not None:
                    n_gt += 1
                    if parsed.get("scene") == gt.get("scene"):
                        n_scene_match_raw += 1
                    if norm.get("scene") == gt.get("scene"):
                        n_scene_match_norm += 1

                    gt_h = gt.get("horizon_y")
                    pr_h_raw = parsed.get("horizon_y")
                    pr_h_norm = norm.get("horizon_y")
                    if isinstance(gt_h, (int, float)) and isinstance(pr_h_raw, (int, float)):
                        h_abs_raw += abs(float(gt_h) - float(pr_h_raw))
                    if isinstance(gt_h, (int, float)) and isinstance(pr_h_norm, (int, float)):
                        h_abs_norm += abs(float(gt_h) - float(pr_h_norm))

        metrics = {
            "n_samples": total,
            "parse_rate": n_parse / max(total, 1),
            "schema_rate_raw": n_schema_raw / max(total, 1),
            "schema_rate_normalized": n_schema_norm / max(total, 1),
            "horizon_inrange_rate_raw": n_horizon_raw / max(total, 1),
            "horizon_inrange_rate_normalized": n_horizon_norm / max(total, 1),
            "gt_overlap_count": n_gt,
            "scene_match_rate_on_gt_raw": (n_scene_match_raw / n_gt) if n_gt > 0 else None,
            "scene_match_rate_on_gt_normalized": (n_scene_match_norm / n_gt) if n_gt > 0 else None,
            "horizon_mae_on_gt_raw": (h_abs_raw / n_gt) if n_gt > 0 else None,
            "horizon_mae_on_gt_normalized": (h_abs_norm / n_gt) if n_gt > 0 else None,
            "source_jsonl": args.input_jsonl,
        }
        with open(args.out_metrics, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        print("\n=== Postprocess Done ===", flush=True)
        print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
        print(f"saved: {args.out_metrics}", flush=True)
        return

    print(f"device={device}", flush=True)

    # Load model stack
    ir_encoder = load_ir_encoder(args.mae_ckpt).to(device)
    ir_adapter = IRVisionAdapter(ir_encoder).to(device)

    st = torch.load(args.adapter_ckpt, map_location=device, weights_only=True)
    if "adapter" in st:
        ir_adapter.load_state_dict(st["adapter"], strict=False)
    else:
        ir_adapter.load_state_dict(st, strict=False)
    ir_adapter.eval()

    qwen_model, processor = load_qwen(QWEN_CKPT, quantize="4bit")
    patch_model(qwen_model, ir_adapter)
    qwen_model.eval()

    tf = transforms.Compose([
        transforms.Resize((IR_IMG_SIZE, IR_IMG_SIZE), interpolation=Image.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])

    all_imgs = sorted([f for f in os.listdir(args.img_dir)
                       if f.lower().endswith((".jpg", ".jpeg", ".png"))])
    random.seed(args.seed)
    selected = all_imgs if args.n >= len(all_imgs) else random.sample(all_imgs, args.n)
    selected = sorted(selected)

    base_inputs = build_generate_inputs(processor, device)

    total = len(selected)
    n_parse = 0
    n_schema = 0
    n_schema_norm = 0
    n_horizon_inrange = 0
    n_horizon_inrange_norm = 0
    n_gt = 0
    n_scene_match = 0
    horizon_abs_sum = 0.0
    lat = []

    with open(args.out_jsonl, "w", encoding="utf-8") as fout:
        for i, fname in enumerate(selected, 1):
            stem = Path(fname).stem
            img_pil = Image.open(os.path.join(args.img_dir, fname)).convert("L")
            ir_tensor = tf(img_pil).unsqueeze(0).to(device, dtype=torch.bfloat16)

            _set_ir_batch(qwen_model, ir_tensor)
            t0 = time.time()
            with torch.no_grad():
                out_ids = qwen_model.generate(
                    **base_inputs,
                    max_new_tokens=args.max_new_tokens,
                    max_time=args.max_time,
                    do_sample=False,
                )
            dt = time.time() - t0
            lat.append(dt)

            # Prepend the forced "{" (part of the forced "\n</think>\n\n{" prefix
            # baked into base_inputs by build_generate_inputs) that isn't in the
            # newly-generated token span.
            answer = "{" + processor.tokenizer.decode(
                out_ids[0][base_inputs["input_ids"].shape[1]:],
                skip_special_tokens=True,
            ).strip()

            parsed = None
            parse_ok = False
            schema_is_ok = False
            schema_norm_ok = False
            h_ok = False
            h_norm_ok = False
            scene_match = None
            scene_match_norm = None
            horizon_abs = None
            horizon_abs_norm = None

            try:
                parsed = parse_model_answer(answer)
                if parsed is None:
                    raise ValueError("no parseable JSON object")
                parse_ok = True
                n_parse += 1

                schema_is_ok = schema_ok(parsed)
                if schema_is_ok:
                    n_schema += 1

                hy = parsed.get("horizon_y", None)
                if isinstance(hy, (int, float)) and 0.0 <= float(hy) <= 1.0:
                    h_ok = True
                    n_horizon_inrange += 1

                norm = normalize_schema(parsed)
                schema_norm_ok = schema_ok(norm)
                if schema_norm_ok:
                    n_schema_norm += 1
                hy2 = norm.get("horizon_y", None)
                if isinstance(hy2, (int, float)) and 0.0 <= float(hy2) <= 1.0:
                    h_norm_ok = True
                    n_horizon_inrange_norm += 1

                gt = load_gt_json(args.cache_dir, stem)
                if gt is not None:
                    n_gt += 1
                    gt_scene = gt.get("scene")
                    pr_scene = parsed.get("scene")
                    scene_match = bool(gt_scene == pr_scene)
                    if scene_match:
                        n_scene_match += 1

                    pr_scene_norm = norm.get("scene")
                    scene_match_norm = bool(gt_scene == pr_scene_norm)

                    gt_h = gt.get("horizon_y")
                    pr_h = parsed.get("horizon_y")
                    if isinstance(gt_h, (int, float)) and isinstance(pr_h, (int, float)):
                        horizon_abs = abs(float(gt_h) - float(pr_h))
                        horizon_abs_sum += horizon_abs
                    pr_h2 = norm.get("horizon_y")
                    if isinstance(gt_h, (int, float)) and isinstance(pr_h2, (int, float)):
                        horizon_abs_norm = abs(float(gt_h) - float(pr_h2))
            except Exception:
                pass

            rec = {
                "file": fname,
                "latency_s": round(dt, 3),
                "parse_ok": parse_ok,
                "schema_ok": schema_is_ok,
                "schema_ok_normalized": schema_norm_ok,
                "horizon_in_range": h_ok,
                "horizon_in_range_normalized": h_norm_ok,
                "scene_match_gt": scene_match,
                "scene_match_gt_normalized": scene_match_norm,
                "horizon_abs_err_gt": horizon_abs,
                "horizon_abs_err_gt_normalized": horizon_abs_norm,
                "answer": answer,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

            if i == 1 or i % args.log_every == 0 or i == total:
                avg_lat = sum(lat) / len(lat)
                eta = avg_lat * (total - i)
                print(
                    f"[{i:4d}/{total}] parse={n_parse}/{i} schema={n_schema}/{i} "
                    f"norm_schema={n_schema_norm}/{i} avg_lat={avg_lat:.2f}s eta={eta/60:.1f}m",
                    flush=True,
                )

    metrics = {
        "n_samples": total,
        "parse_rate": n_parse / max(total, 1),
        "schema_rate": n_schema / max(total, 1),
        "schema_rate_normalized": n_schema_norm / max(total, 1),
        "horizon_inrange_rate": n_horizon_inrange / max(total, 1),
        "horizon_inrange_rate_normalized": n_horizon_inrange_norm / max(total, 1),
        "avg_latency_s": (sum(lat) / len(lat)) if lat else None,
        "gt_overlap_count": n_gt,
        "scene_match_rate_on_gt": (n_scene_match / n_gt) if n_gt > 0 else None,
        "horizon_mae_on_gt": (horizon_abs_sum / n_gt) if n_gt > 0 else None,
        "adapter_ckpt": args.adapter_ckpt,
        "mae_ckpt": args.mae_ckpt,
    }

    with open(args.out_metrics, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("\n=== Done ===", flush=True)
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    print(f"saved: {args.out_jsonl}", flush=True)
    print(f"saved: {args.out_metrics}", flush=True)


if __name__ == "__main__":
    main()
