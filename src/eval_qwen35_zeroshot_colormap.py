"""
Same zero-shot magma-colormap experiment as eval_qwen_zeroshot_colormap.py,
but pointed at Qwen3.5-27B (a newer, dense, natively unified vision-language
model, released 2026-02) instead of Qwen3-VL-32B-Thinking.

Key differences from the Qwen3-VL loader:
- Model class is Qwen3_5ForConditionalGeneration (model_type "qwen3_5"),
  natively supported in transformers 5.2.0 -- no trust_remote_code needed.
- Its chat template actually honors enable_thinking (unlike our Qwen3-VL-32B-
  Thinking checkpoint, which ignored the flag) -- worth testing both ways.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
import matplotlib

from eval_ir_vlm_batch import parse_model_answer, schema_ok, normalize_schema
from eval_qwen_zeroshot_colormap import build_colormap_prompts, grayscale_as_rgb

QWEN35_CKPT = "Qwen/Qwen3.5-27B"


def load_qwen35(quantize: str = "4bit"):
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration, BitsAndBytesConfig

    processor = AutoProcessor.from_pretrained(QWEN35_CKPT)

    bnb_cfg = None
    if quantize == "4bit":
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4",
        )
    elif quantize == "8bit":
        bnb_cfg = BitsAndBytesConfig(load_in_8bit=True)

    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        QWEN35_CKPT, quantization_config=bnb_cfg, device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model.eval()
    print(f"Qwen3.5-27B loaded  quantize={quantize}")
    return model, processor


def colorize_ir(img_path: str, cmap_name: str) -> Image.Image:
    cmap = matplotlib.colormaps[cmap_name]
    gray = np.array(Image.open(img_path).convert("L")).astype(np.float32) / 255.0
    rgba = cmap(gray)
    rgb = (rgba[:, :, :3] * 255).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_dir", required=True)
    ap.add_argument("--stems_file", default=None)
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--out_metrics", required=True)
    ap.add_argument("--max_new_tokens", type=int, default=1536)
    ap.add_argument("--max_time", type=float, default=90.0)
    ap.add_argument("--enable_thinking", action="store_true")
    ap.add_argument("--mode", choices=["magma", "inferno", "grayscale"], default="magma")
    args = ap.parse_args()

    os.makedirs(Path(args.out_jsonl).parent, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.stems_file:
        with open(args.stems_file) as f:
            stems = [l.strip() for l in f if l.strip()]
    else:
        stems = sorted(Path(f).stem for f in os.listdir(args.img_dir)
                        if f.lower().endswith((".jpg", ".jpeg", ".png")))

    print(f"device={device}  n_images={len(stems)}  mode={args.mode}")

    model, processor = load_qwen35(quantize="4bit")

    if args.mode == "grayscale":
        from eval_qwen_zeroshot_colormap import GRAYSCALE_SYSTEM_PROMPT, GRAYSCALE_USER_PROMPT
        prep_image = grayscale_as_rgb
        SYSTEM_PROMPT, USER_PROMPT = GRAYSCALE_SYSTEM_PROMPT, GRAYSCALE_USER_PROMPT
    else:
        prep_image = lambda p, _name=args.mode: colorize_ir(p, _name)
        SYSTEM_PROMPT, USER_PROMPT = build_colormap_prompts(args.mode)

    n_parse = n_schema = n_horizon = 0
    lat = []

    with open(args.out_jsonl, "w", encoding="utf-8") as fout:
        for i, stem in enumerate(stems, 1):
            img_path = os.path.join(args.img_dir, f"{stem}.jpg")
            if not os.path.isfile(img_path):
                img_path = os.path.join(args.img_dir, f"{stem}.png")
            color_img = prep_image(img_path)

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "image"},
                    {"type": "text", "text": USER_PROMPT},
                ]},
            ]
            chat_text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=args.enable_thinking,
            )
            inputs = processor(text=[chat_text], images=[color_img], return_tensors="pt")
            inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                      for k, v in inputs.items()}

            t0 = time.time()
            with torch.no_grad():
                out_ids = model.generate(
                    **inputs, max_new_tokens=args.max_new_tokens,
                    max_time=args.max_time, do_sample=False,
                )
            dt = time.time() - t0
            lat.append(dt)

            answer = processor.tokenizer.decode(
                out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True,
            ).strip()

            rec = {"file": f"{stem}.jpg", "answer": answer, "latency_s": dt}
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

            parsed = parse_model_answer(answer)
            parse_ok = parsed is not None
            n_parse += int(parse_ok)
            s_ok = False
            if parsed is not None:
                s_ok = schema_ok(parsed) or schema_ok(normalize_schema(parsed))
                n_schema += int(s_ok)
                hy = parsed.get("horizon_y")
                if isinstance(hy, (int, float)) and 0.0 <= float(hy) <= 1.0:
                    n_horizon += 1

            print(f"[{i:3d}/{len(stems)}] {stem}  parse={parse_ok}  schema={s_ok}  "
                  f"lat={dt:.1f}s  avg_lat={sum(lat)/len(lat):.1f}s", flush=True)

    total = len(stems)
    metrics = {
        "n_samples": total,
        "parse_rate": n_parse / max(total, 1),
        "schema_rate": n_schema / max(total, 1),
        "horizon_inrange_rate": n_horizon / max(total, 1),
        "avg_latency_s": sum(lat) / max(len(lat), 1),
        "model": QWEN35_CKPT,
        "mode": args.mode,
        "enable_thinking": args.enable_thinking,
    }
    with open(args.out_metrics, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("\n=== Done ===")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
