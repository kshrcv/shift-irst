"""
Far-range VLM verifier (2026-11-06): LoRA-tune Qwen3-VL-8B-Instruct on the
far_pool.py candidates (detector 0.1-0.42 + background-removed residual peaks
that no detection covers, geometry-prefiltered), trained on IR1000 train
(video-grouped OOF detector), selected on IR1000 val, evaluated on IR1000
test and the receding-vessel videos (never seen). Adapted from
finetune_tierb_vlm_v2.py; negatives are subsampled to NEG_PER_EPOCH per epoch
(redrawn each epoch).

Inputs: context (horizon = red edge ticks, other confident detections cyan),
detail x8 raw|stretched (same ticks), and the evidence as text:
  --evidence full    geometry (sea-horizon range / height or position),
                     thermal contrast, horizon background (land strip vs
                     open sky), relation (containment), DETECTOR SCORE
  --evidence nodet   the same without the detector score (VLM's own share)
  --evidence none    images only
Output: a single yes/no token, P(yes) from the logits (decision stage; the
evidence report is the next stage).

  python finetune_tierb_vlm_v2.py --evidence full --seed 0 --out_dir checkpoints/tierb_vlm2_full_s0
  python finetune_tierb_vlm_v2.py --predict --evidence full --lora_weights <dir>/best_lora_weights_only.pt
      --pool test --out_jsonl results/tierb_vlm2/full_seed0_test.jsonl
"""
import argparse
import json
import math
import os
import random
import time

import torch
from PIL import Image
from torch.amp import autocast

from finetune_context_verifier import eval_metrics, yes_no_ids
from train_ir_vlm import load_qwen, apply_lora, _unique_trainable_params

CKPT = ("~/.cache/huggingface/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/"
        "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b")
IN_DIR = "results/far_inputs"
NEG_PER_EPOCH = 2000
TRAIN_POOL = "irtrain"
VIEWS = ["context", "detail"]
SYSTEM_PROMPT = (
    "You verify candidate detections in maritime long-wave infrared (thermal) surveillance video. "
    "Images are grayscale thermal renders: BRIGHT = HOT. The camera is about 5 m above the sea. "
    "The candidates here are SMALL objects near the horizon: either detections the detector is unsure about, or "
    "faint background-removed peaks the detector did not propose at all. "
    "Targets: distant vessels, including small, faint and clustered ones (each vessel separately). "
    "Not targets: fragments of a vessel that is already detected (a part of a larger ship), bumps of "
    "land or cloud along the horizon, fixed structures, buoys and lights, waves, glint and noise."
)
VIEW_TEXT = {
    "context": "Image {n} (context): wide crop, candidate inside the green corner brackets; cyan boxes are other "
               "detections the detector is already confident about; the red ticks at the left and right edges mark "
               "the estimated sea horizon.",
    "detail": "Image {n} (detail): the candidate magnified x8; left raw, right contrast-stretched; red edge ticks = "
              "sea horizon.",
}


def meas_text(m, det=True):
    if m["position"] == "below":
        geo = (f"its bottom is {m['dy']:.1f} px below the sea horizon -> on the water about "
               f"{m['range_m'] / 1000:.1f} km away, apparent height about {m['height_m']:.1f} m")
    elif m["position"] == "on":
        geo = (f"its bottom lies on the sea horizon ({m['dy']:+.1f} px) -> beyond about "
               f"{m['range_min_m'] / 1000:.1f} km, apparent height at least {m['height_min_m']:.1f} m")
    else:
        geo = (f"its bottom is {-m['dy']:.1f} px ABOVE the sea horizon -> it does not stand on the visible sea "
               f"surface")
    if m["hz_band_step"] is None:
        bg = "horizon background: not measurable here"
    else:
        bg = (f"horizon background in the neighbouring columns: the band just above the sea horizon is "
              f"{m['hz_band_step']:+.0f} gray levels vs the sky above it (large positive = warm land / coast "
              f"strip, near zero or negative = open sky), column roughness {m['hz_band_rough']:.0f}")
    lines = [f"- size {m['w']:.0f} x {m['h']:.0f} px; {geo}.",
             f"- thermal contrast: peak vs the same rows left and right {m['strip_contrast']:+.0f} gray levels "
             f"(robust z {m['strip_z']:+.1f}); mean vs the surrounding ring {m['ring_contrast']:+.0f}.",
             f"- {bg}.",
             f"- relation: {100 * m['containment']:.0f}% of the box lies inside a more confident detection; "
             f"{m['n_detections_near']} confident detection(s) nearby."]
    if m.get("source") == "res":
        lines.append(f"- source: a background-removed peak (each row minus its running median) of robust z "
                     f"{m['res_z']:.1f}; the detector did not propose this object.")
    else:
        lines.append(f"- source: a detector proposal; background-removed peak z inside it {m['res_z']:.1f}.")
    if det:
        lines.append(f"- detector (RT-DETR) confidence for this candidate: {m['det_score']:.2f}.")
    return ("Evidence (computed from the frame; camera about 5 m above the sea, 0.68 mrad per pixel):\n"
            + "\n".join(lines))


def user_prompt(r, text):
    lines = [VIEW_TEXT[v].format(n=i + 1) for i, v in enumerate(VIEWS)]
    if text != "none":
        lines.append(meas_text(r["meas"], det=(text == "full")))
    return "\n".join(lines) + "\n\nIs the candidate a distant vessel (a separate target)? Answer yes or no."


def load_manifest(pool, split=None):
    rows = [json.loads(l) for l in open(f"{IN_DIR}/{pool}_manifest.jsonl")]
    return [r for r in rows if split is None or r["split"] == split]


def build_inputs(processor, device, pool, r, text, answer=None):
    images = [Image.open(f"{IN_DIR}/{pool}/{r['id']}_{v}.png").convert("RGB") for v in VIEWS]
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [{"type": "image"} for _ in images] +
                                            [{"type": "text", "text": user_prompt(r, text)}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    full = prompt + (answer + processor.tokenizer.eos_token if answer is not None else "")
    inputs = processor(text=[full], images=images, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
    if answer is None:
        return inputs, None
    n_prompt = processor(text=[prompt], images=images, return_tensors="pt")["input_ids"].shape[1]
    labels = inputs["input_ids"].clone()
    labels[0, :n_prompt] = -100
    return inputs, labels


@torch.no_grad()
def predict_rows(model, processor, device, pool, rows, text, log=print):
    model.eval()
    y_id, n_id = yes_no_ids(processor.tokenizer)
    out = []
    for i, r in enumerate(rows, 1):
        inputs, _ = build_inputs(processor, device, pool, r, text)
        with autocast("cuda", dtype=torch.bfloat16):
            logits = model(**inputs).logits[0, -1].float()
        p = torch.softmax(torch.stack([logits[y_id], logits[n_id]]), 0)[0].item()
        out.append({"id": r["id"], "file": r["file"], "box": r["box"], "label": r["label"], "score": r["score"],
                    "src": r["src"], "p_vessel": p})
        if i % 100 == 0:
            log(f"  predicted {i}/{len(rows)}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evidence", dest="text", default="full", choices=["full", "nodet", "none"])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default="checkpoints/tierb_vlm")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--predict", action="store_true")
    ap.add_argument("--lora_weights", default=None)
    ap.add_argument("--pool", default="test")
    ap.add_argument("--out_jsonl", default=None)
    args = ap.parse_args()
    device = torch.device("cuda")
    log = lambda m: print(m, flush=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model, processor = load_qwen(CKPT, quantize="none")
    apply_lora(model, torch.nn.Module(), lora_r=args.lora_r)

    if args.predict:
        state = torch.load(args.lora_weights, map_location="cpu")
        missing = model.load_state_dict(state, strict=False)
        assert not missing.unexpected_keys, missing.unexpected_keys[:5]
        rows = load_manifest(args.pool, "val" if args.pool == TRAIN_POOL else None)
        preds = predict_rows(model, processor, device, args.pool, rows, args.text, log=log)
        os.makedirs(os.path.dirname(args.out_jsonl), exist_ok=True)
        with open(args.out_jsonl, "w") as f:
            for p in preds:
                f.write(json.dumps(p) + "\n")
        auc, nll, acc = eval_metrics(preds)
        log(f"{args.pool}: n={len(preds)} AUC={auc:.3f} NLL={nll:.3f} acc={acc:.3f} -> {args.out_jsonl}")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    train, val = load_manifest(TRAIN_POOL, "train"), load_manifest(TRAIN_POOL, "val")
    if args.limit:
        train, val = train[:args.limit], val[:max(20, args.limit // 5)]
    log(f"text={args.text} seed={args.seed} train {len(train)} ({sum(r['label'] for r in train)} pos) "
        f"val {len(val)} ({sum(r['label'] for r in val)} pos)")
    params = _unique_trainable_params(model)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    n_steps = math.ceil(len(train) / args.grad_accum) * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=args.lr * 0.1)
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, tot = time.time(), 0.0
        pos = [r for r in train if r["label"]]
        neg = [r for r in train if not r["label"]]
        order = pos + random.sample(neg, min(NEG_PER_EPOCH, len(neg)))
        random.shuffle(order)
        opt.zero_grad()
        for step, r in enumerate(order, 1):
            inputs, labels = build_inputs(processor, device, TRAIN_POOL, r, args.text, answer="yes" if r["label"] else "no")
            with autocast("cuda", dtype=torch.bfloat16):
                loss = model(**inputs, labels=labels).loss
            (loss / args.grad_accum).backward()
            tot += loss.item()
            if step % args.grad_accum == 0 or step == len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad()
                sched.step()
            if step % 100 == 0:
                log(f"  [{step}/{len(order)}] loss={tot / step:.4f}")
        preds = predict_rows(model, processor, device, TRAIN_POOL, val, args.text, log=log)
        auc, nll, acc = eval_metrics(preds)
        log(f"Epoch {epoch}/{args.epochs} train_loss={tot / len(order):.4f} val AUC={auc:.3f} NLL={nll:.3f} "
            f"acc={acc:.3f} {time.time() - t0:.0f}s")
        if auc > best:
            best = auc
            torch.save({k: v for k, v in model.state_dict().items() if "lora_" in k},
                       f"{args.out_dir}/best_lora_weights_only.pt")
            log(f"  -> saved best (val AUC {auc:.3f})")
    log(f"done. best val AUC {best:.3f}")


if __name__ == "__main__":
    main()
