"""
Context-reasoning verifier, step 2 (2026-11-04): LoRA-tune Qwen3-VL-32B to
judge ambiguous-band candidates from the three context images rendered by
render_context_inputs.py (scene / detail raw|stretched / temporal strip).

Differences from TIDE (finetune_evidence_hybrid_verifier.py), each motivated
by an experiment:
  - NO evidence text and NO detector score in the prompt: the counterfactual
    study showed TIDE's decision followed the prompt text, not the image.
    Here the image is the only input; the detector score enters later, in a
    score fusion fit on held-out data (analyze_context_verifier.py).
  - Trained on the out-of-fold candidate band (images the detector never saw;
    labels audited), not on in-sample candidates of the detector's own
    training images.
  - Output is a single yes/no token; P(yes) is read from the next-token
    logits, so it can be fused as a probability. Categories / explanations
    are not trained (no category labels exist for the negatives).

  --views picks the image subset (ablation: scene / scene,detail / all three).

Train:   python finetune_context_verifier.py --seed 42 --out_dir checkpoints/context_verifier_seed42
Predict: python finetune_context_verifier.py --predict --lora_weights <dir>/best_lora_weights_only.pt
             --pool test --out_jsonl results/context_verifier/<name>_test.jsonl
"""
import argparse
import json
import math
import os
import random
import time

import torch
from PIL import Image, ImageOps
from torch.amp import GradScaler, autocast

from train_ir_vlm import load_qwen, QWEN_CKPT, apply_lora, _unique_trainable_params

CTX_DIR = "results/context_inputs"
VIEW_TEXT = {
    "scene": "Image {n} (scene): the full thermal frame, the candidate outlined in green. Use it for location and "
             "distance: horizon, shoreline, harbour, bridges, image border, other ships.",
    "detail": "Image {n} (detail): a magnified crop around the candidate; left half raw, right half contrast-"
              "stretched so faint targets become visible. Compare the candidate with its surrounding background.",
    "temporal": "Image {n} (temporal): the same crop at -1 s, -0.5 s, 0, +0.5 s, +1 s (camera motion compensated; "
                "black tiles = frame unavailable). A vessel persists; waves, glint and spray change or vanish.",
}
SYSTEM_PROMPT = (
    "You verify candidate detections in maritime long-wave infrared (thermal) surveillance video. "
    "Images are grayscale thermal renders: BRIGHT = HOT. The task is to detect DISTANT vessels only "
    "(at or near the horizon or well out at sea, including small, faint, clustered, or border-cut ones). "
    "Not targets: vessels close to the camera, fixed structures (bridge, pier, breakwater, buoy, building), "
    "land / shoreline, sea clutter (waves, glint, spray, wakes), fragments of a vessel, and empty background."
)


def user_prompt(views):
    lines = [VIEW_TEXT[v].format(n=i + 1) for i, v in enumerate(views)]
    return "\n".join(lines) + "\n\nIs the outlined candidate a distant vessel? Answer yes or no."


def load_manifest(pool, split=None):
    rows = [json.loads(l) for l in open(f"{CTX_DIR}/{pool}_manifest.jsonl")]
    return [r for r in rows if split is None or r["split"] == split]


def load_images(pool, rid, views, flip=False):
    imgs = [Image.open(f"{CTX_DIR}/{pool}/{rid}_{v}.png").convert("RGB") for v in views]
    if flip:  # mirror every view consistently (temporal tiles also reverse order: harmless, symmetric in time)
        imgs = [ImageOps.mirror(im) for im in imgs]
    return imgs


def build_inputs(processor, device, images, views, answer=None):
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [{"type": "image"} for _ in images] +
                                            [{"type": "text", "text": user_prompt(views)}]}]
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=answer is None)
    # The Qwen3-VL template renders the assistant turn as "<think>\n\n</think>\n\n<answer>"; the
    # generation prompt stops at "<think>\n". Close the empty think block so the next token is the
    # answer, exactly where training supervises it.
    if answer is None and text.endswith("<think>\n"):
        text += "\n</think>\n\n"
    inputs = processor(text=[text], images=images, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
    if answer is None:
        return inputs, None
    tok = processor.tokenizer
    marker = tok.encode("</think>\n\n", add_special_tokens=False)
    ids = inputs["input_ids"][0].tolist()
    start = next(i + len(marker) for i in range(len(ids) - len(marker), -1, -1) if ids[i:i + len(marker)] == marker)
    labels = inputs["input_ids"].clone()
    labels[0, :start] = -100
    return inputs, labels


def yes_no_ids(tok):
    return tok.encode("yes", add_special_tokens=False)[0], tok.encode("no", add_special_tokens=False)[0]


@torch.no_grad()
def predict_rows(model, processor, device, pool, rows, views, log_every=100, log=print):
    model.eval()
    y_id, n_id = yes_no_ids(processor.tokenizer)
    out = []
    for i, r in enumerate(rows, 1):
        inputs, _ = build_inputs(processor, device, load_images(pool, r["id"], views), views)
        with autocast("cuda", dtype=torch.bfloat16):
            logits = model(**inputs).logits[0, -1].float()
        p = torch.softmax(torch.stack([logits[y_id], logits[n_id]]), 0)[0].item()
        out.append({"id": r["id"], "file": r["file"], "box": r["box"], "label": r["label"], "p_vessel": p})
        if i % log_every == 0:
            log(f"  predicted {i}/{len(rows)}")
    return out


def eval_metrics(preds):
    pos = [p["p_vessel"] for p in preds if p["label"]]
    neg = [p["p_vessel"] for p in preds if not p["label"]]
    auc = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / max(1, len(pos) * len(neg))
    nll = -sum(math.log(max(1e-6, p["p_vessel"] if p["label"] else 1 - p["p_vessel"])) for p in preds) / len(preds)
    acc = sum((p["p_vessel"] >= 0.5) == p["label"] for p in preds) / len(preds)
    return auc, nll, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", default="scene,detail,temporal")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default="checkpoints/context_verifier")
    ap.add_argument("--limit", type=int, default=None, help="debug: cap train / val examples")
    ap.add_argument("--predict", action="store_true")
    ap.add_argument("--lora_weights", default=None)
    ap.add_argument("--pool", default="test", help="predict: oof (val split) or test")
    ap.add_argument("--out_jsonl", default=None)
    args = ap.parse_args()
    views = args.views.split(",")
    device = torch.device("cuda")
    log = lambda m: print(m, flush=True)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model, processor = load_qwen(QWEN_CKPT, quantize="4bit")
    apply_lora(model, torch.nn.Module(), lora_r=args.lora_r)

    if args.predict:
        state = torch.load(args.lora_weights, map_location="cpu")
        missing = model.load_state_dict(state, strict=False)
        assert not [k for k in missing.unexpected_keys], missing.unexpected_keys[:5]
        rows = load_manifest(args.pool, "val" if args.pool == "oof" else None)
        preds = predict_rows(model, processor, device, args.pool, rows, views, log=log)
        os.makedirs(os.path.dirname(args.out_jsonl), exist_ok=True)
        with open(args.out_jsonl, "w") as f:
            for p in preds:
                f.write(json.dumps(p) + "\n")
        auc, nll, acc = eval_metrics(preds)
        log(f"{args.pool}: n={len(preds)}  AUC={auc:.3f}  NLL={nll:.3f}  acc@0.5={acc:.3f}  -> {args.out_jsonl}")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    train = load_manifest("oof", "train")
    val = load_manifest("oof", "val")
    if args.limit:
        train, val = train[:args.limit], val[:max(20, args.limit // 5)]
    random.shuffle(train)
    log(f"views={views} seed={args.seed}  train {len(train)} ({sum(r['label'] for r in train)} pos)  "
        f"val {len(val)} ({sum(r['label'] for r in val)} pos)")

    params = _unique_trainable_params(model)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    n_steps = math.ceil(len(train) / args.grad_accum) * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=args.lr * 0.1)
    scaler = GradScaler("cuda")

    best_auc = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, tot = time.time(), 0.0
        order = train[:]
        random.shuffle(order)
        opt.zero_grad()
        for step, r in enumerate(order, 1):
            inputs, labels = build_inputs(processor, device, load_images("oof", r["id"], views, flip=random.random() < 0.5),
                                          views, answer="yes" if r["label"] else "no")
            with autocast("cuda", dtype=torch.bfloat16):
                loss = model(**inputs, labels=labels).loss
            scaler.scale(loss / args.grad_accum).backward()
            tot += loss.item()
            if step % args.grad_accum == 0 or step == len(order):
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                sched.step()
            if step % 100 == 0:
                log(f"  [{step}/{len(order)}] loss={tot / step:.4f}")
        preds = predict_rows(model, processor, device, "oof", val, views, log=log)
        auc, nll, acc = eval_metrics(preds)
        log(f"Epoch {epoch}/{args.epochs}  train_loss={tot / len(order):.4f}  val AUC={auc:.3f} NLL={nll:.3f} "
            f"acc={acc:.3f}  {time.time() - t0:.0f}s")
        if auc > best_auc:
            best_auc = auc
            torch.save({k: v for k, v in model.state_dict().items() if "lora_" in k},
                       f"{args.out_dir}/best_lora_weights_only.pt")
            with open(f"{args.out_dir}/val_preds.jsonl", "w") as f:
                for p in preds:
                    f.write(json.dumps(p) + "\n")
            log(f"  -> saved best (val AUC {auc:.3f})")
    log(f"done. best val AUC {best_auc:.3f}")


if __name__ == "__main__":
    main()
