"""
VLM semantic verification of detector-proposed vessel candidates.

Pipeline stage 2: for each candidate box the Cascade R-CNN + NWD detector
(ir_detector/) proposed on the IR1000 held-out test set, crop a padded region
around it, magma-colorize, draw the candidate box outline, and ask Qwen3-VL's
own frozen vision tower (no adapter/LoRA -- the zero-shot approach validated
2026-07-19) a much easier binary question than full-scene bbox regression:
"is this specific highlighted region a genuine vessel?" This is the
2026-07-17 idea (classifying an already-localized crop is far more tractable
than bbox regression through a barely-aligned adapter) applied to a real
detector's candidates instead of Grounding-DINO auto-labels.
"""
import argparse
import json
import os
import time

import matplotlib
import numpy as np
import torch
from PIL import Image, ImageDraw

from train_ir_vlm import load_qwen, QWEN_CKPT
from eval_ir_vlm_batch import parse_model_answer

IMG_DIR = "/hdd10TB/datasets/IR1000/img"

SYSTEM_PROMPT = """\
You are inspecting ONE candidate thermal target in a maritime infrared scene. \
The image has been pseudo-colorized with the "magma" colormap: dark purple/black \
= COLD, and purple -> red -> orange -> pale yellow = increasingly HOT. Colors do \
NOT indicate real object color -- a bright-colored blob is not literally that \
color, it is hot. The candidate region is outlined with a bright green box.

The ONLY question that matters: does the green box contain a COMPACT blob that \
is CLEARLY BRIGHTER (hotter) than the sea/background immediately surrounding \
it, with a distinguishable edge separating it from that background? If yes, \
it is almost certainly a real vessel -- answer true regardless of WHERE in the \
frame it sits.

IMPORTANT, read carefully -- do NOT reject a real compact hotspot just because \
of its LOCATION in the scene:
- Being at or crossing the horizon line is NORMAL for a real vessel, not a red \
flag. Most distant ships appear right at the horizon because of perspective -- \
that is exactly where you should expect to find them. Only call something a \
"horizon-line artifact" if the box contains NO distinguishable compact blob at \
all (just the smooth sky-to-sea gradient itself, with nothing standing out \
brighter than its immediate surroundings within the box).
- Being near, under, or next to a bridge/dock/crane is NORMAL for a real vessel \
too (that is often exactly where vessels are). Only reject as "structure" if \
the box itself contains part of the rigid man-made structure (a bridge deck, \
pylon, cable, crane arm) rather than a separate compact blob floating on the \
water near it.
The default should be: if you can see a distinct compact bright blob in the \
box, it's a vessel. Reserve "false" for cases with clear, positive evidence of \
one of these instead:
- a bird: small, often irregular/elongated hot streak, may be in the sky, not \
sitting on the water
- wave-glint / glare: diffuse brightness that varies gradually with wave \
texture, no single distinguishable compact blob
- the box contains part of a rigid structure itself (see above), not a \
separate blob
- the box is empty/background: no brighter region stands out from its \
immediate surroundings at all

Keep your internal reasoning brief (1-2 short sentences), then respond ONLY \
with valid JSON, schema:
{"is_vessel": true or false, "reason": string (short)}
"""

USER_PROMPT = "Is the region outlined in green a genuine vessel? Answer with the JSON schema only."


def crop_and_colorize(img_path, box, pad_factor=1.5, min_pad=24, target_size=384):
    gray = np.array(Image.open(img_path).convert("L"))
    H, W = gray.shape
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    pad = max(bw, bh) * pad_factor + min_pad
    cx1 = max(0, int(x1 - pad))
    cy1 = max(0, int(y1 - pad))
    cx2 = min(W, int(x2 + pad))
    cy2 = min(H, int(y2 + pad))

    crop = gray[cy1:cy2, cx1:cx2].astype(np.float32) / 255.0
    cmap = matplotlib.colormaps["magma"]
    rgb = (cmap(crop)[:, :, :3] * 255).astype(np.uint8)
    img = Image.fromarray(rgb, mode="RGB")

    # box coords relative to the crop, then scale to target_size
    ch, cw = crop.shape
    scale = target_size / max(ch, cw)
    new_w, new_h = max(1, round(cw * scale)), max(1, round(ch * scale))
    img = img.resize((new_w, new_h), Image.LANCZOS)

    draw = ImageDraw.Draw(img)
    bx1, by1 = (x1 - cx1) * scale, (y1 - cy1) * scale
    bx2, by2 = (x2 - cx1) * scale, (y2 - cy1) * scale
    line_w = max(2, round(target_size / 128))
    draw.rectangle([bx1, by1, bx2, by2], outline=(50, 255, 50), width=line_w)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates_jsonl", required=True)
    ap.add_argument("--stems_file", default=None,
                    help="optional: only process candidates whose file stem is in this list (for GPU-split runs)")
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--max_new_tokens", type=int, default=200)
    ap.add_argument("--max_time", type=float, default=15.0)
    args = ap.parse_args()

    stem_filter = None
    if args.stems_file:
        stem_filter = set(l.strip() for l in open(args.stems_file) if l.strip())

    candidates = []
    for line in open(args.candidates_jsonl):
        r = json.loads(line)
        stem = r["file"].rsplit(".", 1)[0]
        if stem_filter is not None and stem not in stem_filter:
            continue
        for box, score in zip(r["boxes"], r["scores"]):
            candidates.append({"file": r["file"], "box": box, "det_score": score})

    print(f"candidates to verify: {len(candidates)}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    qwen_model, processor = load_qwen(QWEN_CKPT, quantize="4bit")
    qwen_model.eval()

    os.makedirs(os.path.dirname(args.out_jsonl) or ".", exist_ok=True)
    n_parsed = 0
    lat = []
    with open(args.out_jsonl, "w", encoding="utf-8") as fout:
        for i, c in enumerate(candidates, 1):
            img_path = f"{IMG_DIR}/{c['file']}"
            crop_img = crop_and_colorize(img_path, c["box"])

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "image"},
                    {"type": "text", "text": USER_PROMPT},
                ]},
            ]
            chat_text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[chat_text], images=[crop_img], return_tensors="pt")
            inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                      for k, v in inputs.items()}

            t0 = time.time()
            with torch.no_grad():
                out_ids = qwen_model.generate(
                    **inputs, max_new_tokens=args.max_new_tokens,
                    max_time=args.max_time, do_sample=False)
            dt = time.time() - t0
            lat.append(dt)

            answer = processor.tokenizer.decode(
                out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

            parsed = parse_model_answer(answer)
            is_vessel = None
            if parsed is not None and isinstance(parsed.get("is_vessel"), bool):
                is_vessel = parsed["is_vessel"]
                n_parsed += 1

            rec = {"file": c["file"], "box": c["box"], "det_score": c["det_score"],
                   "answer": answer, "is_vessel": is_vessel, "latency_s": dt}
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

            if i % 20 == 0 or i == len(candidates):
                print(f"[{i:4d}/{len(candidates)}] parsed={n_parsed}/{i}  "
                      f"avg_lat={sum(lat)/len(lat):.1f}s", flush=True)

    print(f"done -> {args.out_jsonl}")


if __name__ == "__main__":
    main()
