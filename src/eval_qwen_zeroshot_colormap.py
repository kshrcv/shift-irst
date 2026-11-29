"""
Zero-shot maritime IR scene understanding using Qwen3-VL's ORIGINAL (frozen,
un-patched) vision tower -- no custom IR MAE encoder, no adapter, no LoRA.

Idea: IR carries little texture/color information (unlike the RGB data Qwen's
vision tower was pretrained on) but a strong monotonic brightness~temperature
relationship and strong contour/blob structure. Instead of building a custom
encoder + projector that has to be aligned into Qwen's embedding space from
scratch (the approach in train_ir_vlm.py, which struggles with only ~1000
Stage-1 / ~150 Stage-2 examples), pseudo-colorize the IR frame with a
perceptually-monotonic colormap (magma: dark purple=cold -> bright yellow=hot)
and feed it through Qwen's own pretrained RGB vision tower untouched. This
requires zero training -- it's a pure prompting experiment.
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

from train_ir_vlm import load_qwen, QWEN_CKPT
from eval_ir_vlm_batch import (
    parse_model_answer,
    schema_ok,
    normalize_schema,
)

# Per-colormap gradient description, substituted into COLORMAP_SYSTEM_PROMPT
# below. inferno is the closest matplotlib colormap to FLIR's native "Ironbow"
# palette (per FLIR's own docs) -- this dataset is literally FLIR-captured
# (see the "FLIR" watermark baked into every frame), so inferno is the
# better-motivated choice to test against magma, not just an arbitrary swap.
COLORMAP_GRADIENTS = {
    "magma": "dark purple/black = COLD, and the color scale purple -> red -> "
             "orange -> pale yellow = increasingly HOT",
    "inferno": "dark purple/black = COLD, and the color scale purple -> red -> "
               "orange -> bright yellow/white = increasingly HOT (this is the "
               "closest standard colormap to a real thermal camera's native "
               "\"Ironbow\" palette)",
}

# Same schema/instructions in every colormap mode -- the only thing that
# should differ is how the image itself is rendered, so any gap in output
# quality is attributable to the visual encoding, not to the model being told
# different domain facts.
SCHEMA_BLOCK = """\
Scene types: "open_sea", "coastal", "harbour", "river", "unknown".

Respond ONLY with valid JSON (no markdown, no prose), schema:
{
  "horizon_y": float (0-1, normalised y of horizon line, 0=top, 1=bottom),
  "scene": string (one of the scene types above),
  "conditions": string (brief),
  "description": string (one or two plain-language sentences summarising the \
scene: what background/environment is present and whether any vessel/thermal \
target is visible and roughly where),
  "regions": {
    "sky": [x1,y1,x2,y2] or null,
    "sea": [x1,y1,x2,y2] or null,
    "coast": [x1,y1,x2,y2] or null,
    "land": [x1,y1,x2,y2] or null
  },
  "vessels": [
    {"id": int, "bbox": [x1,y1,x2,y2], "identity": string, "note": string}
  ]
}
All coordinates normalised [0,1]. Start response immediately with '{', no preamble.
"""

def build_colormap_prompts(cmap_name: str):
    gradient = COLORMAP_GRADIENTS[cmap_name]
    system_prompt = f"""\
You are an expert maritime scene analyst. You are given a THERMAL INFRARED \
image that has been pseudo-colorized with the "{cmap_name}" colormap for \
display: {gradient}. This is a single physical channel (temperature) \
rendered through a color scale -- colors do NOT indicate real object color \
or material (a bright-colored blob is not literally that color, it is hot).

IR interpretation guide:
- Sky is COLDEST (darkest/coolest-toned region), typically upper part of the frame.
- Sea/water is MEDIUM temperature (mid colormap tones), textured by waves.
- Vessels/thermal targets are HOTTEST (brightest/warmest colormap tones), \
appearing as compact, roughly blob-shaped hotspots distinctly hotter than the \
surrounding sea -- engine/machinery heat and sun-warmed metal hulls stand out.
- A hot region is a genuine vessel candidate only if COMPACT and blob-shaped -- \
NOT a thin structure spanning most of the image width (that is usually the \
horizon line, a cable, or a wave-glint streak, not a vessel).
- The horizon is the boundary between the cold sky (top) and medium-temperature \
sea (bottom).

""" + SCHEMA_BLOCK
    user_prompt = f"""\
Analyze this {cmap_name}-colorized thermal infrared maritime image. Identify \
the horizon line, classify the scene type, and locate thermal regions and \
vessel signatures. Keep your internal reasoning brief (a few short sentences \
per element, do not second-guess or restate), then respond ONLY with JSON."""
    return system_prompt, user_prompt

GRAYSCALE_SYSTEM_PROMPT = """\
You are an expert maritime scene analyst. You are given a THERMAL INFRARED \
image rendered as GRAYSCALE: brightness encodes relative temperature -- \
BRIGHT/WHITE = HOT, DARK/BLACK = COLD. This is a single physical channel \
(temperature), not a normal black-and-white photo -- do NOT interpret bright \
diffuse areas as clouds, fog, haze, or overexposure; in this modality a bright \
area means a hot surface or object, not scattered light.

IR interpretation guide:
- Sky is COLDEST (darkest region), typically upper part of the frame.
- Sea/water is MEDIUM temperature (mid-gray tones), textured by waves.
- Vessels/thermal targets are HOTTEST (brightest tones, near-white), appearing \
as compact, roughly blob-shaped hotspots distinctly brighter than the \
surrounding sea -- engine/machinery heat and sun-warmed metal hulls stand out.
- A bright region is a genuine vessel candidate only if COMPACT and blob-shaped \
-- NOT a thin structure spanning most of the image width (that is usually the \
horizon line, a cable, or a wave-glint streak, not a vessel), and NOT a soft \
diffuse patch spanning a large fraction of the sky (that is thermal gradient in \
the cold sky itself, not a cloud).
- The horizon is the boundary between the cold (dark) sky and medium-temperature \
(mid-gray) sea.

""" + SCHEMA_BLOCK

GRAYSCALE_USER_PROMPT = """\
Analyze this grayscale thermal infrared maritime image (brightness = \
temperature, not a normal photo). Identify the horizon line, classify the \
scene type, and locate thermal regions and vessel signatures. Keep your \
internal reasoning brief (a few short sentences per element, do not \
second-guess or restate), then respond ONLY with JSON."""


def colorize_ir(img_path: str, cmap_name: str) -> Image.Image:
    cmap = matplotlib.colormaps[cmap_name]
    gray = np.array(Image.open(img_path).convert("L")).astype(np.float32) / 255.0
    rgba = cmap(gray)  # (H, W, 4) float in [0,1]
    rgb = (rgba[:, :, :3] * 255).astype(np.uint8)
    return Image.fromarray(rgb, mode="RGB")


def grayscale_as_rgb(img_path: str) -> Image.Image:
    """No colormap -- just replicate the single channel to 3 channels so the
    (RGB-only) image processor accepts it. Pixel values are unchanged."""
    return Image.open(img_path).convert("L").convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_dir", required=True)
    ap.add_argument("--stems_file", default=None,
                    help="optional file with one stem per line; default = all images in img_dir")
    ap.add_argument("--out_jsonl", required=True)
    ap.add_argument("--out_metrics", required=True)
    ap.add_argument("--max_new_tokens", type=int, default=768)
    ap.add_argument("--max_time", type=float, default=40.0)
    ap.add_argument("--enable_thinking", action="store_true",
                    help="allow the model's own <think>...</think> reasoning (slower, needs a large token budget); default disables it for direct JSON output")
    ap.add_argument("--save_colorized_dir", default=None,
                    help="optional dir to dump colorized PNGs for visual inspection")
    ap.add_argument("--mode", choices=["magma", "inferno", "grayscale"], default="magma",
                    help="magma/inferno: pseudo-colorize with that matplotlib colormap "
                         "(default magma). grayscale: pass the raw single-channel image "
                         "through unchanged (replicated to 3 channels), with a "
                         "grayscale-appropriate prompt.")
    args = ap.parse_args()

    if args.mode == "grayscale":
        prep_image = grayscale_as_rgb
        SYSTEM_PROMPT, USER_PROMPT = GRAYSCALE_SYSTEM_PROMPT, GRAYSCALE_USER_PROMPT
    else:
        prep_image = lambda p, _name=args.mode: colorize_ir(p, _name)
        SYSTEM_PROMPT, USER_PROMPT = build_colormap_prompts(args.mode)

    os.makedirs(Path(args.out_jsonl).parent, exist_ok=True)
    if args.save_colorized_dir:
        os.makedirs(args.save_colorized_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.stems_file:
        with open(args.stems_file) as f:
            stems = [l.strip() for l in f if l.strip()]
    else:
        stems = sorted(Path(f).stem for f in os.listdir(args.img_dir)
                        if f.lower().endswith((".jpg", ".jpeg", ".png")))

    print(f"device={device}  n_images={len(stems)}")

    qwen_model, processor = load_qwen(QWEN_CKPT, quantize="4bit")
    qwen_model.eval()

    n_parse = n_schema = n_schema_norm = n_horizon = 0
    lat = []

    with open(args.out_jsonl, "w", encoding="utf-8") as fout:
        for i, stem in enumerate(stems, 1):
            img_path = os.path.join(args.img_dir, f"{stem}.jpg")
            if not os.path.isfile(img_path):
                img_path = os.path.join(args.img_dir, f"{stem}.png")
            color_img = prep_image(img_path)
            if args.save_colorized_dir:
                thumb = color_img.resize((320, 240), Image.LANCZOS)
                thumb.save(os.path.join(args.save_colorized_dir, f"{stem}.jpg"),
                           quality=82)

            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "image"},
                    {"type": "text", "text": USER_PROMPT},
                ]},
            ]
            if args.enable_thinking:
                chat_text = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            else:
                chat_text = processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                    enable_thinking=False,
                )
            inputs = processor(text=[chat_text], images=[color_img], return_tensors="pt")
            inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                      for k, v in inputs.items()}

            t0 = time.time()
            with torch.no_grad():
                out_ids = qwen_model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    max_time=args.max_time,
                    do_sample=False,
                )
            dt = time.time() - t0
            lat.append(dt)

            answer = processor.tokenizer.decode(
                out_ids[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True,
            ).strip()

            rec = {"file": f"{stem}.jpg", "answer": answer, "latency_s": dt}
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

            parsed = parse_model_answer(answer)
            parse_ok = parsed is not None
            n_parse += int(parse_ok)
            s_ok = s_norm_ok = h_ok = False
            if parsed is not None:
                s_ok = schema_ok(parsed)
                n_schema += int(s_ok)
                norm = normalize_schema(parsed)
                s_norm_ok = schema_ok(norm)
                n_schema_norm += int(s_norm_ok)
                hy = parsed.get("horizon_y")
                h_ok = isinstance(hy, (int, float)) and 0.0 <= float(hy) <= 1.0
                n_horizon += int(h_ok)

            print(f"[{i:3d}/{len(stems)}] {stem}  parse={parse_ok}  schema={s_ok}  "
                  f"lat={dt:.1f}s  avg_lat={sum(lat)/len(lat):.1f}s", flush=True)

    total = len(stems)
    metrics = {
        "n_samples": total,
        "parse_rate": n_parse / max(total, 1),
        "schema_rate": n_schema / max(total, 1),
        "schema_rate_normalized": n_schema_norm / max(total, 1),
        "horizon_inrange_rate": n_horizon / max(total, 1),
        "avg_latency_s": sum(lat) / max(len(lat), 1),
    }
    with open(args.out_metrics, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print("\n=== Done ===")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"saved: {args.out_metrics}")


if __name__ == "__main__":
    main()
