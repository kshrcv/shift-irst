"""
Scene context for distant small-target reasoning (2026-11-05): where is the
SEA horizon, and what lies directly above it (sky or land)?

The old horizon (extract_physical_features.horizon: strongest row-mean
gradient + line fit) often locks onto the edge of a distant land or cloud
strip, so "dy to the horizon" (range, apparent height) is wrong exactly there.

Pipeline per frame (Grounded-SAM: Grounding DINO boxes -> SAM 2.1 masks):
  sea     SAM 2.1 with positive points along the bottom rows (the camera looks
          at the sea, the bottom of the frame is sea in this dataset) and
          negative points along the top rows
  land    Grounding DINO text prompts (LAND_PROMPT) -> boxes -> SAM 2.1 masks,
          minus sea; masks flooding the top rows (sky) are dropped
          (cloud is not separable in IR with GDINO: it fires on the whole sky)
  sea horizon
          per column, the top boundary of the sea mask; robust line fit
          (RANSAC-like trimmed fit) -> (a, c)
  per column above-horizon type: land / sky (majority of the
          8 px band just above the sea boundary)

  python scene_context.py --stems 000122,000297 --vis_dir <dir>   # prototype + overlays
  python scene_context.py --pool test [--vis_dir <dir>]           # -> results/scene_context/<pool>.jsonl
                                                                  #    + <stem>.npz (packed sea / land masks)
"""
import argparse
import json
import os

import cv2
import numpy as np
import torch
from PIL import Image

from render_context_inputs import IMG_DIR

SAM_ID = "facebook/sam2.1-hiera-large"
GDINO_ID = "IDEA-Research/grounding-dino-base"
# "coastline" / "land" boxes span the whole horizon strip and swallow vessels on it; "cloud" fires on the
# whole IR sky -- both dropped (v1 prototype). Above the sea horizon: land (GDINO+SAM) vs open sky.
# "island" is dropped too: in IR, Grounding DINO puts its "island" boxes on the ships ("ship" box at the same
# place, often with a higher score); land masks whose box matches a "ship" box are discarded as well.
LAND_PROMPT = ["mountain", "hill", "building"]
SHIP_PROMPT = ["ship"]
TYPES = ["sky", "land"]
OUT = "results/scene_context"


GAP = 3


def sea_top(col):
    """first row of the sea run that is connected (gaps <= GAP) to the bottom of the column; -1 if none.
    (Bridging larger gaps -- piers across the sea -- also joins sea-mask leaks into the haze above the
    horizon, so it is not done; pier scenes get a wrong horizon.)"""
    ys = np.flatnonzero(col)
    if not ys.size or ys[-1] < len(col) - 0.1 * len(col):
        return -1
    gaps = np.flatnonzero(np.diff(ys) > GAP + 1)
    return int(ys[gaps[-1] + 1] if gaps.size else ys[0])


def box_iou(a, b):
    i = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-6)


def stretch_rgb(gray):
    lo, hi = np.percentile(gray, 0.5), np.percentile(gray, 99.5)
    g = np.clip((gray.astype(np.float32) - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(cv2.cvtColor(g, cv2.COLOR_GRAY2RGB))


class SceneContext:
    def __init__(self, device="cuda"):
        from transformers import (AutoModelForZeroShotObjectDetection, AutoProcessor, Sam2Model,
                                  Sam2Processor)
        self.device = device
        self.sam_p = Sam2Processor.from_pretrained(SAM_ID)
        self.sam = Sam2Model.from_pretrained(SAM_ID).to(device).eval()
        self.gd_p = AutoProcessor.from_pretrained(GDINO_ID)
        self.gd = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_ID).to(device).eval()

    @torch.no_grad()
    def sam_masks(self, img, points=None, labels=None, boxes=None, multimask=False):
        """one mask per prompt group (multimask: all 3 candidates per group, shape [G, 3, H, W]);
        points: list of groups of (x, y); boxes: list of [x1, y1, x2, y2]."""
        kw = {}
        if points is not None:
            kw = {"input_points": [points], "input_labels": [labels]}
        if boxes is not None:
            kw = {"input_boxes": [boxes]}
        inputs = self.sam_p(images=img, return_tensors="pt", **kw).to(self.device)
        out = self.sam(**inputs, multimask_output=multimask)
        m = self.sam_p.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"].cpu())[0].numpy().astype(bool)
        if multimask:
            return m, out.iou_scores[0].float().cpu().numpy()
        return m[:, 0], out.iou_scores[0, :, 0].float().cpu().numpy()

    @torch.no_grad()
    def ground(self, img, words, thr=0.25):
        text = ". ".join(words) + "."
        inputs = self.gd_p(images=img, text=text, return_tensors="pt").to(self.device)
        out = self.gd(**inputs)
        r = self.gd_p.post_process_grounded_object_detection(out, inputs["input_ids"], threshold=thr,
                                                             text_threshold=thr,
                                                             target_sizes=[img.size[::-1]])[0]
        labels = r.get("text_labels", r.get("labels"))
        return [(b.tolist(), float(s), str(l)) for b, s, l in zip(r["boxes"].cpu(), r["scores"].cpu(), labels)]

    def __call__(self, gray):
        H, W = gray.shape
        img = stretch_rgb(gray)
        xs = np.linspace(0.1 * W, 0.9 * W, 5)
        sea_pts = [[float(x), float(0.95 * H)] for x in xs] + [[float(x), float(0.03 * H)] for x in xs[::2]]
        # the single-mask output often stops at the near, wave-textured sea and leaves out the dark, smooth far
        # sea band below the horizon; the largest of the 3 candidates that stays out of the sky reaches it
        ms, qs = self.sam_masks(img, points=[sea_pts], labels=[[1] * 5 + [0] * 3], multimask=True)
        ok = [k for k in range(3) if ms[0, k, : int(0.05 * H)].mean() < 0.02]
        k = max(ok or [0], key=lambda k: ms[0, k].sum())
        sea, q = ms[0, k], qs[0, k:k + 1]
        ships = [b for b, _, _ in self.ground(img, SHIP_PROMPT, thr=0.3)]
        dets = [(b, sc, l) for b, sc, l in self.ground(img, LAND_PROMPT, thr=0.3)
                if not (b[2] - b[0] > 0.98 * W and b[3] - b[1] > 0.9 * H)    # whole-frame boxes carry no location
                and all(box_iou(b, sb) < 0.5 for sb in ships)]
        land = np.zeros_like(sea)
        if dets:
            masks, _ = self.sam_masks(img, boxes=[b for b, _, _ in dets])
            for m in masks:
                m = m & ~sea
                # keep only masks that sit on the scene, not ones that flood the sky (touch the top 5 % rows widely)
                if m.sum() and m[: int(0.05 * H)].mean() < 0.2:
                    land |= m
        # sea boundary per column: top of the sea run connected to the bottom (gaps <= GAP px bridged, so
        # speckles leaking into the sky do not count) -> trimmed line fit
        top = np.array([sea_top(sea[:, x]) for x in range(W)], float)
        ok = top >= 0
        a, c = 0.0, float(np.median(top[ok])) if ok.any() else float(H / 2)
        if ok.sum() > W // 4:
            X, Y = np.arange(W)[ok], top[ok]
            for _ in range(3):
                a, c = np.polyfit(X, Y, 1)
                r = np.abs(Y - (a * X + c))
                keep = r <= max(2.0, np.percentile(r, 70))
                X, Y = X[keep], Y[keep]
        # above-horizon type per column: land if >= half of the 8 px band just above the sea horizon is land
        col_type = []
        for x in range(W):
            y = int(round(a * x + c))
            band = land[max(0, y - 9):max(0, y - 1), x]
            col_type.append("land" if band.size and band.mean() >= 0.5 else "sky")
        return {"sea": sea, "land": land, "sea_top": top, "hz": (float(a), float(c)),
                "col_type": col_type, "sam_iou": q.tolist(), "dets": dets,
                "ships": ships}


def overlay(gray, ctx, old_hz=None):
    img = np.array(stretch_rgb(gray))
    col = np.zeros_like(img)
    col[ctx["sea"]] = (0, 80, 200)
    col[ctx["land"]] = (0, 180, 0)
    out = cv2.addWeighted(img, 0.65, col, 0.35, 0)
    W = gray.shape[1]
    a, c = ctx["hz"]
    cv2.line(out, (0, int(c)), (W - 1, int(a * (W - 1) + c)), (255, 0, 0), 1)
    if old_hz:
        cv2.line(out, (0, int(old_hz[1])), (W - 1, int(old_hz[0] * (W - 1) + old_hz[1])), (255, 0, 255), 1)
    for b, s, l in ctx["dets"]:
        cv2.rectangle(out, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 255, 255), 1)
        cv2.putText(out, f"{l} {s:.2f}", (int(b[0]) + 2, int(b[1]) + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (255, 255, 255), 1)
    return np.hstack([img, out])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stems", default=None, help="comma-separated; prototype mode with overlays in --vis_dir")
    ap.add_argument("--pool", default=None, choices=["oof", "test"], help="all images with tier-B candidates")
    ap.add_argument("--vis_dir", default=None)
    args = ap.parse_args()
    from extract_physical_features import horizon
    if args.pool:
        stems = sorted({json.loads(l)["file"][:-4] for l in open(f"results/tierb_inputs/{args.pool}_manifest.jsonl")})
    else:
        stems = args.stems.split(",")
    os.makedirs(OUT, exist_ok=True)
    if args.vis_dir:
        os.makedirs(args.vis_dir, exist_ok=True)
    sc = SceneContext()
    fo = open(f"{OUT}/{args.pool}.jsonl", "w") if args.pool else None
    for i, stem in enumerate(stems, 1):
        gray = cv2.imread(f"{IMG_DIR}/{stem}.png", cv2.IMREAD_GRAYSCALE)
        ctx = sc(gray)
        a0, c0, _ = horizon(gray)
        if args.vis_dir:
            cv2.imwrite(f"{args.vis_dir}/{stem}.png", cv2.cvtColor(overlay(gray, ctx, (a0, c0)), cv2.COLOR_RGB2BGR))
        np.savez_compressed(f"{OUT}/{stem}.npz", sea=np.packbits(ctx["sea"]), land=np.packbits(ctx["land"]),
                            shape=np.array(gray.shape))
        rec = {"stem": stem, "hz": [round(v, 4) for v in ctx["hz"]], "old_hz": [round(a0, 4), round(c0, 2)],
               "sea_top": ctx["sea_top"].astype(int).tolist(), "col_type": "".join(t[0] for t in ctx["col_type"]),
               "sam_iou": round(float(ctx["sam_iou"][0]), 3),
               "land_dets": [[[round(v, 1) for v in b], round(s_, 3), l] for b, s_, l in ctx["dets"]],
               "ships": [[round(v, 1) for v in b] for b in ctx["ships"]]}
        if fo:
            fo.write(json.dumps(rec) + "\n")
            if i % 50 == 0:
                print(f"  {i}/{len(stems)}", flush=True)
        else:
            print(json.dumps({k: rec[k] for k in ("stem", "hz", "old_hz", "sam_iou", "land_dets")}))


if __name__ == "__main__":
    main()
