"""
Context-reasoning verifier, step 1 (2026-11-04): render the VLM inputs for
every ambiguous-band candidate.

Design (after the zero-shot scene-context pilot was ~chance in the band and
the audited-label ablation showed the residual errors are systematic):
the VLM only judges low-confidence candidates (det score in [--lo, --hi)),
and gets the context explicitly, as three images:
  scene     full frame (x1.5) with the candidate outlined: horizon / shoreline /
            structure / distance context
  detail    crop of side max(64, 4*max(w,h)) around the candidate, 384x384
            nearest, raw | crop-percentile-stretched side by side (768x384):
            target vs. surrounding background (dim targets become visible in
            the stretched half)
  temporal  the same crop at -30, -15, 0, +15, +30 raw frames (+-1 s at
            30 fps), camera motion compensated by chained local template
            matching (temporal_shifts), stretched with the key frame's
            percentiles, 5 x 192 tiles: does it persist / move / flicker.
            Tiles that cannot be aligned (NCC < 0.9, fast pans) stay black.

Pools (labels = current audited annotations, greedy IoU>=0.3):
  oof    trainval candidates from the out-of-fold RT-DETR-x
         (results/trainval_candidates_rtdetrx_oof.jsonl): images the detector
         never saw, so the band matches what a deployed detector produces.
         Rows carry "split" = train / val; val rows are held out from VLM
         training and used to fit the score fusion.
  test   union over test candidate pools of the production RT-DETR-x and the
         four controlled retrains (ctrl_rtdetrx_{pre,aud}_seed{0,1}),
         de-duplicated by (file, rounded box).
  val    the same five detectors on the val images (held out from all of
         them), used to fit each detector's score fusion.

Writes results/context_inputs/{pool}/<id>_{scene,detail,temporal}.png and
results/context_inputs/{pool}_manifest.jsonl with, per candidate: id, file,
split, box, det_scores {pool_name: score}, label, area, contrast (box mean -
ring mean), ring_std.
"""
import argparse
import json
import os
from collections import defaultdict

import cv2
import numpy as np

from analyze_1248_pipeline_all import load_gt, load_candidates
from eval_counterfactual_evidence import label_candidates

IMG_DIR = "/hdd10TB/datasets/IR1000/img"
OUT = "results/context_inputs"
OFFSETS = [-30, -15, 0, 15, 30]
DETECTOR_POOLS = {  # {split}_candidates_<...>_raw.jsonl
    "rtdetrx": "{split}_candidates_rtdetrx_raw",
    "ctrl_pre_seed0": "{split}_candidates_ctrl_rtdetrx_pre_seed0_raw",
    "ctrl_pre_seed1": "{split}_candidates_ctrl_rtdetrx_pre_seed1_raw",
    "ctrl_aud_seed0": "{split}_candidates_ctrl_rtdetrx_aud_seed0_raw",
    "ctrl_aud_seed1": "{split}_candidates_ctrl_rtdetrx_aud_seed1_raw",
}


def crop_window(box, W, H):
    x1, y1, x2, y2 = box
    side = int(round(max(64, 4 * max(x2 - x1, y2 - y1))))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    return int(round(cx - side / 2)), int(round(cy - side / 2)), side


def crop(gray, sx, sy, side):
    H, W = gray.shape
    out = np.zeros((side, side), np.uint8)
    ox1, oy1, ox2, oy2 = max(0, sx), max(0, sy), min(W, sx + side), min(H, sy + side)
    if ox2 > ox1 and oy2 > oy1:
        out[oy1 - sy:oy2 - sy, ox1 - sx:ox2 - sx] = gray[oy1:oy2, ox1:ox2]
    return out


def stretch(patch, lo, hi):
    return np.clip((patch.astype(np.float32) - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)


def outline(img_rgb, box, k, ox, oy, color=(0, 255, 0), t=2):
    x1, y1, x2, y2 = box
    cv2.rectangle(img_rgb, (int((x1 - ox) * k) - 2, int((y1 - oy) * k) - 2),
                  (int((x2 - ox) * k) + 2, int((y2 - oy) * k) + 2), color, t)


def local_shift(gray, f, sx, sy, side, center, radius):
    """Shift (dx, dy) mapping key-frame coords to frame f around the crop, by
    template-matching a background-dominated window (>= 160 px) of the key
    frame inside f, searched only within `radius` px of the predicted shift
    `center` (horizons are self-similar sideways, so an unconstrained search
    locks onto wrong places). Returns (dx, dy, ncc)."""
    H, W = gray.shape
    t = min(max(160, 3 * side), H, W)
    cx, cy = sx + side / 2, sy + side / 2
    tx1, ty1 = int(np.clip(cx - t / 2, 0, W - t)), int(np.clip(cy - t / 2, 0, H - t))
    tmpl = gray[ty1:ty1 + t, tx1:tx1 + t]
    rx1 = int(np.clip(tx1 + center[0] - radius[0], 0, W - t))
    ry1 = int(np.clip(ty1 + center[1] - radius[1], 0, H - t))
    rx2 = int(np.clip(tx1 + center[0] + radius[0], 0, W - t)) + t
    ry2 = int(np.clip(ty1 + center[1] + radius[1], 0, H - t)) + t
    res = cv2.matchTemplate(f[ry1:ry2, rx1:rx2], tmpl, cv2.TM_CCOEFF_NORMED)
    _, ncc, _, (mx, my) = cv2.minMaxLoc(res)
    return rx1 + mx - tx1, ry1 + my - ty1, ncc


def temporal_shifts(gray, frames, sx, sy, side, min_ncc=0.9):
    """Chain the alignment outward from the key frame: +-15 searched around 0
    (pans reach ~100 px / 0.5 s), +-30 around twice the +-15 shift. Offsets
    whose best match has NCC < min_ncc are dropped (tile left blank)."""
    out = {}
    for sign in (-1, 1):
        prev = (0.0, 0.0)
        for step, off in enumerate([15 * sign, 30 * sign]):
            if off not in frames:
                break
            center = (0.0, 0.0) if step == 0 else (2 * prev[0], 2 * prev[1])
            radius = (160, 40) if step == 0 else (60, 24)
            dx, dy, ncc = local_shift(gray, frames[off][0], sx, sy, side, center, radius)
            if ncc < min_ncc:
                break
            out[off] = (dx, dy)
            prev = (dx, dy)
    return out


def render(gray, frames, box):
    """frames: {offset: (gray_frame, global_shift)}; returns the three images
    and the number of temporal tiles actually filled (incl. the key frame)."""
    H, W = gray.shape
    scene = cv2.cvtColor(cv2.resize(gray, (int(W * 1.5), int(H * 1.5)), interpolation=cv2.INTER_LANCZOS4), cv2.COLOR_GRAY2BGR)
    outline(scene, box, 1.5, 0, 0, t=2)

    sx, sy, side = crop_window(box, W, H)
    raw = crop(gray, sx, sy, side)
    lo, hi = np.percentile(raw, 1), np.percentile(raw, 99)
    k = 384 / side
    panels = []
    for p in [raw, stretch(raw, lo, hi)]:
        p = cv2.cvtColor(cv2.resize(p, (384, 384), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        outline(p, box, k, sx, sy)
        panels.append(p)
    detail = np.concatenate(panels, axis=1)

    shifts = temporal_shifts(gray, frames, sx, sy, side)
    tiles = []
    for off in OFFSETS:
        if off == 0:
            p = raw
        elif off in shifts:
            dx, dy = shifts[off]
            p = crop(frames[off][0], int(round(sx + dx)), int(round(sy + dy)), side)
        else:
            p = np.zeros_like(raw)
        p = cv2.cvtColor(cv2.resize(stretch(p, lo, hi), (192, 192), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        if off == 0:
            outline(p, box, 192 / side, sx, sy)
        tiles.append(p)
    for i in range(1, len(tiles)):
        tiles[i][:, :2] = (40, 40, 200)  # thin separator
    temporal = np.concatenate(tiles, axis=1)
    return scene, detail, temporal, len(shifts) + 1


def stats(gray, box):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    H, W = gray.shape
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, max(x2, x1 + 1)), min(H, max(y2, y1 + 1))
    w, h = x2 - x1, y2 - y1
    r = max(4, int(max(w, h)))
    X1, Y1, X2, Y2 = max(0, x1 - r), max(0, y1 - r), min(W, x2 + r), min(H, y2 + r)
    ring = gray[Y1:Y2, X1:X2].astype(np.float32).copy()
    mask = np.ones(ring.shape, bool)
    mask[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1] = False
    inner = gray[y1:y2, x1:x2].astype(np.float32)
    return float(inner.mean() - ring[mask].mean()), float(ring[mask].std())


def load_neighbor_frames(queue, stem, gray):
    q = queue[stem]
    cap = cv2.VideoCapture(f"rawData/{q['video']}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    win = cv2.createHanningWindow(gray.shape[::-1], cv2.CV_32F)
    out = {}
    for off in OFFSETS:
        idx = q["local_idx"] + off
        if off == 0 or not 0 <= idx < n:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, f = cap.read()
        if not ok:
            continue
        f = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        (dx, dy), _ = cv2.phaseCorrelate(gray.astype(np.float32), f.astype(np.float32), win)
        out[off] = (f, (dx, dy))
    cap.release()
    return out


def build_pool(pool, lo, hi):
    """-> list of candidate dicts (file, split, box, det_scores, label)."""
    if pool == "oof":
        gt = {**load_gt("train"), **load_gt("val")}
        val_stems = set(load_gt("val"))
        cand = load_candidates("results/trainval_candidates_rtdetrx_oof.jsonl")
        C = [{"file": s + ".png", "box": b, "det_score": sc} for s, v in cand.items() for b, sc in v if sc >= lo]
        L = label_candidates(C, gt)
        return [{"file": c["file"], "split": "val" if c["file"][:-4] in val_stems else "train", "box": c["box"],
                 "det_scores": {"oof": c["det_score"]}, "label": bool(l)}
                for c, l in zip(C, L) if c["det_score"] < hi]
    gt = load_gt(pool)
    merged = {}
    for name, f in DETECTOR_POOLS.items():
        cand = load_candidates(f"ir_detector/results/{f.format(split=pool)}.jsonl")
        C = [{"file": s + ".png", "box": b, "det_score": sc} for s, v in cand.items() for b, sc in v if sc >= lo]
        for c, l in zip(C, label_candidates(C, gt)):
            if c["det_score"] >= hi:
                continue
            k = (c["file"], tuple(round(x, 1) for x in c["box"]))
            m = merged.setdefault(k, {"file": c["file"], "split": pool, "box": c["box"], "det_scores": {}, "label": bool(l)})
            m["det_scores"][name] = c["det_score"]
    return list(merged.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, choices=["oof", "val", "test"])
    ap.add_argument("--lo", type=float, default=0.2)
    ap.add_argument("--hi", type=float, default=0.7)
    args = ap.parse_args()

    cands = build_pool(args.pool, args.lo, args.hi)
    print(f"{args.pool}: {len(cands)} band candidates ({sum(c['label'] for c in cands)} vessels)")
    queue = {json.loads(l)["file"].rsplit(".", 1)[0]: json.loads(l) for l in open("gt/ir1000_queue.jsonl")}
    out_dir = f"{OUT}/{args.pool}"
    os.makedirs(out_dir, exist_ok=True)
    by_img = defaultdict(list)
    for c in cands:
        by_img[c["file"]].append(c)

    seen = set()
    with open(f"{OUT}/{args.pool}_manifest.jsonl", "w") as fout:
        for i, (fname, cs) in enumerate(sorted(by_img.items()), 1):
            stem = fname.rsplit(".", 1)[0]
            gray = cv2.imread(f"{IMG_DIR}/{fname}", cv2.IMREAD_GRAYSCALE)
            frames = load_neighbor_frames(queue, stem, gray)
            for c in cs:
                cid = f"{stem}_" + "_".join(str(int(round(v))) for v in c["box"])
                while cid in seen:  # near-duplicate boxes rounding to the same ints
                    cid += "d"
                seen.add(cid)
                *imgs, n_aligned = render(gray, frames, c["box"])
                for name, img in zip(["scene", "detail", "temporal"], imgs):
                    cv2.imwrite(f"{out_dir}/{cid}_{name}.png", img)
                contrast, ring_std = stats(gray, c["box"])
                x1, y1, x2, y2 = c["box"]
                fout.write(json.dumps({"id": cid, **c, "area": (x2 - x1) * (y2 - y1), "contrast": contrast,
                                       "ring_std": ring_std, "n_temporal": n_aligned}) + "\n")
            if i % 100 == 0 or i == len(by_img):
                print(f"[{i}/{len(by_img)}] images", flush=True)


if __name__ == "__main__":
    main()
