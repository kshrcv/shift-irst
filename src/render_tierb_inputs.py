"""
Tier-B inputs for the two-tier detector + VLM system (2026-11-05).

Two tiers (user design): candidates with enough resolution are decided by
RT-DETR-x at a high threshold (shape evidence is reliable); small candidates
near the horizon are TIER B: the VLM reasons over images + physical
measurements and makes the final decision with its evidence.

Tier B = not border-cut, area < 600 px^2, box bottom < 20 px below the fitted
horizon line, detector score in [0.1, 0.7). Pools:
  oof   train+val images, out-of-fold RT-DETR-x candidates (the detector never
        saw the image); split = train / val (val images are used for fusion
        and threshold fitting only)
  test  production RT-DETR-x candidates
Labels: one-to-one matching of all candidates >= 0.1 against the current GT
(eval_counterfactual_evidence.label_candidates), as everywhere.

Per candidate, results/tierb_inputs/<pool>/<id>_{context,detail,temporal}.png
and a manifest row with the measurements:
  context   wide crop x2 around the candidate (green corner brackets), other
            detections >= 0.42 of the same image drawn as thin cyan boxes
            (relation: is the candidate part of an already detected vessel?)
  detail    tight crop x8, raw | contrast-stretched
  temporal  same wide-ish crop at -10, -5, 0, +5, +10 s (fixed image coords)
  measurements
    size w x h px; dy = box bottom - horizon row (px, + = below);
    range from the horizon geometry, camera 5 m above the sea, 25 deg HFOV
    over 640 px (0.68 mrad/px), earth curvature included (on the horizon
    line -> beyond ~3 km, the line itself is ~8 km away); apparent height in m
    at that range; contrast of the box peak vs the same-row horizon strip
    (gray levels and robust z) and vs the surrounding ring; containment = the
    largest fraction of the box inside a higher-scoring detection >= 0.42.

  python render_tierb_inputs.py --pool oof|test [--workers 16]
"""
import argparse
import json
import math
import os
from multiprocessing import Pool

import cv2
import numpy as np

from analyze_1248_pipeline_all import load_gt, load_candidates
from eval_counterfactual_evidence import label_candidates
from extract_physical_features import horizon
from render_context_inputs import IMG_DIR

OUT = "results/tierb_inputs"
LO, HI, MIN_SCORE, ACCEPT = 0.1, 0.7, 0.1, 0.42
CAM_H, IFOV, R_EARTH = 5.0, math.radians(25.0) / 640, 6.371e6
T_SEC = [-10, -5, 0, 5, 10]


def tier_b(box, score, hz, shape):
    H, W = shape
    a, c = hz
    x1, y1, x2, y2 = box
    cut = x1 <= 1 or y1 <= 1 or x2 >= W - 1 or y2 >= H - 1
    return LO <= score < HI and not cut and (x2 - x1) * (y2 - y1) < 600 and y2 - (a * (x1 + x2) / 2 + c) < 20


def range_m(dy_px):
    """waterline depression dy px below the sea horizon -> range (flat-sea + curvature)."""
    th_h = math.sqrt(2 * CAM_H / R_EARTH)
    th = th_h + max(dy_px, 0.0) * IFOV
    disc = th * th - 2 * CAM_H / R_EARTH
    return R_EARTH * (th - math.sqrt(max(disc, 0.0)))


def inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def stretch(img, lo, hi):
    return np.clip((img.astype(np.float32) - lo) * 255.0 / max(hi - lo, 1.0), 0, 255).astype(np.uint8)


def crop(gray, cx, cy, w, h):
    H, W = gray.shape
    x0, y0 = int(np.clip(cx - w / 2, 0, W - w)), int(np.clip(cy - h / 2, 0, H - h))
    return gray[y0:y0 + h, x0:x0 + w], x0, y0


def brackets(img, b, k, x0, y0, color=(0, 255, 0), gap=5, arm=8):
    x1, y1 = int((b[0] - x0) * k - gap), int((b[1] - y0) * k - gap)
    x2, y2 = int((b[2] - x0) * k + gap), int((b[3] - y0) * k + gap)
    for px, py, dx, dy in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(img, (px, py), (px + dx * arm, py), color, 1)
        cv2.line(img, (px, py), (px, py + dy * arm), color, 1)


def measure(gray, b, hz, others):
    H, W = gray.shape
    x1, y1, x2, y2 = [int(round(v)) for v in b]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, max(x2, x1 + 1)), min(H, max(y2, y1 + 1))
    g = gray.astype(np.float32)
    inner = g[y1:y2, x1:x2]
    a, c = hz
    dy = y2 - (a * (x1 + x2) / 2 + c)
    # dy < -1.5: the box bottom is above the fitted line (often the line is the lower edge of a distant
    # land / cloud strip, not the sea horizon) -> no sea-surface range
    rng = range_m(dy) if dy > 1.5 else None
    h_m = (y2 - y1) * IFOV * (rng if rng else range_m(0.5)) if dy >= -1.5 else None
    w, h = x2 - x1, y2 - y1
    sx1, sx2 = max(0, x1 - 4 * w), min(W, x2 + 4 * w)
    strip = np.concatenate([g[y1:y2, sx1:x1].ravel(), g[y1:y2, x2:sx2].ravel()])
    med = float(np.median(strip)) if strip.size else float(inner.mean())
    mad = float(np.median(np.abs(strip - med))) if strip.size else 1.0
    r = max(4, max(w, h))
    win = g[max(0, y1 - r):min(H, y2 + r), max(0, x1 - r):min(W, x2 + r)]
    ring_mean = (win.sum() - inner.sum()) / max(win.size - inner.size, 1)
    area = (b[2] - b[0]) * (b[3] - b[1])
    cont = max((inter(b, o) / max(area, 1e-6) for o in others), default=0.0)
    return {"w": round(b[2] - b[0], 1), "h": round(b[3] - b[1], 1), "dy": round(float(dy), 1),
            "on_horizon": bool(abs(dy) <= 1.5), "above_line": bool(dy < -1.5),
            "range_m": round(rng) if rng else None, "height_m": round(h_m, 1) if h_m is not None else None,
            "strip_contrast": round(float(inner.max()) - med, 1),
            "strip_z": round((float(inner.max()) - med) / (1.4826 * mad + 1.0), 2),
            "ring_contrast": round(float(inner.mean() - ring_mean), 1), "containment": round(cont, 2),
            "n_detections_near": sum(1 for o in others if abs((o[0] + o[2]) / 2 - (b[0] + b[2]) / 2) < 60
                                     and abs((o[1] + o[3]) / 2 - (b[1] + b[3]) / 2) < 30)}


def load_frames(q, shape):
    cap = cv2.VideoCapture(f"rawData/{q['video']}")
    fps, n = cap.get(cv2.CAP_PROP_FPS) or 30.0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = {int(round(q["local_idx"] + t * fps)): t for t in T_SEC if t != 0}
    want = {i: t for i, t in want.items() if 0 <= i < n}
    out = {}
    for i, t in sorted(want.items()):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = cap.read()
        if ok:
            f = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            out[t] = cv2.resize(f, shape[::-1]) if f.shape != shape else f
    cap.release()
    return out


def process(job):
    pool, stem, rows, q = job
    gray = cv2.imread(f"{IMG_DIR}/{stem}.png", cv2.IMREAD_GRAYSCALE)
    frames = load_frames(q, gray.shape)
    frames[0] = gray
    d = f"{OUT}/{pool}"
    out = []
    for r in rows:
        b = r["box"]
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        # context: wide crop x2, other accepted detections in cyan
        wc, wx, wy = crop(gray, cx, cy, 320, 160)
        lo, hi = np.percentile(wc, 1), np.percentile(wc, 99.5)
        ctx = cv2.cvtColor(cv2.resize(stretch(wc, lo, hi), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC),
                           cv2.COLOR_GRAY2BGR)
        for o in r["others"]:
            cv2.rectangle(ctx, (int((o[0] - wx) * 2), int((o[1] - wy) * 2)), (int((o[2] - wx) * 2), int((o[3] - wy) * 2)),
                          (255, 255, 0), 1)
        brackets(ctx, b, 2, wx, wy)
        cv2.imwrite(f"{d}/{r['id']}_context.png", ctx)
        # detail: tight crop x8, raw | stretched
        tc, tx, ty = crop(gray, cx, cy, 64, 32)
        lo2, hi2 = np.percentile(tc, 1), np.percentile(tc, 99.5)
        raw = cv2.cvtColor(cv2.resize(tc, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        st = cv2.cvtColor(cv2.resize(stretch(tc, lo2, hi2), None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST),
                          cv2.COLOR_GRAY2BGR)
        for im in (raw, st):
            brackets(im, b, 8, tx, ty, gap=8, arm=14)
        cv2.imwrite(f"{d}/{r['id']}_detail.png", np.hstack([raw, np.full((raw.shape[0], 6, 3), 255, np.uint8), st]))
        # temporal: 96x48 x3 tiles at -10..+10 s, shared stretch
        mc, mx, my = crop(gray, cx, cy, 96, 48)
        lo3, hi3 = np.percentile(mc, 1), np.percentile(mc, 99.5)
        tiles = []
        for t in T_SEC:
            if t in frames:
                im = cv2.cvtColor(cv2.resize(stretch(frames[t][my:my + 48, mx:mx + 96], lo3, hi3), None, fx=3, fy=3,
                                             interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
                brackets(im, b, 3, mx, my)
            else:
                im = np.zeros((144, 288, 3), np.uint8)
            cv2.putText(im, f"{t:+d}s", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            tiles.append(im)
        sep = np.full((144, 4, 3), 255, np.uint8)
        cv2.imwrite(f"{d}/{r['id']}_temporal.png",
                    np.hstack(sum([[t, sep] for t in tiles[:-1]], []) + [tiles[-1]]))
        m = measure(gray, b, r["hz"], r["others"])
        out.append({k: r[k] for k in ("id", "file", "split", "box", "score", "label")} |
                   {"meas": m, "n_temporal": sum(t in frames for t in T_SEC if t != 0)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, choices=["oof", "test"])
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    if args.pool == "oof":
        gt_tr, gt_va = load_gt("train"), load_gt("val")
        gt = {**gt_tr, **gt_va}
        split = {s: ("val" if s in gt_va else "train") for s in gt}
        cand = load_candidates("results/trainval_candidates_rtdetrx_oof.jsonl")
    else:
        gt = load_gt("test")
        split = {s: "test" for s in gt}
        cand = load_candidates("ir_detector/results/test_candidates_rtdetrx_raw.jsonl")
    queue = {json.loads(l)["file"].rsplit(".", 1)[0]: json.loads(l) for l in open("gt/ir1000_queue.jsonl")}
    os.makedirs(f"{OUT}/{args.pool}", exist_ok=True)
    jobs = []
    for stem in sorted(gt):
        cs = [(b, s) for b, s in cand.get(stem, []) if s >= MIN_SCORE]
        if not cs:
            continue
        gray = cv2.imread(f"{IMG_DIR}/{stem}.png", cv2.IMREAD_GRAYSCALE)
        a, c, _ = horizon(gray)
        labels = label_candidates([{"file": stem + ".png", "box": b} for b, _ in cs], {stem: gt[stem]})
        rows = []
        for (b, s), l in zip(cs, labels):
            if not tier_b(b, s, (a, c), gray.shape):
                continue
            others = [o for o, so in cs if so >= ACCEPT and so > s and o != b]
            rows.append({"id": f"{stem}_{int(b[0])}_{int(b[1])}_{int(b[2])}_{int(b[3])}", "file": stem + ".png",
                         "split": split[stem], "box": b, "score": s, "label": bool(l), "hz": (a, c), "others": others})
        if rows:
            jobs.append((args.pool, stem, rows, queue[stem]))
    with Pool(args.workers) as p:
        res = [r for rs in p.imap_unordered(process, jobs) for r in rs]
    res.sort(key=lambda r: r["id"])
    with open(f"{OUT}/{args.pool}_manifest.jsonl", "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    for sp in sorted({r["split"] for r in res}):
        rs = [r for r in res if r["split"] == sp]
        print(f"{args.pool}/{sp}: {len(rs)} tier-B candidates, {sum(r['label'] for r in rs)} vessels")


if __name__ == "__main__":
    main()
