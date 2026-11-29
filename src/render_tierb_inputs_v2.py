"""
Tier-B inputs v2 (2026-11-05): single-frame evidence for the VLM decider,
on the LEARNED sea horizon (train_horizon.py, video-grouped out-of-fold:
median 1.07 px vs 2.43 px for the old gradient line).

Changes from v1 (render_tierb_inputs.py):
  - horizon = learned out-of-fold line; tier B is re-defined on it (same rule:
    not border-cut, area < 600 px^2, box bottom < 20 px below the horizon,
    detector score in [0.1, 0.7))
  - no temporal tiles (ship-borne footage: fixed-coordinate crops lose the
    target; time is a later extension)
  - the horizon is marked by short red ticks at the image edges only (a line
    drawn through the image would hide 1-px targets)
  - new evidence: the horizon background at the candidate's columns -- is
    there a warm land / coast strip just above the sea horizon, or open sky?
    (band 2-10 px above the horizon vs sky 25-40 px above, measured in the
    neighbouring columns, the candidate's own columns excluded)
  - the detector score is part of the evidence

Measurements (manifest "meas"):
  geometry   w, h; dy = box bottom - sea horizon (px, + = below);
             position: "below" (on the water, dy > 1.5) -> range_m, height_m;
             "on" (|dy| <= 1.5) -> beyond range_min_m, height >= height_min_m;
             "above" (dy < -1.5) -> not standing on visible sea
  thermal    strip_contrast / strip_z (box peak vs the same rows left/right),
             ring_contrast (box mean vs surrounding ring)
  background hz_band_step (gray levels, band above the horizon minus sky),
             hz_band_rough (column-to-column variation of that band)
  relation   containment in a higher-scoring detection >= 0.42, n_detections_near
  detector   det_score

  python render_tierb_inputs_v2.py --pool oof|test [--workers 16]
      -> results/tierb_inputs_v2/<pool>/<id>_{context,detail}.png + <pool>_manifest.jsonl
"""
import argparse
import glob
import json
import os
from multiprocessing import Pool

import cv2
import numpy as np

from analyze_1248_pipeline_all import load_gt, load_candidates
from eval_counterfactual_evidence import label_candidates
from render_context_inputs import IMG_DIR
from render_tierb_inputs import ACCEPT, IFOV, MIN_SCORE, brackets, crop, inter, range_m, stretch, tier_b

OUT = "results/tierb_inputs_v2"
ON = 1.5


def load_horizons(seed=0):
    hz = {}
    for f in glob.glob(f"results/horizon/pred_fold*_seed{seed}.jsonl"):
        for l in open(f):
            r = json.loads(l)
            hz[r["stem"]] = tuple(r["hz"])
    return hz


def band_stats(g, b, hz):
    """horizon background in the neighbouring columns: band 2-10 px above the sea horizon minus sky 25-40 px
    above (median gray levels), and the column-to-column roughness (MAD) of the band."""
    H, W = g.shape
    a, c = hz
    x1, x2 = int(b[0]), int(np.ceil(b[2]))
    w = max(x2 - x1, 4)
    cols = [x for x in list(range(max(0, x1 - 6 * w), max(0, x1 - w))) + list(range(min(W, x2 + w), min(W, x2 + 6 * w)))]
    if len(cols) < 4:
        return None, None
    band, sky = [], []
    for x in cols:
        y = a * x + c
        r0, r1 = int(round(y - 10)), int(round(y - 2))
        s0, s1 = int(round(y - 40)), int(round(y - 25))
        if r0 < 0 or s0 < 0 or r1 > H:
            continue
        band.append(float(np.median(g[r0:r1, x])))
        sky.append(float(np.median(g[s0:s1, x])))
    if len(band) < 4:
        return None, None
    band = np.array(band)
    return float(np.median(band) - np.median(sky)), float(np.median(np.abs(np.diff(band))))


def measure(gray, b, hz, others, score):
    H, W = gray.shape
    x1, y1, x2, y2 = [int(round(v)) for v in b]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, max(x2, x1 + 1)), min(H, max(y2, y1 + 1))
    g = gray.astype(np.float32)
    inner = g[y1:y2, x1:x2]
    a, c = hz
    bottom = b[3]
    dy = bottom - (a * (b[0] + b[2]) / 2 + c)
    hpx = b[3] - b[1]
    if dy > ON:
        pos, rng = "below", range_m(dy)
        extra = {"range_m": round(rng), "height_m": round(hpx * IFOV * rng, 1)}
    elif dy >= -ON:
        rmin = range_m(ON)
        pos, extra = "on", {"range_min_m": round(rmin), "height_min_m": round(hpx * IFOV * rmin, 1)}
    else:
        pos, extra = "above", {}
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
    step, rough = band_stats(g, b, hz)
    return {"w": round(b[2] - b[0], 1), "h": round(hpx, 1), "dy": round(float(dy), 1), "position": pos, **extra,
            "strip_contrast": round(float(inner.max()) - med, 1),
            "strip_z": round((float(inner.max()) - med) / (1.4826 * mad + 1.0), 2),
            "ring_contrast": round(float(inner.mean() - ring_mean), 1),
            "hz_band_step": None if step is None else round(step, 1),
            "hz_band_rough": None if rough is None else round(rough, 1),
            "containment": round(cont, 2),
            "n_detections_near": sum(1 for o in others if abs((o[0] + o[2]) / 2 - (b[0] + b[2]) / 2) < 60
                                     and abs((o[1] + o[3]) / 2 - (b[1] + b[3]) / 2) < 30),
            "det_score": round(float(score), 3)}


def ticks(img, hz, k, x0, y0, color=(0, 0, 255), length=10):
    """mark the sea horizon with short ticks at the left and right edges of a crop (scale k, origin x0, y0)."""
    a, c = hz
    Wc = img.shape[1]
    for xc, d in ((0, 1), (Wc - 1, -1)):
        y = int(round((a * (x0 + xc / k) + c - y0) * k))
        cv2.line(img, (xc, y), (xc + d * length, y), color, 2)


def process(job):
    pool, stem, rows = job
    gray = cv2.imread(f"{IMG_DIR}/{stem}.png", cv2.IMREAD_GRAYSCALE)
    d = f"{OUT}/{pool}"
    out = []
    for r in rows:
        b = r["box"]
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        wc, wx, wy = crop(gray, cx, cy, 320, 160)
        lo, hi = np.percentile(wc, 1), np.percentile(wc, 99.5)
        ctx = cv2.cvtColor(cv2.resize(stretch(wc, lo, hi), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC),
                           cv2.COLOR_GRAY2BGR)
        for o in r["others"]:
            cv2.rectangle(ctx, (int((o[0] - wx) * 2), int((o[1] - wy) * 2)), (int((o[2] - wx) * 2), int((o[3] - wy) * 2)),
                          (255, 255, 0), 1)
        brackets(ctx, b, 2, wx, wy)
        ticks(ctx, r["hz"], 2, wx, wy)
        cv2.imwrite(f"{d}/{r['id']}_context.png", ctx)
        tc, tx, ty = crop(gray, cx, cy, 64, 32)
        lo2, hi2 = np.percentile(tc, 1), np.percentile(tc, 99.5)
        raw = cv2.cvtColor(cv2.resize(tc, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        st = cv2.cvtColor(cv2.resize(stretch(tc, lo2, hi2), None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST),
                          cv2.COLOR_GRAY2BGR)
        for im in (raw, st):
            brackets(im, b, 8, tx, ty, gap=8, arm=14)
            ticks(im, r["hz"], 8, tx, ty, length=16)
        cv2.imwrite(f"{d}/{r['id']}_detail.png", np.hstack([raw, np.full((raw.shape[0], 6, 3), 255, np.uint8), st]))
        out.append({k: r[k] for k in ("id", "file", "split", "box", "score", "label")} |
                   {"hz": [round(v, 4) for v in r["hz"]], "meas": measure(gray, b, r["hz"], r["others"], r["score"])})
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
    HZ = load_horizons()
    os.makedirs(f"{OUT}/{args.pool}", exist_ok=True)
    jobs = []
    for stem in sorted(gt):
        cs = [(b, s) for b, s in cand.get(stem, []) if s >= MIN_SCORE]
        if not cs:
            continue
        shape = cv2.imread(f"{IMG_DIR}/{stem}.png", cv2.IMREAD_GRAYSCALE).shape
        hz = HZ[stem]
        labels = label_candidates([{"file": stem + ".png", "box": b} for b, _ in cs], {stem: gt[stem]})
        rows = []
        for (b, s), l in zip(cs, labels):
            if not tier_b(b, s, hz, shape):
                continue
            others = [o for o, so in cs if so >= ACCEPT and so > s and o != b]
            rows.append({"id": f"{stem}_{int(b[0])}_{int(b[1])}_{int(b[2])}_{int(b[3])}", "file": stem + ".png",
                         "split": split[stem], "box": b, "score": s, "label": bool(l), "hz": hz, "others": others})
        if rows:
            jobs.append((args.pool, stem, rows))
    with Pool(args.workers) as p:
        res = [r for rs in p.imap_unordered(process, jobs) for r in rs]
    res.sort(key=lambda r: r["id"])
    with open(f"{OUT}/{args.pool}_manifest.jsonl", "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    for sp in sorted({r["split"] for r in res}):
        rs = [r for r in res if r["split"] == sp]
        pos = {p: sum(r["meas"]["position"] == p for r in rs) for p in ("below", "on", "above")}
        print(f"{args.pool}/{sp}: {len(rs)} tier-B candidates, {sum(r['label'] for r in rs)} vessels; position {pos}")


if __name__ == "__main__":
    main()
