"""
Candidate pools for the far-range verifier (2026-11-06).

Two-tier pipeline: detections >= ACCEPT (0.42) are accepted directly; the
verifier decides on
  det   RT-DETR-x candidates with score in [0.1, 0.42)
  res   residual peaks (horizon band, row-detrended, z >= 5, either polarity;
        video_far_recall.residual_cands) whose centre is inside no detection >= 0.1
pre-filtered by geometry context: bottom not above the sea horizon
(dy >= -1.5), dy <= 30, area < 600 px^2, and an apparent length of 2-150 m at
the waterline range when dy > 1.5.
Labels
  IR1000   pos: centre inside a GT box that no accepted detection covers;
           neg: overlaps no GT box (+2 px); otherwise 'ignore' (part / duplicate)
  videos   pos: centre inside the user-verified target box; ignore: overlaps the
           target box, or within 6 px of an accepted detection elsewhere
           (another real vessel); neg otherwise
Pools: irtrain (IR1000 train+val, video-grouped OOF detector), irtest (IR1000
test, production detector), video (5 receding-vessel videos; all far frames
+ every 4th other frame, 2 fps frames).
Per candidate: v2 measurements (render_tierb_inputs_v2.measure), residual z,
source; context (x2) and detail (x8 raw | stretched) renders.

  python far_pool.py --pool irtrain|irtest|video [--workers 16]
      -> results/far_inputs/<pool>/<id>_{context,detail}.png + <pool>_manifest.jsonl
"""
import argparse
import json
import os
from multiprocessing import Pool

import cv2
import numpy as np

from analyze_1248_pipeline_all import load_candidates, load_gt
from render_context_inputs import IMG_DIR
from render_tierb_inputs import ACCEPT, IFOV, brackets, crop, range_m, stretch
from render_tierb_inputs_v2 import load_horizons, measure, ticks
from video_far_recall import residual_cands

OUT = "results/far_inputs"
MIN_DET = 0.1
RES_Z = 5.0
FAR_KM = {"Case1_IR": 1.2, "Case2_IR": 99, "Case3_IR": 99, "Case4_IR": 99, "Case5_IR": 0.85}


def inside(b, g, pad=2):
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return g[0] - pad <= cx <= g[2] + pad and g[1] - pad <= cy <= g[3] + pad


def overlap(b, g, pad=2):
    return min(b[2], g[2] + pad) > max(b[0], g[0] - pad) and min(b[3], g[3] + pad) > max(b[1], g[1] - pad)


def geometry_ok(b, hz):
    a, c = hz
    dy = b[3] - (a * (b[0] + b[2]) / 2 + c)
    if dy < -1.5 or dy > 30 or (b[2] - b[0]) * (b[3] - b[1]) >= 600:
        return False
    if dy > 1.5:
        L = (b[2] - b[0]) * IFOV * range_m(dy)
        if not 2.0 <= L <= 150.0:
            return False
    return True


def candidates(g, hz, dets):
    """-> list of (box, det_score, z, source), accepted boxes"""
    acc = [b for b, s in dets if s >= ACCEPT]
    lo = [(b, s) for b, s in dets if MIN_DET <= s < ACCEPT]
    allb = [b for b, s in dets if s >= MIN_DET]
    res = residual_cands(g, hz, RES_Z)
    out = []
    for b, s in lo:
        z = max([zz for rb, zz in res if inside(rb, b, 0)], default=0.0)
        out.append((b, s, z, "det"))
    for rb, z in res:
        if not any(inside(rb, b, 2) for b in allb):
            out.append((rb, 0.0, z, "res"))
    return [c for c in out if geometry_ok(c[0], hz)], acc


def render(gray, r, d):
    b = r["box"]
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    wc, wx, wy = crop(gray, cx, cy, 320, 160)
    lo, hi = np.percentile(wc, 1), np.percentile(wc, 99.5)
    ctx = cv2.cvtColor(cv2.resize(stretch(wc, lo, hi), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR)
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


def job(args):
    pool, key, path, hz, dets, gts, mode, extra = args
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    cs, acc = candidates(gray, hz, dets)
    d = f"{OUT}/{pool}"
    out = []
    for b, s, z, src in cs:
        if mode == "ir":
            covered = lambda g: any(inside(g, a, 0) for a in acc)        # vessel already accepted
            if any(inside(b, g) and not covered(g) for g in gts):
                lab = "pos"
            elif not any(overlap(b, g) for g in gts):
                lab = "neg"
            else:
                lab = "ignore"
        else:
            tgt = gts[0]
            if inside(b, tgt):
                lab = "pos"
            elif overlap(b, tgt) or any(overlap(b, a, 6) for a in acc):
                lab = "ignore"
            else:
                lab = "neg"
        if lab == "ignore":
            continue
        rid = f"{key}_{int(b[0])}_{int(b[1])}_{int(b[2])}_{int(b[3])}_{src}"
        r = {"id": rid, "key": key, "src": src, "box": [round(v, 1) for v in b], "score": round(s, 4),
             "z": round(z, 2), "label": lab == "pos", "hz": [round(v, 4) for v in hz], "others": acc, **extra}
        m = measure(gray, b, hz, acc, s)
        r["meas"] = m | {"res_z": round(z, 1), "source": src}
        render(gray, r, d)
        r.pop("others")
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, choices=["irtrain", "irtest", "video"])
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    os.makedirs(f"{OUT}/{args.pool}", exist_ok=True)
    jobs = []
    if args.pool in ("irtrain", "irtest"):
        HZ = load_horizons()
        if args.pool == "irtrain":
            gva = load_gt("val")
            gt = {**load_gt("train"), **gva}
            cand = load_candidates("results/trainval_candidates_rtdetrx_oof.jsonl")
            split = lambda s: "val" if s in gva else "train"
        else:
            gt = load_gt("test")
            cand = load_candidates("ir_detector/results/test_candidates_rtdetrx_raw.jsonl")
            split = lambda s: "test"
        for s in sorted(gt):
            jobs.append((args.pool, s, f"{IMG_DIR}/{s}.png", HZ[s], cand.get(s, []), gt[s], "ir",
                         {"file": s + ".png", "split": split(s)}))
    else:
        H = {}
        for l in open("results/videos/horizon.jsonl"):
            r = json.loads(l)
            H[r["frame"]] = r["hz"]
        D = {json.loads(l)["frame"]: json.loads(l) for l in open("results/videos/dets.jsonl")}
        for case, far in FAR_KM.items():
            G = {json.loads(l)["idx"]: json.loads(l) for l in open(f"gt/video_gt_{case}.jsonl")}
            RF = {json.loads(l)["idx"]: json.loads(l)["R_fit"] for l in open(f"results/videos/range_{case}.jsonl")}
            ks = sorted(k for k in G if k % 15 == 0 and not G[k]["low_conf"])
            for n, k in enumerate(ks):
                isfar = RF.get(k, 0) / 1000 >= far
                if not isfar and n % 4:
                    continue
                f = f"results/videos/frames/{case}/f{k:06d}.png"
                d = D[f]
                jobs.append((args.pool, f"{case}_f{k:06d}", f, H[f], list(zip(d["boxes"], d["scores"])), [G[k]["box"]],
                             "video", {"file": f, "case": case, "idx": k, "far": isfar, "R_fit": RF.get(k),
                                       "split": "video"}))
    with Pool(args.workers) as p:
        res = [r for rs in p.imap_unordered(job, jobs, chunksize=4) for r in rs]
    res.sort(key=lambda r: r["id"])
    with open(f"{OUT}/{args.pool}_manifest.jsonl", "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    for sp in sorted({r["split"] for r in res}):
        rs = [r for r in res if r["split"] == sp]
        print(f"{args.pool}/{sp}: {len(rs)} candidates ({sum(r['label'] for r in rs)} pos) from {len(jobs)} frames; "
              f"det {sum(r['src'] == 'det' for r in rs)} (pos {sum(r['label'] for r in rs if r['src'] == 'det')}), "
              f"res {sum(r['src'] == 'res' for r in rs)} (pos {sum(r['label'] for r in rs if r['src'] == 'res')})")
    if args.pool == "video":
        for case in FAR_KM:
            rs = [r for r in res if r["case"] == case and r["far"]]
            if rs:
                print(f"  {case} far: {len(rs)} candidates, {sum(r['label'] for r in rs)} pos")


if __name__ == "__main__":
    main()
