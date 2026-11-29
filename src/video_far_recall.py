"""
Far-range recall on the receding-vessel videos (2026-11-06): can candidate
generation beyond the detector's confident output recover the vessel in the
frames where RT-DETR-x gives up, and can context remove the extra clutter?

Frames: 2 fps frames with user-verified GT (gt/video_gt_<case>.jsonl, low-conf
frames excluded). "Far" = R_fit >= FAR_KM[case] (video_range_analysis.py).
Candidate sources
  det@T     RT-DETR-x boxes with score >= T (T = 0.42, 0.2, 0.1, 0.05)
  res@z     residual peaks: band along the learned horizon (-12..+24 px),
            each row minus its 1 x 41 running median, / sigma-clipped std;
            8-connected blobs >= z (either polarity)
Hit: candidate centre inside the GT box (+2 px). Clutter (FP): a candidate
that is neither the target nor within 6 px of another confident detection
(>= 0.42, i.e. most likely another real vessel).
Context filters (cumulative)
  sea       candidate bottom not above the sea horizon (dy >= -1.5)
  size      apparent width consistent with a vessel at the waterline range
            (length 2-150 m when dy > 1.5)
  persist   a candidate of the same source within PERSIST_PX at -0.5 s AND
            +0.5 s after camera-motion compensation (phase correlation)

  python video_far_recall.py      -> results/videos/far_recall.txt
"""
import json
import math

import cv2
import numpy as np
from scipy.ndimage import label, map_coordinates, median_filter

from render_tierb_inputs import IFOV, range_m

CASES = {"Case1_IR": 1.2, "Case2_IR": 99, "Case3_IR": 99, "Case4_IR": 99, "Case5_IR": 0.85}
K = np.arange(-12, 25)
PERSIST_PX = 5.0
DET_T = [0.42, 0.2, 0.1, 0.05]
RES_Z = [8, 6, 5, 4]
SOURCES = (("det", DET_T), ("res", RES_Z), ("det0.42+res5", [1.0]), ("det0.1+res5", [1.0]))


def clipped_std(v):
    v = v.ravel()
    for _ in range(3):
        s = v.std() + 1e-6
        v = v[np.abs(v - v.mean()) < 3 * s]
    return max(float(v.std()), 0.3)


def residual_cands(g, hz, zmin):
    H, W = g.shape
    a, c = hz
    xs = np.arange(W)
    Y = (a * xs + c)[None, :] + K[:, None]
    band = map_coordinates(g.astype(np.float32), [Y, np.broadcast_to(xs, Y.shape)], order=1, mode="nearest")
    res = band - median_filter(band, size=(1, 41), mode="reflect")
    z = res / clipped_std(res)
    out = []
    for pol in (1, -1):
        lab, n = label(pol * z >= zmin, structure=np.ones((3, 3)))
        for i in range(1, n + 1):
            yy, xx = np.nonzero(lab == i)
            if len(xx) > 400:
                continue
            x1, x2 = xx.min(), xx.max() + 1
            y0 = a * (x1 + x2) / 2 + c
            out.append(([float(x1), float(y0 + K[yy.min()]), float(x2), float(y0 + K[yy.max()] + 1)],
                        float((pol * z[yy, xx]).max())))
    return out


def centre(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def inside(b, g, pad=2):
    cx, cy = centre(b)
    return g[0] - pad <= cx <= g[2] + pad and g[1] - pad <= cy <= g[3] + pad


def near(b, o, pad=6):
    return min(b[2], o[2] + pad) > max(b[0], o[0] - pad) and min(b[3], o[3] + pad) > max(b[1], o[1] - pad)


def ctx_ok(b, hz, level):
    a, c = hz
    dy = b[3] - (a * (b[0] + b[2]) / 2 + c)
    if level >= 1 and dy < -1.5:
        return False
    if level >= 2 and dy > 1.5:
        L = (b[2] - b[0]) * IFOV * range_m(dy)
        if not 2.0 <= L <= 150.0:
            return False
    return True


def main():
    lines = []
    tot = {}
    for case, far_km in CASES.items():
        G = {json.loads(l)["idx"]: json.loads(l) for l in open(f"gt/video_gt_{case}.jsonl")}
        RF = {json.loads(l)["idx"]: json.loads(l)["R_fit"] for l in open(f"results/videos/range_{case}.jsonl")}
        HZ = {int(json.loads(l)["frame"][-10:-4]): json.loads(l)["hz"] for l in open("results/videos/horizon.jsonl")
              if f"/{case}/" in l}
        D = {int(json.loads(l)["frame"][-10:-4]): json.loads(l) for l in open("results/videos/dets.jsonl") if f"/{case}/" in l}
        frames = sorted(k for k in HZ if k in G and not G[k]["low_conf"])
        allk = sorted(set(frames) | {k - 15 for k in frames} | {k + 15 for k in frames})
        allk = [k for k in allk if k in HZ]
        cand, gray = {}, {}
        for k in allk:
            g = cv2.imread(f"results/videos/frames/{case}/f{k:06d}.png", cv2.IMREAD_GRAYSCALE)
            a, c = HZ[k]
            yc = int(round(a * g.shape[1] / 2 + c))
            gray[k] = (g[max(0, yc - 30):max(0, yc - 30) + 60].astype(np.float32), yc)   # horizon band
            dets = [(b, s) for b, s in zip(D[k]["boxes"], D[k]["scores"])]
            res = residual_cands(g, HZ[k], min(RES_Z))
            cand[k] = {"det": dets, "res": res,
                       "det0.42+res5": [(b, 1.0) for b, s in dets if s >= 0.42] + [(b, 1.0) for b, z in res if z >= 5],
                       "det0.1+res5": [(b, 1.0) for b, s in dets if s >= 0.1] + [(b, 1.0) for b, z in res if z >= 5]}
        shift = {}
        for k in allk:
            if k - 15 in gray and gray[k - 15][0].shape == gray[k][0].shape:
                (dx, dy), _ = cv2.phaseCorrelate(gray[k - 15][0], gray[k][0])
                # each band is anchored on its own frame's horizon -> add the horizon displacement
                shift[(k - 15, k)] = (dx, dy + gray[k][1] - gray[k - 15][1])

        def persists(src, b, k, thr):
            """some low-threshold evidence (det >= 0.05 or residual z >= 4) at -0.5 s and +0.5 s near the
            camera-motion-compensated position."""
            cx, cy = centre(b)
            rad = max(6.0, 0.6 * (b[2] - b[0]))
            for j, sgn in ((k - 15, -1), (k + 15, 1)):
                if j not in cand:
                    return False
                key = (j, k) if sgn < 0 else (k, j)
                if key not in shift:
                    return False
                dx, dy = shift[key]
                px, py = (cx - dx, cy - dy) if sgn < 0 else (cx + dx, cy + dy)
                if not any(math.hypot(centre(o)[0] - px, centre(o)[1] - py) <= rad
                           for o, s in cand[j]["det"] + cand[j]["res"]):
                    return False
            return True

        for subset in ("far", "all"):
            ks = [k for k in frames if (RF.get(k, 0) / 1000 >= far_km if subset == "far" else True)]
            if not ks:
                continue
            lines.append(f"\n== {case} {subset}: {len(ks)} frames (2 fps)")
            lines.append(f"  {'source':10s} {'none':>17s} {'+sea':>17s} {'+size':>17s} {'+persist':>17s}   (recall / clutter per frame)")
            for src, thrs in SOURCES:
                for thr in thrs:
                    row = []
                    for level in range(4):
                        hit, fp = 0, 0
                        for k in ks:
                            gt = G[k]["box"]
                            conf = [o for o, s in cand[k]["det"] if s >= 0.42 and not inside(o, gt)]
                            ok = [b for b, s in cand[k][src] if s >= thr and ctx_ok(b, HZ[k], min(level, 2))
                                  and (level < 3 or persists(src, b, k, thr))]
                            hit += any(inside(b, gt) for b in ok)
                            fp += sum(1 for b in ok if not inside(b, gt) and not near(b, gt)
                                      and not any(near(b, o) for o in conf))
                        row.append((hit / len(ks), fp / len(ks)))
                        t = tot.setdefault((subset, src, thr, level), [0, 0, 0])
                        t[0] += hit
                        t[1] += fp
                        t[2] += len(ks)
                    lines.append(f"  {src + '@' + str(thr):16s}" + "".join(f"   {r:5.2f} / {f:6.2f}" for r, f in row))
        print(f"{case} done", flush=True)
    for subset in ("far", "all"):
        lines.append(f"\n== pooled {subset}")
        for src, thrs in SOURCES:
            for thr in thrs:
                lines.append(f"  {src + '@' + str(thr):16s}" + "".join(
                    f"   {tot[(subset, src, thr, l)][0] / tot[(subset, src, thr, l)][2]:5.2f} / "
                    f"{tot[(subset, src, thr, l)][1] / tot[(subset, src, thr, l)][2]:6.2f}" for l in range(4)))
    txt = "\n".join(lines)
    print(txt)
    open("results/videos/far_recall.txt", "w").write(txt + "\n")


if __name__ == "__main__":
    main()
