"""
Extra measurements for the far VLM v3.1 rationale (2026-11-08), from the
user's review of a moored fishing boat next to a quay (IR1000 072375):
  edge         the box touches the image border -> the object is cut, its
               length is a lower bound
  local_z      peak vs the surrounding ring (median / MAD of the ring): the
               row-strip z is deflated when a brighter structure shares the
               rows (quay, coast), the ring is not
  attach_px    how far a contiguous warm run through the box rows extends
               beyond the box (warm = above sea + half the target's peak
               contrast); long run -> attached to an extended warm structure
               (quay, breakwater, coast)
  snr_sea      (peak - sea below) / sensor noise sigma (from horizontal pixel
               differences of the sea patch): "near the noise" only below 3
  side_warm    warmer adjacent side strip (2w, same rows) minus the sea
               below the target (gray levels)
  python meas_extra.py -> results/far_inputs/meas_extra.jsonl
"""
import json
from multiprocessing import Pool

import cv2
import numpy as np

from render_context_inputs import IMG_DIR


def path(r):
    return r["file"] if "/" in r["file"] else f"{IMG_DIR}/{r['file']}"


def extra(g, b):
    H, W = g.shape
    x1, y1, x2, y2 = int(np.floor(b[0])), int(np.floor(b[1])), int(np.ceil(b[2])), int(np.ceil(b[3]))
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, max(x2, x1 + 1)), min(H, max(y2, y1 + 1))
    w, h = x2 - x1, y2 - y1
    edge = b[0] <= 1 or b[2] >= W - 1.5 or b[1] <= 1 or b[3] >= H - 1.5
    inner = g[y1:y2, x1:x2]
    r = max(4, max(w, h))
    Y1, Y2, X1, X2 = max(0, y1 - r), min(H, y2 + r), max(0, x1 - r), min(W, x2 + r)
    m = np.ones((Y2 - Y1, X2 - X1), bool)
    m[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1] = False
    ring = g[Y1:Y2, X1:X2][m]
    med = float(np.median(ring))
    mad = float(np.median(np.abs(ring - med)))
    peak = float(inner.max())
    local_z = (peak - med) / (1.4826 * mad + 1.0)
    sea = g[min(H - 1, y2 + 2):min(H, y2 + 2 + max(6, h)), max(0, x1 - w):min(W, x2 + w)]
    sea_med = float(np.median(sea)) if sea.size else med
    thr = sea_med + 0.5 * max(peak - sea_med, 10)
    best = 0
    for y in range(y1, y2):
        row = g[y] > thr
        cols = np.nonzero(row[x1:x2])[0]
        if not cols.size:
            continue
        lo = hi = x1 + cols[0]
        while lo > 0 and row[lo - 1]:
            lo -= 1
        hi = x1 + cols[-1]
        while hi < W - 1 and row[hi + 1]:
            hi += 1
        best = max(best, (x1 - lo) + (hi - (x2 - 1)))
    sw = max(2 * w, 6)
    sides = [g[y1:y2, max(0, x1 - sw):x1], g[y1:y2, x2:min(W, x2 + sw)]]
    side = max((float(np.median(s)) for s in sides if s.size), default=sea_med)
    # sensor / sea noise: horizontal first differences in the sea patch below (robust sigma / sqrt 2)
    if sea.shape[1] > 2 and sea.shape[0] > 0:
        d = np.diff(sea, axis=1).ravel()
        noise = max(1.4826 * float(np.median(np.abs(d - np.median(d)))) / np.sqrt(2), 0.5)
    else:
        noise = 1.0
    snr = (peak - sea_med) / noise
    return {"noise": round(noise, 2), "snr_sea": round(snr, 1), "contrast_sea": round(peak - sea_med, 1), "edge": bool(edge), "local_contrast": round(peak - med, 1), "local_z": round(local_z, 2),
            "attach_px": int(max(0, best)), "side_warm": round(side - sea_med, 1)}


def job(rs):
    g = cv2.imread(path(rs[0]), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    return [{"id": r["id"], **extra(g, r["box"])} for r in rs]


def main():
    rows = [json.loads(l) for l in open("results/far_inputs/cv_manifest.jsonl")]
    by = {}
    for r in rows:
        by.setdefault(path(r), []).append(r)
    with Pool(16) as p:
        out = [o for res in p.imap_unordered(job, by.values(), chunksize=8) for o in res]
    with open("results/far_inputs/meas_extra.jsonl", "w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    print(len(out), "rows")


if __name__ == "__main__":
    main()
