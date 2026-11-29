"""
Motion evidence for far IR candidates (2026-11-08), from the raw AGC 8-bit
videos (IR_moreDB: ~/hdd10TB/datasets/IR_moreDB, IR1000: rawData/).
Motivation: an islet in front of an island was labelled vessel and every
single-frame model gave it p(vessel) ~0.95; what separated it was that it did
not move relative to the island over minutes.

For each candidate (frame k, box b) and each neighbour frame k + d*fps,
d in (-10, -6, -3, +3, +6, +10) s:
  background shift  dB: masked NCC of the surroundings (box expanded to
                    >= 120 x 40 px, the box itself masked out) searched +-80 px;
                    valid only if the surroundings have texture (median |Sobel x|
                    over the template >= TEX_MIN) and the match peak >= 0.6
  target            at the background-predicted position (box + dB), search
                    +-max(6, w) px horizontally, +-3 px vertically, on the
                    row-detrended image: peak contrast and the half-max centroid
  present           peak contrast >= 0.5 x the candidate's own contrast
  relative motion   centroid(neighbour) - centroid(candidate) - dB  (px)
Summary per candidate:
  track_s           how far (s) the target was followed in either direction
  transient         lost already at +-3 s in every direction where it stayed inside
                    the frame (a target leaving the frame is not "lost")
  persistence       fraction of neighbour frames where the target is present
  landmark          True if the background shift is valid in >= 2 frames
                    (fixed landmark texture nearby: land, island, coast)
  rel_px_s          |slope| of the relative x displacement vs time (least squares
                    through 0, >= 2 frames); positions by sub-pixel NCC of the box
                    (padded 3 px), the background shift sub-pixel too
  rel_m_s           rel_px_s * IFOV * range (when the range is known)
  img_px_s          apparent image motion (no background correction), used when
                    no landmark is available (camera motion not removed)

  python motion_evidence.py [--workers 12] -> results/far_inputs/motion.jsonl
"""
import argparse
import json
import os
from multiprocessing import Pool

import cv2
import numpy as np

from render_context_inputs import IMG_DIR
from render_tierb_inputs import IFOV

MDB = "~/hdd10TB/datasets/IR_moreDB"
DT = (3, 6, 10, 20, 30, 60)   # tracked outward in both directions
TEX_MIN = 2.0


def video_of(r, q):
    if r["data"] == "moredb":
        fps = 15 if r["video"].startswith(("V3", "V7")) else 30
        k = int(os.path.basename(r["file"]).split(".")[0][1:])
        return f"{MDB}/{r['video']}.avi", k, fps
    qq = q[r["file"].rsplit(".", 1)[0]]
    return f"rawData/{qq['video']}", qq["local_idx"], 30


def detrend(g, x0, x1, y0, y1, pad=20):
    """row-detrended patch g[y0:y1, x0:x1] (each row minus the median of a wider strip)"""
    H, W = g.shape
    a, b = max(0, x0 - pad), min(W, x1 + pad)
    strip = g[y0:y1, a:b]
    return g[y0:y1, x0:x1] - np.median(strip, axis=1, keepdims=True)


def subpix(m, loc):
    """parabolic sub-pixel refinement of a correlation peak"""
    x, y = loc
    dx = dy = 0.0
    if 0 < x < m.shape[1] - 1:
        a, b, c = m[y, x - 1], m[y, x], m[y, x + 1]
        den = a - 2 * b + c
        dx = 0.5 * (a - c) / den if den < 0 else 0.0
    if 0 < y < m.shape[0] - 1:
        a, b, c = m[y - 1, x], m[y, x], m[y + 1, x]
        den = a - 2 * b + c
        dy = 0.5 * (a - c) / den if den < 0 else 0.0
    return x + float(np.clip(dx, -0.5, 0.5)), y + float(np.clip(dy, -0.5, 0.5))


def centroid(p):
    m = p.max()
    if m <= 0:
        return None, 0.0
    w = np.where(p >= 0.5 * m, p, 0)
    ys, xs = np.mgrid[0:p.shape[0], 0:p.shape[1]]
    return (float((w * xs).sum() / w.sum()), float((w * ys).sum() / w.sum())), float(m)


def bg_shift(g0, g1, b, S=150, TW=48, TH=32):
    """background shift = median over tiles left / right of the target (robust to another moving object
    in one tile); a tile counts if it has horizontal texture (median |Sobel x| >= TEX_MIN) and NCC >= 0.7.
    -> (dx, dy) or None, fraction of usable tiles, median tile texture"""
    H, W = g0.shape
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    hw = (b[2] - b[0]) / 2 + 4
    shifts, texs, n = [], [], 0
    for ox in (-hw - 140, -hw - 90, -hw - 40, hw + 40, hw + 90, hw + 140):
        for oy in (-10, 0):
            x0, y0 = int(cx + ox - TW / 2), int(cy + oy - TH / 2)
            if x0 < 0 or y0 < 0 or x0 + TW > W or y0 + TH > H:
                continue
            n += 1
            T = g0[y0:y0 + TH, x0:x0 + TW]
            tex = float(np.median(np.abs(cv2.Sobel(T, cv2.CV_32F, 1, 0, ksize=3))))
            texs.append(tex)
            if tex < TEX_MIN or T.std() < 1:
                continue
            sx0, sy0 = max(0, x0 - S), max(0, y0 - 20)
            I = g1[sy0:min(H, y0 + TH + 20), sx0:min(W, x0 + TW + S)]
            if I.shape[0] < TH or I.shape[1] < TW:
                continue
            m = cv2.matchTemplate(I, T, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(m)
            if mx < 0.7:
                continue
            px, py = subpix(m, loc)
            shifts.append((px + sx0 - x0, py + sy0 - y0))
    if len(shifts) < 2:
        return None, len(shifts) / max(n, 1), float(np.median(texs)) if texs else 0.0
    s = np.array(shifts)
    med = np.median(s, 0)
    ok = np.abs(s[:, 0] - med[0]) <= 1.5          # tiles agreeing with the median (others: moving objects)
    if ok.sum() < 2:
        return None, 0.0, float(np.median(texs))
    return tuple(np.median(s[ok], 0)), ok.sum() / n, float(np.median(texs))


def bg_shift_v1(g0, g1, b):
    H, W = g0.shape
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    tw, th = max(120, 6 * (b[2] - b[0])), max(40, 4 * (b[3] - b[1]))
    x0, x1 = int(max(0, cx - tw / 2)), int(min(W, cx + tw / 2))
    y0, y1 = int(max(0, cy - th / 2)), int(min(H, cy + th / 2))
    T = g0[y0:y1, x0:x1].astype(np.float32)
    mask = np.ones_like(T, np.uint8)
    mask[max(0, int(b[1]) - 2 - y0):int(np.ceil(b[3])) + 2 - y0, max(0, int(b[0]) - 2 - x0):int(np.ceil(b[2])) + 2 - x0] = 0
    tex = float(np.median(np.abs(cv2.Sobel(T, cv2.CV_32F, 1, 0, ksize=3))[mask > 0]))
    S = 150
    sx0, sx1, sy0, sy1 = max(0, x0 - S), min(W, x1 + S), max(0, y0 - 20), min(H, y1 + 20)
    I = g1[sy0:sy1, sx0:sx1].astype(np.float32)
    if I.shape[0] < T.shape[0] or I.shape[1] < T.shape[1]:
        return None, 0.0, tex
    m = cv2.matchTemplate(I, T, cv2.TM_CCOEFF_NORMED, mask=mask.astype(np.float32))
    m = np.nan_to_num(m, nan=-1, posinf=-1, neginf=-1)
    _, mx, _, loc = cv2.minMaxLoc(m)
    px, py = subpix(m, loc)
    return (px + sx0 - x0, py + sy0 - y0), float(mx), tex


def target_at(g, b, dx, dy):
    H, W = g.shape
    w = b[2] - b[0]
    rx, ry = max(6, w), 3
    x0, x1 = int(max(0, b[0] + dx - rx)), int(min(W, np.ceil(b[2] + dx + rx)))
    y0, y1 = int(max(0, b[1] + dy - ry)), int(min(H, np.ceil(b[3] + dy + ry)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None, 0.0
    p = detrend(g, x0, x1, y0, y1)
    c, m = centroid(p)
    return ((c[0] + x0, c[1] + y0) if c else None), m


def target_ncc(g0, g1, b, px, py, r):
    """sub-pixel NCC of the target on row-detrended images (removes the horizon edge that otherwise
    dominates the template of a few-pixel target); search +-r px horizontally, +-3 px vertically around
    the predicted shift (px, py). -> shift, NCC peak"""
    H, W = g0.shape
    x0, y0 = int(max(0, np.floor(b[0]) - 2)), int(max(0, np.floor(b[1]) - 2))
    x1, y1 = int(min(W, np.ceil(b[2]) + 2)), int(min(H, np.ceil(b[3]) + 2))
    T = detrend(g0, x0, x1, y0, y1, pad=30)
    if T.std() < 1e-3:
        return None, -1.0
    sx0, sx1 = int(max(0, x0 + px - r)), int(min(W, x1 + px + r))
    sy0, sy1 = int(max(0, y0 + py - 3)), int(min(H, y1 + py + 3))
    if sy1 - sy0 < T.shape[0] or sx1 - sx0 < T.shape[1]:
        return None, -1.0
    I = detrend(g1, sx0, sx1, sy0, sy1, pad=30)
    m = cv2.matchTemplate(I.astype(np.float32), T.astype(np.float32), cv2.TM_CCOEFF_NORMED)
    m = np.nan_to_num(m, nan=-1)
    _, mx, _, loc = cv2.minMaxLoc(m)
    qx, qy = subpix(m, loc)
    return (qx + sx0 - x0, qy + sy0 - y0), float(mx)


def job(args):
    path, items = args
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cache = {}

    def frame(i):
        if i not in cache:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, f = cap.read()
            cache[i] = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) if ok else None
        return cache[i]

    out = []
    for r, k, fps, g0 in sorted(items, key=lambda t: t[1]):
        b = r["box"]
        c0, m0 = target_at(g0, b, 0, 0)
        rec = {"id": r["id"], "frames": 0, "present": 0, "valid_bg": 0, "rel": [], "img": []}
        w = b[2] - b[0]
        H0, W0 = g0.shape
        lost_early, dirs, track = 0, 0, 0
        for sgn in (-1, 1):
            prev_d, prev_rel = 0, 0.0
            for d in DT:
                i = k + sgn * int(round(d * fps))
                if not 0 <= i < n:
                    break
                g1 = frame(i)
                if g1 is None or g1.shape != g0.shape:
                    break
                rec["frames"] += 1
                sh, sc, tex = bg_shift(g0, g1, b)
                ok_bg = sh is not None
                bx, by_ = sh if ok_bg else (0.0, 0.0)
                pred = prev_rel * d / prev_d if prev_d else 0.0          # constant relative velocity
                if b[0] + bx + pred < 1 or b[2] + bx + pred > W0 - 1:
                    break                                              # predicted outside the frame: not "lost"
                if d == DT[0]:
                    dirs += 1
                r_s = int(np.ceil(4 + 0.5 * w + 0.1 * d))
                t, nc = target_ncc(g0, g1, b, bx + pred, by_, r_s)
                if t is None:
                    break
                c1, m1 = target_at(g1, b, t[0], t[1])
                pres = nc >= 0.5 and m1 >= 0.5 * max(m0, 1e-6)
                rec["valid_bg"] += ok_bg
                if not pres:
                    lost_early += d == DT[0]
                    break                                              # lost: stop this direction
                track = max(track, d)
                rec["present"] += 1
                rel = t[0] - bx
                (rec["rel"] if ok_bg else rec["img"]).append((sgn * d, rel if ok_bg else t[0]))
                prev_d, prev_rel = d, rel
        rng = r["meas"].get("range_m") or r["meas"].get("range_min_m")
        def slope(v):
            if len(v) < 2:
                return None
            d, x = np.array(v, float).T
            return abs(float((d * x).sum() / (d * d).sum()))
        rx, ix = slope(rec["rel"]), slope(rec["img"])
        span = max((abs(d) for d, _ in rec["rel"]), default=0)
        out.append({"id": r["id"], "frames": rec["frames"], "span_s": span,
                    "rel_disp_px": None if rx is None else round(rx * span, 1),
                    "persistence": round(rec["present"] / (2 * len(DT)), 2),
                    "track_s": track, "dirs": dirs, "lost_early": lost_early,
                    "transient": dirs > 0 and lost_early == dirs and not (b[0] <= 1 or b[2] >= W0 - 1),
                    "landmark": rec["valid_bg"] >= 2,
                    "rel_px_s": None if rx is None else round(rx, 2),
                    "rel_m_s": None if rx is None or not rng else round(rx * IFOV * rng, 1),
                    "img_px_s": None if ix is None else round(ix, 2),
                    "contrast0": round(m0, 1)})
        if len(cache) > 64:
            cache.clear()
    cap.release()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open("results/far_inputs/cv_manifest.jsonl")]
    q = {json.loads(l)["file"].rsplit(".", 1)[0]: json.loads(l) for l in open("gt/ir1000_queue.jsonl")}
    by = {}
    img = {}
    for r in rows:
        path, k, fps = video_of(r, q)
        f = r["file"] if "/" in r["file"] else f"{IMG_DIR}/{r['file'].rsplit('.', 1)[0]}.png"
        if f not in img:
            img[f] = None
        by.setdefault(path, []).append((r, k, fps, f))
    jobs = []
    for path, its in by.items():
        jobs.append((path, its))

    def load(items):
        return [(r, k, fps, cv2.imread(f, cv2.IMREAD_GRAYSCALE).astype(np.float32)) for r, k, fps, f in items]

    # split long videos into chunks so the pool stays busy
    chunks = []
    for path, its in jobs:
        its = sorted(its, key=lambda t: t[1])
        for s in range(0, len(its), 60):
            chunks.append((path, its[s:s + 60]))
    with Pool(a.workers) as p:
        res = []
        for i, o in enumerate(p.imap_unordered(_job_loaded, chunks), 1):
            res += o
            if i % 20 == 0:
                print(f"  {i}/{len(chunks)} chunks", flush=True)
    with open("results/far_inputs/motion.jsonl", "w") as f:
        for o in res:
            f.write(json.dumps(o) + "\n")
    print(len(res), "rows")


def _job_loaded(args):
    path, its = args
    return job((path, [(r, k, fps, cv2.imread(f, cv2.IMREAD_GRAYSCALE).astype(np.float32)) for r, k, fps, f in its]))


if __name__ == "__main__":
    main()
