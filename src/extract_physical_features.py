"""
Physics-feature verifier, step 1 (2026-11-04): hand-designed physical
features for every ambiguous-band candidate (same pools / ids as
render_context_inputs.py), for the feature -> classifier -> grounded VLM
report pipeline.

Motivation: the image-only LoRA verifier reached only AUC ~0.64 in the band
and added nothing in fusion, while 12 crude manifest features in an
ExtraTrees already beat the detector score (AUC +0.03..0.06 on all five
detectors). So the decision is moved to measurable physical quantities, which
also become the grounding evidence of the report.

Groups (prefix in the feature name). Intensities are 8-bit gray levels, a
proxy for apparent temperature (radiometric values are kept for later work):
  geo_   size, aspect, position, image-border distance
  shp_   hot-pixel segmentation inside the box (> ring mean + 2 ring std):
         fill, blobs, eccentricity, solidity, column-profile peaks
         (superstructure), left-right symmetry, edge sharpness
  thm_   CRI (box mean - ring mean), SCR (CRI / ring std), peak SCR,
         multi-scale local contrast measure (LCM, cells 3/5/7), internal
         uniformity, ring statistics
  frq_   spatial frequency of the crop and of the ring: low/mid/high radial
         band energy, horizontal-stripe (wave) orientation ratio, spectral
         slope; Laplacian energy of the box
  ctx_   horizon (row-profile gradient, tilt fit on column strips): signed
         distance, strength, above/below; clutter/edge density at 2 scales;
         coastal-structure proxy (edge density and intensity anomaly of the
         horizon band around the candidate column). (Counts of other
         candidates are left out: the test pool is a union over five
         detectors, so they would not mean the same thing as in the OOF pool.)
  cst_   coastal / directional contrast (added 2026-11-04 after the error
         anatomy: residual misses are mostly land-backed low-contrast
         vessels): CRI / SCR against the same rows left+right, against
         above and below separately, up-minus-down background, column-profile
         z-score of the candidate within its row strip, local sea/land
         boundary bump, vertical-edge ratio inside vs beside
  tmp_   +-1 s of raw video every 2nd frame (31 frames, 15 Hz), each aligned
         to the key frame by local template matching (render_context_inputs.
         local_shift, chained with constant-velocity prediction, stop at
         NCC < 0.85): coverage, target-patch persistence (NCC after +-3 px
         refine), residual motion (jitter, drift, linearity), CRI time series
         (mean / cv / min ratio / fraction kept), temporal spectrum of the
         CRI series (high-frequency > 2 Hz fraction, dominant frequency,
         flatness: flicker of glint / waves vs a steady vessel), per-pixel
         temporal std inside the box vs the ring
Missing values (e.g. no aligned frames) are NaN.

  python extract_physical_features.py --pool oof|val|test
  -> results/physical_features/{pool}.jsonl  {id, file, box, label, split, det_scores, feat: {...}}
"""
import argparse
import json
import os
from multiprocessing import Pool

import cv2
import numpy as np

from render_context_inputs import IMG_DIR, local_shift

CTX_DIR = "results/context_inputs"
OUT = "results/physical_features"
T_OFFSETS = list(range(-30, 31, 2))  # 31 frames, 15 Hz
FPS = 15.0
NAN = float("nan")


def clip_box(box, W, H):
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    x1, y1 = min(max(0, x1), W - 1), min(max(0, y1), H - 1)
    return x1, y1, min(W, max(x2, x1 + 1)), min(H, max(y2, y1 + 1))


def ring_mask(gray, b):
    """(window coords, ring mask) around clipped box b, ring width max(4, box size)."""
    H, W = gray.shape
    x1, y1, x2, y2 = b
    r = max(4, max(x2 - x1, y2 - y1))
    X1, Y1, X2, Y2 = max(0, x1 - r), max(0, y1 - r), min(W, x2 + r), min(H, y2 + r)
    m = np.ones((Y2 - Y1, X2 - X1), bool)
    m[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1] = False
    return (X1, Y1, X2, Y2), m


def cri(gray, b):
    (X1, Y1, X2, Y2), m = ring_mask(gray, b)
    win = gray[Y1:Y2, X1:X2].astype(np.float32)
    inner = gray[b[1]:b[3], b[0]:b[2]].astype(np.float32)
    return float(inner.mean() - win[m].mean())


# ---------------------------------------------------------------- per image

def horizon(gray):
    """Row of the strongest smoothed row-mean gradient, refined per column
    strip and fit as a line y = a*x + c. Returns (a, c, strength)."""
    H, W = gray.shape
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 3)
    lo, hi = int(0.05 * H), int(0.95 * H)
    prof = np.abs(np.diff(g.mean(1)))[lo:hi]
    y0 = lo + int(prof.argmax())
    strength = float(prof.max() / (gray.std() + 1e-6))
    xs, ys = [], []
    for k in range(8):
        sl = g[:, k * W // 8:(k + 1) * W // 8].mean(1)
        a, b = max(lo, y0 - 30), min(hi, y0 + 30)
        d = np.abs(np.diff(sl))[a:b]
        if d.size:
            xs.append((k + 0.5) * W / 8)
            ys.append(a + int(d.argmax()))
    if len(xs) >= 4:
        A, C = np.polyfit(xs, ys, 1)
        if abs(A) < 0.15:
            return float(A), float(C), strength
    return 0.0, float(y0), strength


def load_clip(queue, stem):
    q = queue[stem]
    cap = cv2.VideoCapture(f"rawData/{q['video']}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start = max(0, q["local_idx"] + T_OFFSETS[0])
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames = {}
    for idx in range(start, min(n, q["local_idx"] + T_OFFSETS[-1] + 1)):
        ok, f = cap.read()
        if not ok:
            break
        off = idx - q["local_idx"]
        if off in T_OFFSETS and off != 0:
            frames[off] = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    cap.release()
    return frames


# ------------------------------------------------------------ per candidate

def geo_feats(b, W, H):
    x1, y1, x2, y2 = b
    w, h = x2 - x1, y2 - y1
    return {"geo_w": w, "geo_h": h, "geo_log_area": float(np.log(w * h)), "geo_aspect": w / h,
            "geo_cx": (x1 + x2) / 2 / W, "geo_cy": (y1 + y2) / 2 / H,
            "geo_border_dist": min(x1, W - x2, y1, H - y2), "geo_border_cut": int(min(x1, W - x2, y1, H - y2) <= 1)}


def shape_thermal_feats(gray, b):
    x1, y1, x2, y2 = b
    (X1, Y1, X2, Y2), m = ring_mask(gray, b)
    win = gray[Y1:Y2, X1:X2].astype(np.float32)
    ring = win[m]
    mu, sd = float(ring.mean()), float(ring.std()) + 1e-3
    inner = gray[y1:y2, x1:x2].astype(np.float32)
    c = float(inner.mean() - mu)
    f = {"thm_cri": c, "thm_scr": c / sd, "thm_peak_scr": float(inner.max() - mu) / sd,
         "thm_p90_scr": float(np.percentile(inner, 90) - mu) / sd, "thm_inner_std": float(inner.std()),
         "thm_inner_cv": float(inner.std() / (abs(c) + 1)), "thm_ring_mean": mu, "thm_ring_std": sd,
         "thm_ring_p95_scr": float(np.percentile(ring, 95) - mu) / sd}
    # multi-scale local contrast measure at the hottest pixel of the box
    py, px = np.unravel_index(inner.argmax(), inner.shape)
    py, px = py + y1, px + x1
    g = gray.astype(np.float32)
    H, W = gray.shape
    for s in (3, 5, 7):
        cells = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                cy0, cx0 = py + dy * s - s // 2, px + dx * s - s // 2
                if cy0 < 0 or cx0 < 0 or cy0 + s > H or cx0 + s > W:
                    continue
                cells.append(((dy, dx), g[cy0:cy0 + s, cx0:cx0 + s]))
        center = [v for k, v in cells if k == (0, 0)]
        sur = [v.mean() for k, v in cells if k != (0, 0)]
        f[f"thm_lcm{s}"] = float(center[0].max() ** 2 / (max(sur) + 1) - center[0].max()) if center and sur else NAN
    # hot-pixel segmentation
    hot = (inner > mu + 2 * sd).astype(np.uint8)
    f["shp_fill"] = float(hot.mean())
    n, lab, st, _ = cv2.connectedComponentsWithStats(hot, connectivity=8)
    f["shp_n_blobs"] = n - 1
    if n > 1:
        k = 1 + int(st[1:, cv2.CC_STAT_AREA].argmax())
        blob = (lab == k).astype(np.uint8)
        area = float(blob.sum())
        f["shp_main_frac"] = area / hot.sum()
        bw, bh = st[k, cv2.CC_STAT_WIDTH], st[k, cv2.CC_STAT_HEIGHT]
        f["shp_main_aspect"] = bw / bh
        mo = cv2.moments(blob, binaryImage=True)
        cov = np.array([[mo["mu20"], mo["mu11"]], [mo["mu11"], mo["mu02"]]]) / max(mo["m00"], 1)
        ev = np.sort(np.linalg.eigvalsh(cov))
        f["shp_eccentricity"] = float(np.sqrt(1 - ev[0] / ev[1])) if ev[1] > 1e-6 else 0.0
        f["shp_orient_horiz"] = float(abs(np.cos(0.5 * np.arctan2(2 * mo["mu11"], mo["mu20"] - mo["mu02"] + 1e-9))))
        cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        hull = cv2.contourArea(cv2.convexHull(max(cnts, key=cv2.contourArea)))
        f["shp_solidity"] = area / hull if hull > 0 else 1.0
    else:
        for k in ["shp_main_frac", "shp_main_aspect", "shp_eccentricity", "shp_orient_horiz", "shp_solidity"]:
            f[k] = NAN
    # column profile (superstructure peaks) and symmetry
    colp = cv2.GaussianBlur((inner.max(0) - mu).reshape(1, -1), (0, 0), 1).ravel() if inner.shape[1] > 2 else inner.max(0) - mu
    thr = 0.5 * colp.max()
    f["shp_col_peaks"] = int(sum(1 for i in range(1, len(colp) - 1) if colp[i] > thr and colp[i] >= colp[i - 1] and colp[i] > colp[i + 1]))
    f["shp_lr_symmetry"] = float(np.corrcoef(colp, colp[::-1])[0, 1]) if len(colp) > 2 and colp.std() > 1e-6 else NAN
    rowp = inner.mean(1) - mu
    f["shp_row_centroid"] = float((np.arange(len(rowp)) * np.clip(rowp, 0, None)).sum() / (np.clip(rowp, 0, None).sum() + 1e-6) / max(len(rowp) - 1, 1))
    # edge sharpness: gradient on the box border vs ring
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    gm = np.sqrt(gx ** 2 + gy ** 2)
    border = np.concatenate([gm[y1, x1:x2], gm[y2 - 1, x1:x2], gm[y1:y2, x1], gm[y1:y2, x2 - 1]])
    f["shp_edge_ratio"] = float(border.mean() / (gm[Y1:Y2, X1:X2][m].mean() + 1e-3))
    f["frq_box_lap_energy"] = float(np.abs(cv2.Laplacian(g, cv2.CV_32F)[y1:y2, x1:x2]).mean() / sd)
    return f


def spectrum_feats(patch, prefix):
    p = cv2.resize(patch.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA)
    p = (p - p.mean()) * cv2.createHanningWindow((64, 64), cv2.CV_32F)
    P = np.abs(np.fft.fftshift(np.fft.fft2(p))) ** 2
    yy, xx = np.mgrid[-32:32, -32:32]
    r = np.hypot(yy, xx)
    tot = P[(r > 0) & (r <= 32)].sum() + 1e-9
    f = {f"{prefix}_low": float(P[(r > 0) & (r < 4)].sum() / tot), f"{prefix}_mid": float(P[(r >= 4) & (r < 12)].sum() / tot),
         f"{prefix}_high": float(P[(r >= 12) & (r <= 32)].sum() / tot)}
    # energy along the vertical-frequency axis = horizontal stripes (waves, horizon)
    vert, horiz = P[(np.abs(xx) <= 2) & (r > 2)].sum(), P[(np.abs(yy) <= 2) & (r > 2)].sum()
    f[f"{prefix}_hstripe_ratio"] = float(np.log((vert + 1e-6) / (horiz + 1e-6)))
    rb = np.arange(2, 30)
    radial = np.array([P[(r >= k) & (r < k + 1)].mean() for k in rb])
    f[f"{prefix}_slope"] = float(np.polyfit(np.log(rb), np.log(radial + 1e-9), 1)[0])
    return f


def context_feats(gray, b, hz, edges):
    H, W = gray.shape
    x1, y1, x2, y2 = b
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    a, c, strength = hz
    hy = a * cx + c
    f = {"ctx_hz_dist": (cy - hy) / H, "ctx_hz_dist_bottom_px": y2 - hy, "ctx_hz_dist_rel": (y2 - hy) / (y2 - y1),
         "ctx_above_hz": int(y2 < hy - 2), "ctx_hz_strength": strength}
    s = max(x2 - x1, y2 - y1)
    for k in (2, 6):
        X1, Y1, X2, Y2 = int(max(0, cx - k * s)), int(max(0, cy - k * s)), int(min(W, cx + k * s)), int(min(H, cy + k * s))
        e = edges[Y1:Y2, X1:X2].astype(bool).copy()
        e[max(0, y1 - Y1):y2 - Y1, max(0, x1 - X1):x2 - X1] = False
        f[f"ctx_edge_density{k}"] = float(e.mean())
        f[f"ctx_clutter_std{k}"] = float(gray[Y1:Y2, X1:X2].std())
    # coastal-structure proxy: horizon band around the candidate column vs the whole horizon band
    hb0, hb1 = int(np.clip(hy - 25, 0, H - 1)), int(np.clip(hy + 5, 1, H))
    band = gray[hb0:hb1].astype(np.float32)
    cX1, cX2 = int(max(0, cx - 64)), int(min(W, cx + 64))
    f["ctx_hzband_edge_local"] = float(edges[hb0:hb1, cX1:cX2].astype(bool).mean())
    f["ctx_hzband_edge_global"] = float(edges[hb0:hb1].astype(bool).mean())
    f["ctx_hzband_int_anom"] = float((band[:, cX1:cX2].mean() - band.mean()) / (band.std() + 1e-3))
    f["ctx_img_mean"], f["ctx_img_std"] = float(gray.mean()), float(gray.std())
    return f


def coastal_feats(gray, b):
    """Directional background contrast for vessels against a shoreline: the ring
    CRI mixes land above with sea below, which cancels for a coastal vessel
    whose radiance matches the land. Contrast is taken separately against the
    same rows to the left/right (the shoreline strip continues sideways),
    the land/sky above and the sea below; plus how much the candidate sticks
    out of the strip's column profile and of the local sea/land boundary."""
    H, W = gray.shape
    g = gray.astype(np.float32)
    x1, y1, x2, y2 = b
    w, h = x2 - x1, y2 - y1
    inner = g[y1:y2, x1:x2]
    mu = float(inner.mean())
    f = {}

    def region(rx1, ry1, rx2, ry2):
        rx1, ry1, rx2, ry2 = max(0, rx1), max(0, ry1), min(W, rx2), min(H, ry2)
        return g[ry1:ry2, rx1:rx2] if rx2 > rx1 and ry2 > ry1 else None

    left, right = region(x1 - 2 * w, y1, x1, y2), region(x2, y1, x2 + 2 * w, y2)
    side = np.concatenate([r.ravel() for r in (left, right) if r is not None]) if (left is not None or right is not None) else None
    up, down = region(x1, y1 - 2 * h, x2, y1), region(x1, y2, x2, y2 + 2 * h)
    for name, r in [("side", side), ("up", up), ("down", down)]:
        f[f"cst_cri_{name}"] = mu - float(r.mean()) if r is not None and r.size else NAN
        f[f"cst_scr_{name}"] = (mu - float(r.mean())) / (float(r.std()) + 1) if r is not None and r.size else NAN
    f["cst_up_minus_down"] = float(up.mean() - down.mean()) if up is not None and down is not None else NAN
    f["cst_up_std"] = float(up.std()) if up is not None else NAN
    f["cst_down_std"] = float(down.std()) if down is not None else NAN
    f["cst_min_abs_cri"] = float(np.nanmin(np.abs([f["cst_cri_side"], f["cst_cri_up"], f["cst_cri_down"]])))
    # column profile of the same-row strip: does the candidate stick out sideways?
    sx1, sx2 = max(0, x1 - 4 * w), min(W, x2 + 4 * w)
    prof = g[y1:y2, sx1:sx2].mean(0)
    inside = np.zeros(len(prof), bool)
    inside[x1 - sx1:x2 - sx1] = True
    out = prof[~inside]
    if out.size >= 4:
        med, mad = float(np.median(out)), float(np.median(np.abs(out - np.median(out))))
        f["cst_strip_z"] = (float(prof[inside].mean()) - med) / (1.4826 * mad + 1)
        f["cst_strip_peak_z"] = (float(prof[inside].max()) - med) / (1.4826 * mad + 1)
    else:
        f["cst_strip_z"] = f["cst_strip_peak_z"] = NAN
    # local sea/land boundary: row of the strongest vertical gradient per column around the box
    by1, by2 = max(0, y1 - h), min(H, y2 + h)
    gy = np.abs(cv2.Sobel(cv2.GaussianBlur(g, (0, 0), 1), cv2.CV_32F, 0, 1))[by1:by2, sx1:sx2]
    if gy.shape[0] >= 3:
        yb = gy.argmax(0).astype(np.float32)
        yo = yb[~inside]
        f["cst_shore_bump"] = float(np.median(yo) - np.median(yb[inside])) / h if yo.size else NAN
        f["cst_shore_std_out"] = float(yo.std()) / h if yo.size else NAN
    else:
        f["cst_shore_bump"] = f["cst_shore_std_out"] = NAN
    # edge orientation: vessels add vertical edges (hull ends, superstructure) to a horizontal shoreline
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0))
    gyy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1))
    vin = float(gx[y1:y2, x1:x2].mean() / (gyy[y1:y2, x1:x2].mean() + 1))
    so = [(gx[y1:y2, a:c].mean(), gyy[y1:y2, a:c].mean()) for a, c in [(max(0, x1 - 2 * w), x1), (x2, min(W, x2 + 2 * w))] if c > a]
    f["cst_vedge_in"] = vin
    f["cst_vedge_rel"] = vin / (np.mean([a / (c + 1) for a, c in so]) + 1e-3) if so else NAN
    return f


def temporal_feats(gray, frames, b):
    H, W = gray.shape
    x1, y1, x2, y2 = b
    w, h = x2 - x1, y2 - y1
    side = int(max(64, 4 * max(w, h)))
    sx, sy = int((x1 + x2) / 2 - side / 2), int((y1 + y2) / 2 - side / 2)
    shifts = {0: (0, 0)}
    for sign in (-1, 1):
        prev, prev2 = (0.0, 0.0), (0.0, 0.0)
        for i, off in enumerate([o for o in T_OFFSETS if o * sign > 0][::sign]):
            if off not in frames:
                break
            center = (2 * prev[0] - prev2[0], 2 * prev[1] - prev2[1])
            radius = (40, 16) if i == 0 else (16, 8)
            dx, dy, ncc = local_shift(gray, frames[off], sx, sy, side, center, radius)
            if ncc < 0.85:
                break
            shifts[off] = (dx, dy)
            prev2, prev = prev, (dx, dy)
    f = {"tmp_coverage": (len(shifts) - 1) / (len(T_OFFSETS) - 1)}
    # target patch (box + margin) refined within +-3 px in every aligned frame
    mg = max(2, int(0.5 * max(w, h)))
    px1, py1, px2, py2 = max(0, x1 - mg), max(0, y1 - mg), min(W, x2 + mg), min(H, y2 + mg)
    tmpl = gray[py1:py2, px1:px2]
    offs = sorted(shifts)
    series, nccs, disp, stack = [], [], [], []
    for off in offs:
        fr = gray if off == 0 else frames[off]
        dx, dy = shifts[off]
        bx1, by1 = int(round(px1 + dx)) - 3, int(round(py1 + dy)) - 3
        bx2, by2 = bx1 + (px2 - px1) + 6, by1 + (py2 - py1) + 6
        if bx1 < 0 or by1 < 0 or bx2 > W or by2 > H:
            series.append(NAN)
            continue
        res = cv2.matchTemplate(fr[by1:by2, bx1:bx2], tmpl, cv2.TM_CCOEFF_NORMED)
        _, ncc, _, (mx, my) = cv2.minMaxLoc(res)
        rdx, rdy = mx - 3, my - 3
        nccs.append(ncc if np.isfinite(ncc) else 0.0)
        disp.append((off, dx + rdx, dy + rdy))
        bb = (int(round(x1 + dx + rdx)), int(round(y1 + dy + rdy)), int(round(x2 + dx + rdx)), int(round(y2 + dy + rdy)))
        bb = (max(0, bb[0]), max(0, bb[1]), min(W, max(bb[2], bb[0] + 1)), min(H, max(bb[3], bb[1] + 1)))
        series.append(cri(fr, bb))
        # aligned crop for per-pixel temporal std (integer camera shift only)
        ax, ay = int(round(dx)), int(round(dy))
        if x1 + ax - mg >= 0 and y1 + ay - mg >= 0 and x2 + ax + mg <= W and y2 + ay + mg <= H:
            stack.append(fr[y1 + ay - mg:y2 + ay + mg, x1 + ax - mg:x2 + ax + mg].astype(np.float32))
    key_c = cri(gray, b)
    s = np.array([v for v in series if np.isfinite(v)])
    if len(shifts) < 4 or len(s) < 4:
        for k in ["tmp_ncc_mean", "tmp_ncc_min", "tmp_jitter", "tmp_drift", "tmp_motion_lin", "tmp_cri_mean", "tmp_cri_cv",
                  "tmp_cri_min_ratio", "tmp_cri_kept", "tmp_hf_frac", "tmp_dom_freq", "tmp_flatness", "tmp_pix_std_ratio",
                  "tmp_pix_std_inner"]:
            f[k] = NAN
        return f
    ncc_nb = [n for (o, _, _), n in zip(disp, nccs) if o != 0]
    f["tmp_ncc_mean"] = float(np.mean(ncc_nb)) if ncc_nb else NAN
    f["tmp_ncc_min"] = float(np.min(ncc_nb)) if ncc_nb else NAN
    # residual motion: target displacement minus camera (camera ~ background shift)
    o = np.array([d[0] for d in disp], np.float32) / 30.0
    rx = np.array([d[1] - shifts[d[0]][0] for d in disp], np.float32)
    ry = np.array([d[2] - shifts[d[0]][1] for d in disp], np.float32)
    f["tmp_jitter"] = float(np.hypot(rx - np.polyval(np.polyfit(o, rx, 1), o), ry - np.polyval(np.polyfit(o, ry, 1), o)).mean())
    f["tmp_drift"] = float(np.hypot(np.polyfit(o, rx, 1)[0], np.polyfit(o, ry, 1)[0]))
    tx, ty = np.array([d[1] for d in disp]), np.array([d[2] for d in disp])
    lin = np.polyfit(o, tx, 1)
    f["tmp_motion_lin"] = float(1 - np.var(tx - np.polyval(lin, o)) / (np.var(tx) + 1e-6))
    f["tmp_cri_mean"] = float(s.mean())
    f["tmp_cri_cv"] = float(s.std() / (abs(s.mean()) + 1))
    f["tmp_cri_min_ratio"] = float(s.min() / (abs(key_c) + 1))
    f["tmp_cri_kept"] = float(np.mean(s > 0.5 * key_c)) if key_c > 0 else float(np.mean(s > 0))
    # temporal spectrum of the CRI series over the longest contiguous aligned run
    runs, cur = [], []
    for off, v in zip(offs, series):
        if np.isfinite(v) and (not cur or off - cur[-1][0] == 2):
            cur.append((off, v))
        else:
            runs.append(cur)
            cur = [(off, v)] if np.isfinite(v) else []
    runs.append(cur)
    run = max(runs, key=len)
    if len(run) >= 8:
        x = np.array([v for _, v in run])
        x = x - np.polyval(np.polyfit(np.arange(len(x)), x, 1), np.arange(len(x)))
        P = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
        fr = np.fft.rfftfreq(len(x), 1 / FPS)
        P, fr = P[1:], fr[1:]
        f["tmp_hf_frac"] = float(P[fr > 2].sum() / (P.sum() + 1e-9))
        f["tmp_dom_freq"] = float(fr[P.argmax()])
        f["tmp_flatness"] = float(np.exp(np.mean(np.log(P + 1e-9))) / (P.mean() + 1e-9))
    else:
        f["tmp_hf_frac"] = f["tmp_dom_freq"] = f["tmp_flatness"] = NAN
    if len(stack) >= 4 and all(st.shape == stack[0].shape for st in stack):
        tsd = np.stack(stack).std(0)
        inner = tsd[mg:mg + h, mg:mg + w]
        rm = np.ones(tsd.shape, bool)
        rm[mg:mg + h, mg:mg + w] = False
        f["tmp_pix_std_inner"] = float(inner.mean())
        f["tmp_pix_std_ratio"] = float(inner.mean() / (tsd[rm].mean() + 1e-3))
    else:
        f["tmp_pix_std_inner"] = f["tmp_pix_std_ratio"] = NAN
    return f


def process_image(args):
    fname, rows, queue_row = args
    stem = fname.rsplit(".", 1)[0]
    gray = cv2.imread(f"{IMG_DIR}/{fname}", cv2.IMREAD_GRAYSCALE)
    H, W = gray.shape
    frames = load_clip({stem: queue_row}, stem)
    hz = horizon(gray)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 40, 100)
    out = []
    for r in rows:
        b = clip_box(r["box"], W, H)
        x1, y1, x2, y2 = b
        s = int(max(32, 4 * max(x2 - x1, y2 - y1)))
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        crop = gray[max(0, cy - s // 2):cy + s // 2, max(0, cx - s // 2):cx + s // 2]
        (X1, Y1, X2, Y2), m = ring_mask(gray, b)
        ringonly = gray[Y1:Y2, X1:X2].astype(np.float32).copy()
        ringonly[~m] = ringonly[m].mean()
        f = {**geo_feats(b, W, H), **shape_thermal_feats(gray, b), **spectrum_feats(crop, "frq_crop"),
             **spectrum_feats(ringonly, "frq_ring"), **context_feats(gray, b, hz, edges),
             **coastal_feats(gray, b), **temporal_feats(gray, frames, b)}
        out.append({k: r[k] for k in ["id", "file", "box", "label", "split", "det_scores"]} |
                   {"feat": {k: (float(v) if np.isfinite(v) else None) for k, v in f.items()}})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, choices=["oof", "val", "test"])
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()
    rows = [json.loads(l) for l in open(f"{CTX_DIR}/{args.pool}_manifest.jsonl")]
    queue = {json.loads(l)["file"].rsplit(".", 1)[0]: json.loads(l) for l in open("gt/ir1000_queue.jsonl")}
    by_img = {}
    for r in rows:
        by_img.setdefault(r["file"], []).append(r)
    jobs = [(f, rs, queue[f.rsplit(".", 1)[0]]) for f, rs in sorted(by_img.items())]
    os.makedirs(OUT, exist_ok=True)
    n = 0
    with Pool(args.workers) as pool, open(f"{OUT}/{args.pool}.jsonl", "w") as fout:
        for i, res in enumerate(pool.imap(process_image, jobs), 1):
            for r in res:
                fout.write(json.dumps(r) + "\n")
                n += 1
            if i % 100 == 0 or i == len(jobs):
                print(f"[{i}/{len(jobs)}] images, {n} candidates", flush=True)
    print(f"-> {OUT}/{args.pool}.jsonl")


if __name__ == "__main__":
    main()
