"""
Thermal signature of small IR candidates from AGC 8-bit frames (2026-11-06).

AGC rescales every frame, so absolute gray levels mean nothing across scenes:
every contrast is normalised by the local noise (robust sigma of the
background) or expressed relative to the confident vessels of the SAME frame.
Radiometric 16-bit data is reserved for the next paper.

Feature groups (prefix):
  lc_   local contrast, multi-scale: MPCM-style minimum directional contrast
        and LCM at cell sizes 3/5/7/9 (best value, best scale), white / black
        top-hat peak, scale-normalised LoG (best response, best sigma),
        polarity (hot / cold)
  psf_  point-spread / shape: background-subtracted second moments (sigma_x,
        sigma_y, ellipticity, orientation), Gaussian-fit residual,
        concentration (peak / sum), Hessian eigenvalues at the peak (blob vs
        ridge), fill ratio, aspect ratio
  vp_   vertical structure: row profile peaks, hot-spot height (relative row
        of the maximum), top-vs-bottom energy, waterline straightness and
        bottom-edge gradient
  fq_   frequency / texture of a 32x32 patch: high / low spectral energy,
        horizontal vs vertical energy, structure-tensor coherence, entropy,
        skewness, kurtosis
  ph_   physical consistency: range (horizon geometry), metric height /
        length / aspect, contrast relative to the confident vessels of the
        frame (AGC-invariant) and the same ratio corrected for range, mirror
        reflection below the target
  cx_   context: sea-clutter level below the horizon, peak over sea clutter,
        number of similar peaks in the same rows (wave rows), sea vs sky
        level, horizon band step (v2), containment, confident neighbours

  python thermal_signature.py --pool oof|test [--workers 24]
      -> results/thermal_signature/<pool>.jsonl  {id, file, label, score, split, f: {name: value}}
"""
import argparse
import json
import math
import os
from multiprocessing import Pool

import cv2
import numpy as np

from render_context_inputs import IMG_DIR
from render_tierb_inputs import IFOV, range_m

IN = "results/tierb_inputs_v2"
OUT = "results/thermal_signature"
ACCEPT = 0.42


def robust_sigma(v):
    v = np.asarray(v, np.float32).ravel()
    if v.size < 5:
        return 1.0
    return float(1.4826 * np.median(np.abs(v - np.median(v)))) + 0.5


def patch(g, cx, cy, half):
    H, W = g.shape
    x0, y0 = int(round(cx)) - half, int(round(cy)) - half
    out = np.zeros((2 * half + 1, 2 * half + 1), np.float32)
    xs0, ys0 = max(0, x0), max(0, y0)
    xs1, ys1 = min(W, x0 + 2 * half + 1), min(H, y0 + 2 * half + 1)
    out[:] = np.median(g[ys0:ys1, xs0:xs1]) if xs1 > xs0 and ys1 > ys0 else 0
    out[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0] = g[ys0:ys1, xs0:xs1]
    return out


def background(g, b, pad):
    """pixels of the annulus around box b (pad px wide), and the box mask in that window."""
    H, W = g.shape
    x1, y1, x2, y2 = [int(round(v)) for v in b]
    X1, Y1, X2, Y2 = max(0, x1 - pad), max(0, y1 - pad), min(W, x2 + pad), min(H, y2 + pad)
    win = g[Y1:Y2, X1:X2]
    m = np.ones(win.shape, bool)
    m[max(0, y1 - Y1):max(0, y2 - Y1), max(0, x1 - X1):max(0, x2 - X1)] = False
    return win[m]


def local_contrast(g, cx, cy, sig):
    f = {}
    best_mpcm, best_lcm, s_best = -1e9, -1e9, 0
    for s in (3, 5, 7, 9):
        p = patch(g, cx, cy, s + s // 2)
        c = p[s:2 * s, s:2 * s]
        cells = [p[i * s:(i + 1) * s, j * s:(j + 1) * s].mean() for i in range(3) for j in range(3) if (i, j) != (1, 1)]
        d = c.mean() - np.array(cells)
        mpcm = float(d.min()) / sig
        lcm = float(c.max() ** 2 / max(np.max(cells), 1.0))
        if mpcm > best_mpcm:
            best_mpcm, s_best = mpcm, s
        best_lcm = max(best_lcm, lcm)
    f["lc_mpcm_z"], f["lc_mpcm_scale"], f["lc_lcm"] = best_mpcm, s_best, best_lcm
    p = patch(g, cx, cy, 20)
    for name, op in (("tophat", cv2.MORPH_TOPHAT), ("blackhat", cv2.MORPH_BLACKHAT)):
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        r = cv2.morphologyEx(p, op, k)
        f[f"lc_{name}_z"] = float(r[14:27, 14:27].max()) / sig
    best, bs = -1e9, 0
    for s in (1.0, 1.5, 2.0, 3.0, 4.0):
        lg = -s * s * cv2.Laplacian(cv2.GaussianBlur(p, (0, 0), s), cv2.CV_32F)
        v = float(lg[17:24, 17:24].max()) / sig
        if v > best:
            best, bs = v, s
    f["lc_log_z"], f["lc_log_sigma"] = best, bs
    return f


def psf_shape(g, b, bg_med, sig):
    x1, y1, x2, y2 = [int(round(v)) for v in b]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = max(x2, x1 + 2), max(y2, y1 + 2)
    p = g[y1:y2, x1:x2] - bg_med
    f = {}
    w = np.clip(p, 0, None)
    tot = w.sum() + 1e-6
    yy, xx = np.mgrid[0:p.shape[0], 0:p.shape[1]]
    mx, my = (w * xx).sum() / tot, (w * yy).sum() / tot
    sxx, syy = (w * (xx - mx) ** 2).sum() / tot, (w * (yy - my) ** 2).sum() / tot
    sxy = (w * (xx - mx) * (yy - my)).sum() / tot
    ev = np.linalg.eigvalsh(np.array([[sxx, sxy], [sxy, syy]]))
    f["psf_sigma_x"], f["psf_sigma_y"] = math.sqrt(max(sxx, 0)), math.sqrt(max(syy, 0))
    f["psf_ellipticity"] = float(1 - math.sqrt(max(ev[0], 1e-6) / max(ev[1], 1e-6)))
    f["psf_orient"] = float(abs(0.5 * math.degrees(math.atan2(2 * sxy, sxx - syy))))
    amp = float(p.max())
    model = amp * np.exp(-((xx - mx) ** 2 / (2 * max(sxx, 0.25)) + (yy - my) ** 2 / (2 * max(syy, 0.25))))
    f["psf_fit_resid"] = float(np.sqrt(np.mean((p - model) ** 2))) / sig
    f["psf_concentration"] = float(amp / tot) if amp > 0 else 0.0
    f["psf_fill"] = float((p > 0.5 * amp).mean()) if amp > 0 else 0.0
    f["psf_aspect"] = float((x2 - x1) / (y2 - y1))
    # Hessian at the peak, scale ~ box size
    s = max(1.0, min(x2 - x1, y2 - y1) / 4)
    q = cv2.GaussianBlur(patch(g, (x1 + x2) / 2, (y1 + y2) / 2, 24), (0, 0), s)
    pk = np.unravel_index(np.argmax(q[18:31, 18:31]), (13, 13))
    yc, xc = pk[0] + 18, pk[1] + 18
    dxx = q[yc, xc + 1] - 2 * q[yc, xc] + q[yc, xc - 1]
    dyy = q[yc + 1, xc] - 2 * q[yc, xc] + q[yc - 1, xc]
    dxy = (q[yc + 1, xc + 1] - q[yc + 1, xc - 1] - q[yc - 1, xc + 1] + q[yc - 1, xc - 1]) / 4
    l = np.linalg.eigvalsh(np.array([[dxx, dxy], [dxy, dyy]])) * s * s / sig
    f["psf_hess_l1"], f["psf_hess_l2"] = float(l[0]), float(l[1])          # l1 <= l2; a bright blob: both < 0
    f["psf_blobness"] = float(abs(l[1]) / (abs(l[0]) + 1e-6)) if l[0] < 0 else 0.0
    return f


def vertical(g, b, bg_med, sig):
    x1, y1, x2, y2 = [int(round(v)) for v in b]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = max(x2, x1 + 2), min(g.shape[0] - 1, max(y2, y1 + 3))
    p = g[y1:y2, x1:x2] - bg_med
    rows = p.mean(1)
    f = {}
    pk = [i for i in range(1, len(rows) - 1) if rows[i] > rows[i - 1] and rows[i] >= rows[i + 1] and rows[i] > 0.3 * rows.max()]
    f["vp_n_row_peaks"] = len(pk)
    f["vp_hot_row_rel"] = float(np.argmax(p.max(1)) / max(len(rows) - 1, 1))      # 0 = top, 1 = bottom
    h = len(rows)
    f["vp_top_minus_bottom_z"] = float(rows[:max(1, h // 3)].mean() - rows[-max(1, h // 3):].mean()) / sig
    amp = p.max()
    bot = []
    for j in range(p.shape[1]):
        idx = np.flatnonzero(p[:, j] > 0.5 * amp)
        if idx.size:
            bot.append(idx[-1])
    f["vp_waterline_std"] = float(np.std(bot)) if len(bot) >= 3 else -1.0
    gy = g[y2 + 1, x1:x2].astype(np.float32) - g[y2 - 2, x1:x2].astype(np.float32)
    f["vp_bottom_edge_z"] = float(np.median(gy)) / sig if gy.size else 0.0
    return f


def frequency(g, cx, cy, sig):
    p = patch(g, cx, cy, 16)[:32, :32]
    p = p - p.mean()
    F = np.abs(np.fft.fftshift(np.fft.fft2(p * np.outer(np.hanning(32), np.hanning(32))))) ** 2
    yy, xx = np.mgrid[-16:16, -16:16]
    r = np.hypot(xx, yy)
    lo, hi = F[(r > 0) & (r <= 4)].sum(), F[r > 8].sum()
    f = {"fq_high_low": float(np.log((hi + 1) / (lo + 1))),
         "fq_horiz_vert": float(np.log((F[(np.abs(yy) <= 1) & (r > 2)].sum() + 1) /
                                        (F[(np.abs(xx) <= 1) & (r > 2)].sum() + 1)))}
    gx, gy = cv2.Sobel(p, cv2.CV_32F, 1, 0), cv2.Sobel(p, cv2.CV_32F, 0, 1)
    jxx, jyy, jxy = (gx * gx).sum(), (gy * gy).sum(), (gx * gy).sum()
    f["fq_coherence"] = float(math.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6))
    q = np.clip((p / (4 * sig) + 0.5) * 16, 0, 15).astype(int)
    hist = np.bincount(q.ravel(), minlength=16) / q.size
    f["fq_entropy"] = float(-(hist[hist > 0] * np.log2(hist[hist > 0])).sum())
    v = p.ravel() / (p.std() + 1e-6)
    f["fq_skew"], f["fq_kurt"] = float((v ** 3).mean()), float((v ** 4).mean() - 3)
    return f


def peak_z(g, b):
    bgv = background(g, b, max(4, int(max(b[2] - b[0], b[3] - b[1]))))
    med, sig = float(np.median(bgv)), robust_sigma(bgv)
    x1, y1, x2, y2 = [int(round(v)) for v in b]
    inner = g[max(0, y1):max(y2, y1 + 1), max(0, x1):max(x2, x1 + 1)]
    return (float(inner.max()) - med) / sig, med, sig


def physics(g, b, hz, meas, refs, z):
    f = {}
    dy = meas["dy"]
    rng = range_m(dy) if dy > 1.5 else (range_m(1.5) if dy >= -1.5 else float("nan"))
    f["ph_log_range"] = math.log(rng) if rng == rng else -1.0
    hpx, wpx = b[3] - b[1], b[2] - b[0]
    f["ph_height_m"] = hpx * IFOV * rng if rng == rng else -1.0
    f["ph_length_m"] = wpx * IFOV * rng if rng == rng else -1.0
    # contrast relative to the confident vessels of the same frame (AGC-invariant), raw and range-corrected
    if refs:
        rz = np.array([r[0] for r in refs])
        rr = np.array([r[1] for r in refs])
        f["ph_rel_contrast"] = float(z / (np.median(rz) + 1e-6))
        ok = (rr == rr) & (rng == rng)
        # attenuation check: log contrast ratio vs log range ratio to the frame's confident vessels (the
        # classifier sees both; a far target should be fainter than near references, not brighter)
        f["ph_log_rel_contrast"] = float(math.log(max(z, 0.1)) - np.median(np.log(np.maximum(rz, 0.1))))
        f["ph_log_range_vs_refs"] = float(math.log(rng) - np.median(np.log(rr[ok]))) if ok.any() else 0.0
        f["ph_n_refs"] = len(refs)
    else:
        f["ph_rel_contrast"], f["ph_log_rel_contrast"], f["ph_log_range_vs_refs"], f["ph_n_refs"] = -1.0, 0.0, 0.0, 0
    # mirror reflection: correlation of the flipped target with the patch just below its waterline
    x1, y1, x2, y2 = [int(round(v)) for v in b]
    h = max(2, y2 - y1)
    H = g.shape[0]
    if y2 + h < H and x2 - x1 >= 2:
        t = g[y1:y2, max(0, x1):x2][::-1]
        below = g[y2:y2 + h, max(0, x1):x2]
        a, c = t - t.mean(), below - below.mean()
        f["ph_mirror_corr"] = float((a * c).sum() / (np.sqrt((a * a).sum() * (c * c).sum()) + 1e-6))
    else:
        f["ph_mirror_corr"] = 0.0
    return f


def context(g, b, hz, meas, z):
    H, W = g.shape
    a, c = hz
    cx = (b[0] + b[2]) / 2
    f = {}
    y_h = a * cx + c
    X1, X2 = int(max(0, cx - 60)), int(min(W, cx + 60))
    Y1, Y2 = int(np.clip(y_h + 6, 0, H - 1)), int(np.clip(y_h + 40, 1, H))
    sea = g[Y1:Y2, X1:X2]
    if sea.size > 20:
        hp = sea - cv2.GaussianBlur(sea, (0, 0), 3)
        f["cx_sea_clutter"] = robust_sigma(hp)
        f["cx_sea_aniso"] = float(np.log((np.abs(np.diff(sea, axis=0)).mean() + 1) / (np.abs(np.diff(sea, axis=1)).mean() + 1)))
    else:
        f["cx_sea_clutter"], f["cx_sea_aniso"] = -1.0, 0.0
    x1, y1, x2, y2 = [int(round(v)) for v in b]
    band = g[max(0, y1):max(y2, y1 + 1), max(0, int(cx) - 120):min(W, int(cx) + 120)]
    th = cv2.morphologyEx(band, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1)))
    prof = th.max(0)
    me = float(th[:, max(0, x1 - (int(cx) - 120)):max(0, x2 - (int(cx) - 120))].max()) if band.size else 0.0
    peaks = [i for i in range(1, len(prof) - 1) if prof[i] >= prof[i - 1] and prof[i] > prof[i + 1] and prof[i] > 0.5 * me]
    f["cx_row_similar_peaks"] = len(peaks)
    sky = g[int(np.clip(y_h - 40, 0, H - 1)):int(np.clip(y_h - 25, 1, H)), X1:X2]
    f["cx_sea_minus_sky_z"] = float((np.median(sea) - np.median(sky)) / (robust_sigma(sea) + 1)) if sea.size and sky.size else 0.0
    f["cx_hz_band_step"] = meas["hz_band_step"] if meas["hz_band_step"] is not None else -999.0
    f["cx_dy"] = meas["dy"]
    f["cx_containment"] = meas["containment"]
    f["cx_n_near"] = meas["n_detections_near"]
    return f


def process(job):
    stem, rows, confident = job
    g = cv2.imread(f"{IMG_DIR}/{stem}.png", cv2.IMREAD_GRAYSCALE).astype(np.float32)
    hz = rows[0]["hz"]
    refs = []
    for o in confident:
        zo, _, _ = peak_z(g, o)
        dyo = o[3] - (hz[0] * (o[0] + o[2]) / 2 + hz[1])
        refs.append((zo, range_m(dyo) if dyo > 1.5 else float("nan")))
    out = []
    for r in rows:
        b = r["box"]
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        z, med, sig = peak_z(g, b)
        f = {"lc_peak_z": z, "lc_polarity": float(np.sign(g[int(b[1]):int(b[3]) + 1, int(b[0]):int(b[2]) + 1].mean() - med))}
        f |= local_contrast(g, cx, cy, sig)
        f |= psf_shape(g, b, med, sig)
        f |= vertical(g, b, med, sig)
        f |= frequency(g, cx, cy, sig)
        f |= physics(g, b, hz, r["meas"], [x for x, o in zip(refs, confident) if o != b], z)
        f |= context(g, b, hz, r["meas"], z)
        out.append({"id": r["id"], "file": r["file"], "split": r["split"], "label": r["label"], "score": r["score"],
                    "f": {k: (round(float(v), 4) if v == v else -999.0) for k, v in f.items()}})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, choices=["oof", "test"])
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()
    from analyze_1248_pipeline_all import load_candidates
    cand = load_candidates("results/trainval_candidates_rtdetrx_oof.jsonl" if args.pool == "oof"
                           else "ir_detector/results/test_candidates_rtdetrx_raw.jsonl")
    rows = [json.loads(l) for l in open(f"{IN}/{args.pool}_manifest.jsonl")]
    by = {}
    for r in rows:
        by.setdefault(r["file"][:-4], []).append(r)
    jobs = [(s, rs, [b for b, sc in cand.get(s, []) if sc >= ACCEPT]) for s, rs in sorted(by.items())]
    os.makedirs(OUT, exist_ok=True)
    with Pool(args.workers) as p:
        res = [x for xs in p.imap_unordered(process, jobs) for x in xs]
    res.sort(key=lambda r: r["id"])
    with open(f"{OUT}/{args.pool}.jsonl", "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    print(f"{args.pool}: {len(res)} candidates, {len(res[0]['f'])} features -> {OUT}/{args.pool}.jsonl")


if __name__ == "__main__":
    main()
