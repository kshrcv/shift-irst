"""Vessel recall by estimated length on YU-IRX (2026-11-19, reviewer item: small-vessel recall).

No length ground truth exists, so the length is the measured one, L = w * delta * R (Eq. size), from the box width
and the range of Eq. (range); vessels whose base lies on the horizon have only a lower bound and are listed apart.
Operating points: (i) threshold giving 90% recall over all YU-IRX vessels, set per scorer as in Table fa;
(ii) p >= 0.5 for the verifier. Wilson 95% intervals (small bins).
  conda activate vlm_gpu; cd IRfoundation; python paper2/figures/recall_by_length.py
  -> results/paper2/recall_by_length.txt
"""
import glob
import json

import numpy as np

TAU = 65
DELTA = 25.0 / 640 * np.pi / 180
BINS = [(0, 6), (6, 10), (10, 20), (20, 50), (50, np.inf)]

R = [json.loads(l) for l in open("results/far_inputs/cv_manifest.jsonl")]
ids = [r["id"] for r in R]
y = np.array([r["label"] for r in R], bool); n = np.array([r["npix"] for r in R])
md = np.array([r["data"] == "moredb" for r in R]); ir = ~md
L = np.array([r["meas"]["w"] * DELTA * r["meas"]["range_m"] if r["meas"].get("range_m") else np.nan for r in R])


def load(pats):
    P = {}
    for p in pats:
        for f in glob.glob(p):
            for l in open(f):
                o = json.loads(l); P[o["id"]] = o["p_vessel"]
    return np.array([P.get(i, np.nan) for i in ids])


D = "results/far_vlm_cv"
cvF = load([f"{D}/fold[0-4]_full.jsonl"]); cvI = load([f"{D}/fold[0-4]_notext.jsonl", f"{D}/fold[0-4]_notext_rest.jsonl"])
exF = load([f"{D}/fold-1_full.jsonl"]); exI = load([f"{D}/fold-1_notext.jsonl"])
S = {"detector": np.array([r["score"] for r in R]),
     "ours ext": np.where(n <= TAU, exF, exI), "ours ext, images only": exI,
     "ours cv": np.where(n <= TAU, cvF, cvI), "ours cv, images only": cvI}


def wilson(k, m, z=1.96):
    if m == 0:
        return np.nan, np.nan
    p = k / m; d = 1 + z * z / m; c = (p + z * z / (2 * m)) / d
    h = z * np.sqrt(p * (1 - p) / m + z * z / (4 * m * m)) / d
    return c - h, c + h


v = md & y
out = [f"Vessel recall by measured length L on YU-IRX ({v.sum()} vessels; {np.isnan(L[v]).sum()} on-horizon, L unknown)",
       f"YU-IR1K vessel candidates with L<6 m: {(ir & y & (L < 6)).sum()} of {(ir & y).sum()};"
       f" YU-IRX non-vessels with L<6 m: {(md & ~y & (L < 6)).sum()} of {(md & ~y).sum()}", ""]
for name, s in S.items():
    t = np.sort(s[v])[int(np.floor(0.1 * v.sum()))]
    out.append(f"{name:24s} threshold(90% recall)={t:.3f}")
    for lo, hi in BINS:
        m = v & (L >= lo) & (L < hi); k = int((s[m] >= t).sum()); a, b = wilson(k, m.sum())
        k5 = int((s[m] >= 0.5).sum())
        out.append(f"   L {lo:>3}-{hi:<4} m n={m.sum():3d}  @90%: {k:3d} ({k / max(m.sum(), 1):.3f}) [{a:.3f},{b:.3f}]"
                   + (f"  @p>=0.5: {k5:3d} ({k5 / max(m.sum(), 1):.3f})" if name != "detector" else ""))
m = v & (L < 6)
out += ["", "vessels with L<6 m: text lowers p(vessel) vs images only (external) in "
        f"{int((S['ours ext'][m] < S['ours ext, images only'][m]).sum())} of {m.sum()}"]
open("results/paper2/recall_by_length.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out))
