"""Sensitivity of the information gate to the signal-pixel constants (2026-11-26).

n_sig (Eq. npix) has four constants: signal threshold k*sigma (3), detrend window W = max(W0, m*w) (41, 4),
and the noise window for sigma_hat (box widened by 12 rows and 4w+20 columns).  Each is varied one at a time.
For every setting n_sig is recomputed for all candidates, tau_n is re-selected on YU-IR1K out-of-fold AUC
(same grid and rule as tau_select.py), and the YU-IRX AUC of the gate is reported (external and cross-fitted).
The cached verifier predictions (with / without evidence text) are reused, so only the gate's branch changes;
the n_sig value printed inside the evidence text stays at the default definition.
  conda activate vlm_gpu; cd IRfoundation; python paper2/figures/nsig_sensitivity.py
  -> results/paper2/nsig_sensitivity.txt, results/paper2/nsig_sensitivity_cache.json
"""
import glob
import json
import os
import sys

import cv2
import numpy as np
from scipy.ndimage import median_filter
from sklearn.metrics import roc_auc_score

sys.path.insert(0, ".")
from render_context_inputs import IMG_DIR  # noqa: E402
from video_far_recall import clipped_std  # noqa: E402

OUT = "results/paper2/nsig_sensitivity.txt"
CACHE = "results/paper2/nsig_sensitivity_cache.json"
DEF = dict(k=3.0, w0=41, wm=4, yp=12, xm=4, xa=20)
SETTINGS = [("default", {})] + \
    [(f"k={v}", {"k": v}) for v in (2.5, 3.5, 4.0)] + \
    [(f"W0={v}", {"w0": v}) for v in (21, 81)] + \
    [(f"W mult={v}", {"wm": v}) for v in (2, 8)] + \
    [("noise window x0.5", {"yp": 6, "xm": 2, "xa": 10}), ("noise window x2", {"yp": 24, "xm": 8, "xa": 40})]


def npix(g, b, k, w0, wm, yp, xm, xa):
    H, W = g.shape
    x1, y1, x2, y2 = [int(round(v)) for v in b]
    x1, y1 = min(max(0, x1), W - 1), min(max(0, y1), H - 1)
    x2, y2 = min(max(x2, x1 + 1), W), min(max(y2, y1 + 1), H)
    w = x2 - x1
    Y1, Y2 = max(0, y1 - yp), min(H, y2 + yp)
    X1, X2 = max(0, x1 - xm * w - xa), min(W, x2 + xm * w + xa)
    sub = g[Y1:Y2, X1:X2]
    res = sub - median_filter(sub, size=(1, max(w0, wm * w) | 1), mode="reflect")
    s = clipped_std(res)
    inner = res[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1]
    pol = 1.0 if inner.max() >= -inner.min() else -1.0
    return int((pol * inner > k * s).sum())


R = [json.loads(l) for l in open("results/far_inputs/cv_manifest.jsonl")]
ids = [r["id"] for r in R]
y = np.array([r["label"] for r in R], bool)
data = np.array([r["data"] for r in R]); fold = np.array([r["fold"] for r in R])
md, ir = data == "moredb", data == "ir1000"
n_man = np.array([r["npix"] for r in R])


def compute_all():
    C = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    todo = [(name, p) for name, p in SETTINGS if name not in C]
    if todo:
        by = {}
        for i, r in enumerate(R):
            by.setdefault(r["file"], []).append(i)
        out = {name: [0] * len(R) for name, _ in todo}
        for f, ii in by.items():
            g = cv2.imread(f if "/" in f else f"{IMG_DIR}/{f}", cv2.IMREAD_GRAYSCALE).astype(np.float32)
            for i in ii:
                for name, p in todo:
                    out[name][i] = npix(g, R[i]["box"], **(DEF | p))
        C.update(out)
        json.dump(C, open(CACHE, "w"))
    return {name: np.array(C[name]) for name, _ in SETTINGS}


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
T = list(range(0, 201, 5)) + [10 ** 9]
auc = lambda m, s: roc_auc_score(y[m], s[m])

N = compute_all()
L = ["Sensitivity of the information gate to the signal-pixel constants",
     f"default reproduces manifest npix: {np.array_equal(N['default'], n_man)} "
     f"(mismatches {(N['default'] != n_man).sum()} of {len(R)})", "",
     f"{'setting':<20}{'tau_n':>6}{'IR1K oof':>10}{'IRX ext':>9}{'IRX cv':>8}{'ext@65':>8}{'cv@65':>7}"
     f"{'med n vessel IRX':>18}{'IRX <=tau':>10}"]
for name, _ in SETTINGS:
    n = N[name]
    gate = lambda F, I, t: np.where(n <= t, F, I)
    sel = [auc(ir, gate(cvF, cvI, t)) for t in T]
    tau = T[int(np.argmax(sel))]
    L.append(f"{name:<20}{tau if tau < 10**9 else 'inf':>6}{max(sel):>10.3f}{auc(md, gate(exF, exI, tau)):>9.3f}"
             f"{auc(md, gate(cvF, cvI, tau)):>8.3f}{auc(md, gate(exF, exI, 65)):>8.3f}{auc(md, gate(cvF, cvI, 65)):>7.3f}"
             f"{np.median(n[md & y]):>18.0f}{(n[md] <= tau).mean():>10.2f}")
L += ["", "reference: images only ext %.3f cv %.3f; text for every candidate ext %.3f cv %.3f"
      % (auc(md, exI), auc(md, cvI), auc(md, exF), auc(md, cvF))]
open(OUT, "w").write("\n".join(L) + "\n")
print("\n".join(L))
