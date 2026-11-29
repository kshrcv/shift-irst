"""Calibration robustness evaluation (2026-11-14), from calib_robust.py outputs.
Gated verifier on all 912 YU-IRX candidates: physical branch (n_sig <= 65) from the mis-calibrated evidence text,
visual branch unchanged. Also the GBM on the same measurements, trained with the nominal calibration and tested with
the mis-calibrated geometry (same perturbation of dy / range / height). Intervals: video-segment cluster bootstrap
(1000) of the difference to the nominal condition.
  conda activate vlm_gpu; cd IRfoundation; python paper2/figures/calib_eval.py
  -> results/paper2/calib_robust.txt, paper2/figures/fig_calib.pdf
"""
import copy
import glob
import json
import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, ".")
from calib_robust import COND, ON, rng_m  # noqa: E402
from eval_far import feats  # noqa: E402

sys.path.insert(0, "paper2/figures")
import pstyle as S  # noqa: E402

S.setup(7.2)
TAU = 65
R = [json.loads(l) for l in open("results/far_inputs/cv_manifest.jsonl")]
ids = [r["id"] for r in R]
y = np.array([r["label"] for r in R], bool); n = np.array([r["npix"] for r in R])
md = np.array([r["data"] == "moredb" for r in R]); ir = ~md
fold = np.array([r["fold"] for r in R])
cl = np.array([r["group"] if r["data"] == "ir1000" else f"{r['group']}_{int(r['t'] // 60)}" for r in R])
D = "results/far_vlm_cv"


def load(pats):
    P = {}
    for p in pats:
        for f in glob.glob(p):
            for l in open(f):
                o = json.loads(l); P[o["id"]] = o["p_vessel"]
    return np.array([P.get(i, np.nan) for i in ids])


img = {"cv": load([f"{D}/fold[0-4]_notext.jsonl", f"{D}/fold[0-4]_notext_rest.jsonl"]), "ext": load([f"{D}/fold-1_notext.jsonl"])}
full = {"cv": load([f"{D}/fold[0-4]_full.jsonl"]), "ext": load([f"{D}/fold-1_full.jsonl"])}
phys = {c: {"cv": load([f"results/calib_robust/fold[0-4]_{c}.jsonl"]), "ext": load([f"results/calib_robust/fold-1_{c}.jsonl"])}
        for c in COND}
gate_m = md & (n <= TAU)


def gated(st, c):
    p = img[st].copy(); p[gate_m] = phys[c][st][gate_m]
    return p


# ---- GBM with perturbed geometry
def perturb(r, c):
    r = copy.deepcopy(r); m = r["meas"]
    for k in ("range_m", "height_m", "range_min_m", "height_min_m"):
        m.pop(k, None)
    hpx = r["box"][3] - r["box"][1]
    if COND[c] is None:  # no metric: range / height unknown
        m["position"] = "below" if m["dy"] > ON else "on" if m["dy"] >= -ON else "above"
        return r
    h, fov, s = COND[c]; ifov = math.radians(fov) / 640
    m["dy"] = m["dy"] + s
    if m["dy"] > ON:
        m["position"] = "below"; Rr = rng_m(m["dy"], h, ifov); m["range_m"], m["height_m"] = Rr, hpx * ifov * Rr
    elif m["dy"] >= -ON:
        m["position"] = "on"; Rr = rng_m(ON, h, ifov); m["range_min_m"], m["height_min_m"] = Rr, hpx * ifov * Rr
    else:
        m["position"] = "above"
    return r


X0 = np.array([feats(r) + [r["npix"]] for r in R], float)
mk = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20, random_state=0)
gb_ext = mk().fit(X0[ir], y[ir]); gb_cv = [mk().fit(X0[fold != k], y[fold != k]) for k in range(5)]


def gbm(st, c):
    X = np.array([feats(perturb(r, c)) + [r["npix"]] if m else feats(r) + [r["npix"]] for r, m in zip(R, md)], float)
    if st == "ext":
        return gb_ext.predict_proba(X)[:, 1]
    p = np.zeros(len(R))
    for k in range(5):
        p[fold == k] = gb_cv[k].predict_proba(X[fold == k])[:, 1]
    return p


rng = np.random.default_rng(0)
ii = np.nonzero(md)[0]; U = np.unique(cl[ii]); idx = {u: ii[cl[ii] == u] for u in U}
BS = [np.concatenate([idx[u] for u in rng.choice(U, len(U))]) for _ in range(1000)]
BS = [b for b in BS if 0 < y[b].sum() < len(b)]
sub = np.nonzero(gate_m)[0]


def auc(s, jj):
    return roc_auc_score(y[jj], s[jj])


def dci(a, b):
    d = [auc(a, jj) - auc(b, jj) for jj in BS]
    return np.percentile(d, [2.5, 97.5])


L = ["Calibration robustness on YU-IRX (912; physical branch n_sig<=65: 453). Verifier trained with h=5 m, 25 deg.",
     "AUC all | AUC n<=65 | diff to nominal [95% CI] ; GBM same perturbation", ""]
OUT = {}
chk = {st: auc(full[st], sub) for st in ("ext", "cv")}
L.append(f"sanity: original fold*_full on n<=65 rows: ext {chk['ext']:.3f} cv {chk['cv']:.3f}")
for st in ("ext", "cv"):
    L.append(f"== {st}   images-only reference (tau=0): all {auc(img[st], ii):.3f}  n<=65 {auc(img[st], sub):.3f}")
    g0 = gated(st, "nominal"); b0 = gbm(st, "nominal")
    for c in COND:
        if np.isnan(phys[c][st][gate_m]).any():
            L.append(f"  {c:9s} missing"); continue
        g = gated(st, c); b = gbm(st, c)
        ci = dci(g, g0) if c != "nominal" else (0, 0); cib = dci(b, b0) if c != "nominal" else (0, 0)
        OUT[(st, c)] = dict(all=auc(g, ii), sub=auc(g, sub), d=auc(g, ii) - auc(g0, ii), ci=ci,
                            gall=auc(b, ii), gd=auc(b, ii) - auc(b0, ii), gci=cib)
        o = OUT[(st, c)]
        L.append(f"  {c:9s} verifier all {o['all']:.3f} n<=65 {o['sub']:.3f} d {o['d']:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]"
                 f" | GBM all {o['gall']:.3f} d {o['gd']:+.3f} [{cib[0]:+.3f},{cib[1]:+.3f}]")
    L.append("")
open("results/paper2/calib_robust.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))

# ---- figure: three panels (height, field of view, horizon offset) + no-metric marker
if all((st, c) in OUT for st in ("ext", "cv") for c in COND):
    P = S.Fig(7.2, 2.75)
    groups = [("Camera height", "assumed h (m); true 5 m", [("h2.5", 2.5), ("h3.5", 3.5), ("nominal", 5), ("h7", 7), ("h10", 10)], 5),
              ("Field of view", "assumed FOV (°); true 25°", [("fov20", 20), ("fov22.5", 22.5), ("nominal", 25), ("fov27.5", 27.5), ("fov30", 30)], 25),
              ("Horizon offset", "fitted line shifted by (px)", [("hz-2", -2), ("hz-1", -1), ("nominal", 0), ("hz+1", 1), ("hz+2", 2)], 0)]
    cw = 0.326
    axs = []
    for i, (tt, xl, cs, x0) in enumerate(groups):
        xc = 0.004 + i * (cw + 0.006)
        P.card(xc, 0.09, cw, 0.90, "abc"[i], tt, "", kind=2)
        ax = P.ax_in(xc, 0.09, cw, 0.90, ml=0.48 if i == 0 else 0.22, mb=0.34, mr=0.10, mt=0.36)
        axs.append(ax)
        xs = [x for _, x in cs]
        ax.axvline(x0, color=S.MUTED, lw=0.6, ls=":")
        for st, col, lab in (("cv", S.OURS_CV, "cross-fitted"), ("ext", S.OURS_EX, "external")):
            ax.plot(xs, [OUT[(st, c)]["all"] for c, _ in cs], "o-", color=col, ms=3.8, lw=1.6, label=f"SHIFT (ours), {lab}",
                    markeredgecolor="white", markeredgewidth=0.5)
            ax.axhline(auc(img[st], ii), color=col, lw=0.8, ls=":", label=f"images only, {lab}")
            ax.plot(xs, [OUT[(st, c)]["gall"] for c, _ in cs], "s--", color=col, ms=2.6, lw=0.8, alpha=0.5,
                    label=f"GBM, {lab}")
        ax.set_xlabel(xl)
        if x0 == 5:
            ax.set_xscale("log"); ax.set_xticks([2.5, 3.5, 5, 7, 10]); ax.set_xticklabels(["2.5", "3.5", "5", "7", "10"])
            ax.minorticks_off()
        ax.set_ylim(0.58, 0.89)
        if i:
            ax.set_yticklabels([])
        S.style_ax(ax)
    axs[0].set_ylabel("AUC on YU-IRX (912)")
    h, l = axs[0].get_legend_handles_labels()
    P.fig.legend(h, l, ncol=6, fontsize=5.6, loc="lower center", bbox_to_anchor=(0.5, 0.0), handletextpad=0.3, columnspacing=1.0)
    P.save("paper2/figures/fig_calib")
    print("ok")
