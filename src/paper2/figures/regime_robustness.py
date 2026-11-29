"""Robustness of the reporting regimes (<=12, 13-30, >30 signal pixels) on YU-IRX (2026-11-26).

(1) Alternative cut points, including label-free tertiles of all YU-IRX candidates' n_sig.
(2) Bin-free curve: AUC in a sliding window over log10 n_sig (+-0.25 decade).
Scores: images only, evidence text for every candidate, information gate (tau_n = 65), external and cross-fitted.
  conda activate vlm_gpu; cd IRfoundation; python paper2/figures/regime_robustness.py
  -> results/paper2/regime_robustness.txt, paper2/figures/fig_nsig_curve.pdf
"""
import glob
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "paper2/figures")
import pstyle as S  # noqa: E402

R = [json.loads(l) for l in open("results/far_inputs/cv_manifest.jsonl")]
ids = [r["id"] for r in R]
y = np.array([r["label"] for r in R], bool)
md = np.array([r["data"] == "moredb" for r in R])
n = np.array([r["npix_eval"] for r in R]); ng = np.array([r["npix"] for r in R])


def load(pats):
    P = {}
    for p in pats:
        for f in glob.glob(p):
            for l in open(f):
                o = json.loads(l); P[o["id"]] = o["p_vessel"]
    return np.array([P.get(i, np.nan) for i in ids])


D = "results/far_vlm_cv"
SC = {}
for st, F, I in (("ext", [f"{D}/fold-1_full.jsonl"], [f"{D}/fold-1_notext.jsonl"]),
                 ("cv", [f"{D}/fold[0-4]_full.jsonl"], [f"{D}/fold[0-4]_notext.jsonl", f"{D}/fold[0-4]_notext_rest.jsonl"])):
    f, i = load(F), load(I)
    SC[st] = {"images only": i, "text always": f, "gate": np.where(ng <= 65, f, i)}


def auc(m, s):
    return roc_auc_score(y[m], s[m]) if 0 < y[m].sum() < m.sum() else np.nan


t1, t2 = np.percentile(n[md], [100 / 3, 200 / 3])
CUTS = [("8 / 20", 8, 20), ("10 / 25", 10, 25), ("12 / 30 (paper)", 12, 30), ("16 / 40", 16, 40),
        (f"tertiles {t1:.0f} / {t2:.0f}", int(t1), int(t2))]
L = ["Regime robustness on YU-IRX (AUC); bins: low <= a < mid <= b < high", ""]
for st in ("ext", "cv"):
    L.append(f"[{st}]  {'cuts':<20}{'bin':<6}{'n (ves)':>10}" + "".join(f"{k:>14}" for k in SC[st]))
    for name, a, b in CUTS:
        for bn, m in (("low", md & (n <= a)), ("mid", md & (n > a) & (n <= b)), ("high", md & (n > b))):
            L.append(f"      {name:<20}{bn:<6}{f'{m.sum()} ({y[m].sum()})':>10}" +
                     "".join(f"{auc(m, s):>14.3f}" for s in SC[st].values()))
    L.append("")

# sliding window curve
c = np.linspace(np.log10(3), np.log10(1000), 40); hw = 0.25
ln = np.log10(np.maximum(n, 1))
CUR = {}
for st in SC:
    for k, s in SC[st].items():
        v = []
        for x in c:
            m = md & (np.abs(ln - x) <= hw)
            v.append(auc(m, s) if y[m].sum() >= 10 and (~y[m]).sum() >= 10 else np.nan)
        CUR[(st, k)] = np.array(v)
L.append("sliding window (+-0.25 decade, >=10 per class): n_sig centre and AUC images only / text always / gate")
for st in SC:
    L.append(f"[{st}]")
    for j in range(0, len(c), 4):
        L.append(f"  n={10 ** c[j]:6.0f}  " + "  ".join(f"{CUR[(st, k)][j]:.3f}" for k in SC[st]))
open("results/paper2/regime_robustness.txt", "w").write("\n".join(L) + "\n")
print("\n".join(L))

S.setup(7)
P = S.Fig(7.2, 2.75)
cw = 0.492
LAB = {"images only": "images only", "text always": "evidence text always", "gate": "SHIFT (gate)"}
col = {"images only": S.VIS, "text always": S.OURS_L, "gate": S.OURS_CV}
axs = []
for k_, (x0, st, ttl, sub) in enumerate(((0.004, "cv", "cross-fitted", "out-of-video folds"),
                                         (0.504, "ext", "external", "trained on YU-IR1K only"))):
    P.card(x0, 0.01, cw, 0.98, "ab"[k_], ttl, sub)
    a = P.ax_in(x0, 0.01, cw, 0.98, ml=0.50 if k_ == 0 else 0.30, mb=0.40, mr=0.10, mt=0.46)
    for k in SC[st]:
        a.plot(10 ** c, CUR[(st, k)], color=col[k], lw=1.8 if k == "gate" else 1.3, label=LAB[k], zorder=3 if k == "gate" else 2)
    for v in (12, 30):
        a.axvline(v, color=S.MUTED, lw=0.6, ls=":")
    a.axvline(65, color=S.OURS_CV, lw=0.8, ls="--")
    a.set_xscale("log"); a.set_ylim(0.44, 1.01); a.set_xlabel("signal pixels $n_\\mathrm{sig}$ (window centre)", fontsize=6.6)
    S.style_ax(a)
    if k_:
        a.set_yticklabels([])
    axs.append(a)
axs[0].set_ylabel("AUC on YU-IRX", fontsize=6.6)
axs[0].legend(loc="lower left", fontsize=6.0, frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
axs[0].text(68, 0.985, "τ$_n$ = 65", color=S.OURS_CV, fontsize=6.0, weight="bold", va="top")
P.save("paper2/figures/fig_nsig_curve")
