"""Range analysis (2026-11-13): target information and the verifier's contribution against range.

Range of a candidate = Eq. (range) from its waterline depression (cv_manifest meas.range_m); candidates whose base lies
on the horizon have only a lower bound (>= 2.4 km) and go to the last bin.
 (a) n_sig of every labelled vessel candidate (YU-IR1K + YU-IRX) vs range, bin medians, Eq. (npx) footprints.
 (b) YU-IRX AUC per range bin: detector, SCTransNet, verifier with visual tokens only, gated verifier (cv, ext).
 (c) YU-IRX reliance per range bin (cross-fitted, physical branch): Delta_G, Delta_T (Eq. delta), and the
     contribution of the physical-relation tokens AUC(gated) - AUC(visual only).
  conda activate vlm_gpu; cd IRfoundation; python paper2/figures/fig_range.py
  -> paper2/figures/fig_range.pdf, results/paper2/range_analysis.txt
"""
import glob
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

import sys
sys.path.insert(0, "paper2/figures")
import pstyle as S  # noqa: E402

S.setup(7.2)
INK, MUTED, RED = S.INK, S.MUTED, S.RED
TAU = 65
DELTA = 25.0 / 640 * np.pi / 180

R = [json.loads(l) for l in open("results/far_inputs/cv_manifest.jsonl")]
ids = [r["id"] for r in R]
y = np.array([r["label"] for r in R], bool); n = np.array([r["npix"] for r in R])
md = np.array([r["data"] == "moredb" for r in R])
cl = np.array([r["group"] if r["data"] == "ir1000" else f"{r['group']}_{int(r['t'] // 60)}" for r in R])


def rng(r):
    m = r["meas"]
    if m.get("range_m") is not None:
        return m["range_m"] / 1000, False
    if m.get("range_min_m") is not None:
        return m["range_min_m"] / 1000, True
    return np.nan, False


rk = np.array([rng(r)[0] for r in R]); lb = np.array([rng(r)[1] for r in R])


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
gcv = np.where(n <= TAU, cvF, cvI); gex = np.where(n <= TAU, exF, exI)
evA, evG, evT = (load([f"{D}/fold[0-4]_ev_{c}.jsonl"]) for c in ("all", "noG", "noT"))
SCT = {json.loads(l)["id"]: json.loads(l)["score_max"] for l in open("/hdd10TB/irstd_sota/out/SCTransNet/cand_scores.jsonl")}
sct = np.array([SCT.get(i, np.nan) for i in ids])
det = np.array([r["score"] for r in R])

EDGES = [(0, 0.5, "<0.5"), (0.5, 1.0, "0.5–1"), (1.0, 1.5, "1–1.5"), (1.5, 99, "≥1.5")]
XC = [0.35, 0.75, 1.25, 1.9]
rng_ = np.random.default_rng(0)


def binmask(lo, hi):
    return md & ~np.isnan(rk) & (rk >= lo) & (rk < hi)


def boot(m, f, nb=1000):
    ii = np.nonzero(m)[0]; u = np.unique(cl[ii]); idx = {c: ii[cl[ii] == c] for c in u}; out = []
    for _ in range(nb):
        jj = np.concatenate([idx[c] for c in rng_.choice(u, len(u))])
        if 0 < y[jj].sum() < len(jj):
            out.append(f(jj))
    return np.percentile(out, [2.5, 97.5])


def auc(s):
    return lambda jj: roc_auc_score(y[jj], s[jj])


L = ["Range analysis, YU-IRX by range bin (km); range from waterline depression (on-horizon bases -> last bin, lower bound)", ""]
res = {k: [] for k in ("det", "sct", "img", "gcv", "gex", "dG", "dT", "phy", "gdet")}
ci = {k: [] for k in res}
for lo, hi, lab in EDGES:
    m = binmask(lo, hi)
    if hi == 99:
        m = m | (md & lb)
    jj = np.nonzero(m)[0]
    vals = {"det": auc(det)(jj), "sct": auc(sct)(jj), "img": auc(cvI)(jj), "gcv": auc(gcv)(jj), "gex": auc(gex)(jj),
            "dG": auc(evA)(jj) - auc(evG)(jj), "dT": auc(evA)(jj) - auc(evT)(jj), "phy": auc(gcv)(jj) - auc(cvI)(jj), "gdet": auc(gcv)(jj) - auc(det)(jj)}
    fns = {"gcv": auc(gcv), "gex": auc(gex), "dG": lambda k: auc(evA)(k) - auc(evG)(k),
           "dT": lambda k: auc(evA)(k) - auc(evT)(k), "phy": lambda k: auc(gcv)(k) - auc(cvI)(k),
           "gdet": lambda k: auc(gcv)(k) - auc(det)(k)}
    for k, v in vals.items():
        res[k].append(v)
        ci[k].append(boot(m, fns[k]) if k in fns else (np.nan, np.nan))
    L.append(f"{lab:6s} km n={len(jj):4d} vessels={y[jj].sum():4d} median n_sig(vessels)={np.median(n[jj][y[jj]]):6.1f} | "
             + " ".join(f"{k} {v:+.3f}" if k in ("dG", "dT", "phy", "gdet") else f"{k} {v:.3f}" for k, v in vals.items())
             + " | CI " + " ".join(f"{k}[{ci[k][-1][0]:+.3f},{ci[k][-1][1]:+.3f}]" for k in fns))
open("results/paper2/range_analysis.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))

P = S.Fig(7.2, 2.85)
X = [0.004, 0.37, 0.688]; WC = [0.36, 0.312, 0.308]
P.card(X[0], 0.01, WC[0], 0.98, "a", "Target pixels fall with range", "vessel candidates, YU-IR1K and YU-IRX", kind=1)
P.card(X[1], 0.01, WC[1], 0.98, "b", "Ranking vs range", "AUC on YU-IRX per range bin")
P.card(X[2], 0.01, WC[2], 0.98, "c", "Contribution of SHIFT", "AUC gain, cross-fitted, 95% CI", kind=3)
axs = [P.ax_in(X[i], 0.01, WC[i], 0.98, ml=0.50, mb=0.36, mr=0.08, mt=0.50) for i in range(3)]
# (a)
ax = axs[0]
v = y & ~np.isnan(rk) & ~lb & (n > 0)
ax.scatter(rk[v & ~md], n[v & ~md], s=3, color=S.VIS, alpha=0.40, lw=0)
ax.scatter([], [], s=12, color=S.VIS, label="YU-IR1K vessels")
ax.scatter(rk[v & md], n[v & md], s=3, color=S.DET, alpha=0.45, lw=0)
ax.scatter([], [], s=12, color=S.DET, label="YU-IRX vessels")
be = np.array([0.2, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 1.8, 2.4])
med = [np.median(n[v & (rk >= a) & (rk < b)]) if (v & (rk >= a) & (rk < b)).sum() >= 5 else np.nan for a, b in zip(be[:-1], be[1:])]
ax.plot(np.sqrt(be[:-1] * be[1:]), med, "o-", color=INK, ms=3.5, lw=1.4, markeredgecolor="white", markeredgewidth=0.5,
        label="median (measured)")
Rr = np.linspace(0.2, 3.0, 200)
for (Lm, Hm), ls in zip(((10, 4), (20, 8), (50, 15)), (":", "--", "-.")):
    ax.plot(Rr, (Lm / (DELTA * Rr * 1000)) * (Hm / (DELTA * Rr * 1000)), ls, color=S.MEAS, lw=1.0)
ax.text(2.9, 260, "footprint, Eq. (1):\n50×15, 20×8, 10×4 m", color=S.ST[2][2], fontsize=5.6, ha="right", bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.6))
ax.axhline(TAU, color=S.OURS_CV, lw=1.0); ax.text(2.9, TAU * 1.12, f"gate τ$_n$ = {TAU}", color=S.OURS_CV, fontsize=6.0, ha="right", weight="bold", bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.6))
ax.axhline(12, color=RED, lw=0.7, ls="--"); ax.text(2.9, 12 * 1.12, "12 px", color=RED, fontsize=5.8, ha="right", bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.6))
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xticks([0.2, 0.5, 1, 2, 3]); ax.set_xticklabels(["0.2", "0.5", "1", "2", "3"]); ax.minorticks_off()
ax.set_xlim(0.2, 3.0); ax.set_ylim(1, 5000)
ax.set_xlabel("range (km)"); ax.set_ylabel("target information $n_\\mathrm{sig}$ (px)")
ax.legend(fontsize=5.5, loc="lower left", markerscale=1.0, frameon=True, facecolor="white", edgecolor="none", framealpha=0.85, bbox_to_anchor=(0.0, 0.0), handletextpad=0.2, borderaxespad=0.2)
# (b)
ax = axs[1]
for k, c, lab, mk in (("det", S.DET, "detector score", "s"), ("sct", S.IRSTD, "SCTransNet", "^"),
                      ("img", S.VIS, "images only", "v"), ("gex", S.OURS_EX, "SHIFT (ours), external", "D"),
                      ("gcv", S.OURS_CV, "SHIFT (ours), cross-fitted", "o")):
    ax.plot(XC, res[k], marker=mk, color=c, lw=1.4 if k.startswith("g") else 1.1, ms=4, label=lab,
            markeredgecolor="white", markeredgewidth=0.5)
e = np.array(ci["gcv"]).T
ax.fill_between(XC, e[0], e[1], color=S.OURS_CV, alpha=0.13, lw=0)
ax.axhline(0.5, color=MUTED, lw=0.6, ls=":")
ax.set_xticks(XC); ax.set_xticklabels([e_[2] for e_ in EDGES]); ax.set_xlabel("range (km)")
ax.set_ylim(-0.12, 1.02); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); ax.set_ylabel("AUC")
ax.legend(fontsize=5.2, loc="lower left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.85, handlelength=1.6, labelspacing=0.25, handletextpad=0.3, borderaxespad=0.2)
# (c)
ax = axs[2]
w = 0.16
for off, k, c, lab in ((-w / 2, "gdet", S.OURS_CV, "SHIFT − detector score"),
                       (w / 2, "phy", S.MEAS, "from physical relations\n(SHIFT − images only)")):
    e = np.array(ci[k]).T
    ax.bar(np.array(XC) + off, res[k], w * 0.95, color=c, label=lab)
    ax.errorbar(np.array(XC) + off, res[k], yerr=[np.array(res[k]) - e[0], e[1] - np.array(res[k])], fmt="none",
                ecolor=INK, lw=0.6, capsize=1.5)
ax.axhline(0, color=MUTED, lw=0.6)
ax.set_xticks(XC); ax.set_xticklabels([e_[2] for e_ in EDGES]); ax.set_xlabel("range (km)")
ax.set_ylabel("AUC gain"); ax.set_ylim(-0.25, 0.85)
ax.legend(fontsize=5.4, loc="upper left", handletextpad=0.3, borderaxespad=0.2)
for ax in axs:
    S.style_ax(ax)
P.save("paper2/figures/fig_range")
print("ok")
