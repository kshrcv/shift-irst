"""Selection of the information-gate threshold tau_n from YU-IR1K only (2026-11-13).

Rule: tau_n = argmax over a grid (0..200 px, step 5, plus inf) of the out-of-fold AUC on YU-IR1K candidates of
  p_tau = p(full) if n_sig <= tau else p(images only).
Nested variant: for each held-out fold k, select on the YU-IR1K candidates of the other folds.
Stability: video-cluster bootstrap of the YU-IR1K selection (200 resamples).
YU-IRX curves are shown for evaluation only; they do not enter the selection.
  conda activate vlm_gpu; cd IRfoundation; python paper2/figures/tau_select.py
  -> results/paper2/tau_select.txt, paper2/figures/fig_tau.pdf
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
INK, GREY = S.INK, S.MUTED

R = [json.loads(l) for l in open("results/far_inputs/cv_manifest.jsonl")]
ids = [r["id"] for r in R]
y = np.array([r["label"] for r in R], bool); n = np.array([r["npix"] for r in R])
data = np.array([r["data"] for r in R]); fold = np.array([r["fold"] for r in R])
md, ir = data == "moredb", data == "ir1000"
cl = np.array([r["group"] if r["data"] == "ir1000" else f"{r['group']}_{int(r['t'] // 60)}" for r in R])
D = "results/far_vlm_cv"


def load(pats):
    P = {}
    for p in pats:
        for f in glob.glob(p):
            for l in open(f):
                o = json.loads(l); P[o["id"]] = o["p_vessel"]
    return np.array([P.get(i, np.nan) for i in ids])


cvF = load([f"{D}/fold[0-4]_full.jsonl"]); cvI = load([f"{D}/fold[0-4]_notext.jsonl", f"{D}/fold[0-4]_notext_rest.jsonl"])
exF = load([f"{D}/fold-1_full.jsonl"]); exI = load([f"{D}/fold-1_notext.jsonl"])
INF = 10 ** 9
T = list(range(0, 201, 5)) + [INF]


def g(F, I, t):
    return np.where(n <= t, F, I)


def auc(m, s):
    return roc_auc_score(y[m], s[m])


L = ["tau_n selection on YU-IR1K out-of-fold predictions (grid 0..200 step 5, inf)", ""]
sel_ir = [auc(ir, g(cvF, cvI, t)) for t in T]
tau = T[int(np.argmax(sel_ir))]
L.append(f"selected tau_n (all YU-IR1K OOF) = {tau}   AUC {max(sel_ir):.4f}   (tau=0: {sel_ir[0]:.4f}, inf: {sel_ir[-1]:.4f})")
nested = []
for k in range(5):
    tr = ir & (fold != k)
    nested.append(T[int(np.argmax([auc(tr, g(cvF, cvI, t)) for t in T]))])
L.append(f"nested (other folds' YU-IR1K): {nested}")
rng = np.random.default_rng(0)
U = np.unique(cl[ir]); idx = {u: np.where(ir & (cl == u))[0] for u in U}; bs = []
for _ in range(200):
    ii = np.concatenate([idx[u] for u in rng.choice(U, len(U))])
    m = np.zeros(len(R), bool); m[ii] = True
    sc = [roc_auc_score(y[ii], g(cvF, cvI, t)[ii]) for t in T]
    bs.append(T[int(np.argmax(sc))])
bs = np.array(bs)
L.append(f"bootstrap (200, video clusters): median {np.median(bs):.0f}, 5-95% {np.percentile(bs, 5):.0f}-{np.percentile(bs, 95):.0f}, "
         f"share selecting 65: {(bs == 65).mean():.2f}")
L += ["", "tau   YU-IR1K(sel)  YU-IRX ext  YU-IRX cv"]
ev_ext = [auc(md, g(exF, exI, t)) for t in T]; ev_cv = [auc(md, g(cvF, cvI, t)) for t in T]
for t, a, b, c in zip(T, sel_ir, ev_ext, ev_cv):
    L.append(f"{t if t < INF else 'inf':>4}  {a:.4f}  {b:.4f}  {c:.4f}")
open("results/paper2/tau_select.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L[:6]))

# ---- figure
P = S.Fig(7.0, 2.7)
cw = 0.493
P.card(0.004, 0.01, cw, 0.98, "a", "Selection: YU-IR1K only", "out-of-fold AUC of the gated verifier", kind=3)
P.card(0.503, 0.01, cw, 0.98, "b", "Evaluation on unseen YU-IRX", "not used to select τ$_n$", kind="n")
axs = [P.ax_in(0.004, 0.01, cw, 0.98, ml=0.55, mb=0.36, mr=0.10, mt=0.50),
       P.ax_in(0.503, 0.01, cw, 0.98, ml=0.55, mb=0.36, mr=0.10, mt=0.50)]
xs = np.array(T[:-1])
ax = axs[0]
ax.plot(xs, sel_ir[:-1], color=S.OURS_CV, lw=1.7)
ax.axhline(sel_ir[-1], color=GREY, lw=0.8, ls="--"); ax.text(200, sel_ir[-1] - 0.0012, "relations always (τ = ∞)", ha="right", va="top", fontsize=6.0, color=GREY)
ax.axvline(tau, color=INK, lw=0.9, ls=":"); ax.text(tau + 3, min(sel_ir) + 0.002, f"selected τ$_n$ = {tau}", color=S.OURS_CV, fontsize=6.6, weight="bold")
ax.set_xlabel("gate threshold τ (signal pixels)"); ax.set_ylabel("out-of-fold AUC"); ax.yaxis.set_major_locator(S.plt.MaxNLocator(5))
ax = axs[1]
ax.plot(xs, ev_ext[:-1], color=S.OURS_EX, lw=1.7, label="external")
ax.plot(xs, ev_cv[:-1], color=S.OURS_CV, lw=1.7, label="cross-fitted")
ax.axhline(ev_ext[-1], color=S.OURS_EX, lw=0.8, ls="--"); ax.axhline(ev_cv[-1], color=S.OURS_CV, lw=0.8, ls="--")
ax.axvline(tau, color=INK, lw=0.9, ls=":")
ax.text(200, ev_ext[-1] + 0.003, "relations always (dashed)", ha="right", va="bottom", fontsize=6.0, color=S.ST[4][2])
ax.set_xlabel("gate threshold τ (signal pixels)"); ax.set_ylabel("AUC on YU-IRX")
ax.legend(fontsize=6.4, loc="lower right", bbox_to_anchor=(1.0, 0.12))
for ax in axs:
    S.style_ax(ax)
P.save("paper2/figures/fig_tau")
print("ok")
