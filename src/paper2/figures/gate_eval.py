"""Information gate (2026-11-11): p = verifier with physical-relation text if n_sig <= TAU, else the same model
without the evidence text (visual tokens only). TAU = 30 = upper bound of the predefined 13-30 px regime.
  conda activate vlm_gpu; cd IRfoundation; python paper2/figures/gate_eval.py -> results/paper2/gate_eval.txt
"""
import glob
import json
import os
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, ".")
from eval_far import feats  # noqa: E402

TAU = int(os.environ.get("TAU", 65))  # selected on YU-IR1K OOF AUC (tau_select.py); 30 = earlier fixed regime boundary
D = "results/far_vlm_cv"
rows = [json.loads(l) for l in open("results/far_inputs/cv_manifest.jsonl")]
ids = [r["id"] for r in rows]
y = np.array([r["label"] for r in rows], bool)
npx = np.array([r["npix"] for r in rows])          # candidate's own signal pixels (what the gate may use)
npe = np.array([r["npix_eval"] for r in rows])     # reporting bins (as in eval_far_cv.py)
data = np.array([r["data"] for r in rows]); pool = np.array([r["pool"] for r in rows])
md = data == "moredb"; ir = data == "ir1000"
cls = np.array([r.get("cls", "") for r in rows])
cl = np.array([r["group"] if r["data"] == "ir1000" else f"{r['group']}_{int(r['t'] // 60)}" for r in rows])
rng = np.random.default_rng(0)


def load(pattern_list):
    P = {}
    for pat in pattern_list:
        for f in glob.glob(pat):
            for l in open(f):
                o = json.loads(l)
                P[o["id"]] = o["p_vessel"]
    return np.array([P.get(i, np.nan) for i in ids])


V = {"cv": {"full": load([f"{D}/fold[0-4]_full.jsonl"]),
            "img": load([f"{D}/fold[0-4]_notext.jsonl", f"{D}/fold[0-4]_notext_rest.jsonl"])},
     "ext": {"full": load([f"{D}/fold-1_full.jsonl"]), "img": load([f"{D}/fold-1_notext.jsonl"])}}


def gate(st, tau=TAU):
    return np.where(npx <= tau, V[st]["full"], V[st]["img"])


for st in V:
    V[st]["gate"] = gate(st)

# GBM baselines (as eval_far_cv.py / fa_at_recall.py)
X = np.array([feats(r) + [r["npix"]] for r in rows], float)
fold = np.array([r["fold"] for r in rows])
hcv = np.zeros(len(rows))
for k in range(5):
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20, random_state=0)
    hcv[fold == k] = m.fit(X[fold != k], y[fold != k]).predict_proba(X[fold == k])[:, 1]
hext = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                      random_state=0).fit(X[ir], y[ir]).predict_proba(X)[:, 1]
GBM = {"cv": hcv, "ext": hext}
det = np.array([r["score"] for r in rows])


def boot(ii, a, b=None, n=1000):
    u = np.unique(cl[ii]); idx = {c: ii[cl[ii] == c] for c in u}; out = []
    for _ in range(n):
        jj = np.concatenate([idx[c] for c in rng.choice(u, len(u))])
        if 0 < y[jj].sum() < len(jj):
            v = roc_auc_score(y[jj], a[jj]) - (roc_auc_score(y[jj], b[jj]) if b is not None else 0)
            out.append(v)
    return np.percentile(out, [2.5, 97.5])


def fa(s, ii, rt=0.9):
    ss, yy = s[ii], y[ii]
    t = np.sort(ss[yy])[::-1][int(np.ceil(rt * yy.sum())) - 1]
    return int(((ss >= t) & ~yy).sum()), int((~yy).sum())


L = [f"Information gate TAU={TAU}: verifier with text if n_sig<=TAU else images only. YU-IRX 912.", ""]
BINS = [("<=4", 0, 4), ("5-12", 5, 12), ("<=12", 0, 12), ("13-30", 13, 30), (">30", 31, 10 ** 9), ("31-65", 31, 65), (">65", 66, 10 ** 9), ("all", 0, 10 ** 9)]
for st in ("ext", "cv"):
    L.append(f"== {st}: AUC (det, GBM, full, img-only, GATE) ; GATE-GBM [CI] ; GATE-full [CI] ; FA@R90 full/gate")
    for name, lo, hi in BINS:
        ii = np.nonzero(md & (npe >= lo) & (npe <= hi))[0]
        a = {k: roc_auc_score(y[ii], s[ii]) for k, s in
             (("det", det), ("GBM", GBM[st]), ("full", V[st]["full"]), ("img", V[st]["img"]), ("gate", V[st]["gate"]))}
        c1 = boot(ii, V[st]["gate"], GBM[st]); c2 = boot(ii, V[st]["gate"], V[st]["full"])
        f1 = fa(V[st]["full"], ii); f2 = fa(V[st]["gate"], ii)
        L.append(f"{name:6s} n={len(ii):4d} pos={y[ii].sum():4d}  " + " ".join(f"{k} {v:.3f}" for k, v in a.items())
                 + f"  | gate-GBM {a['gate'] - a['GBM']:+.3f} [{c1[0]:+.3f},{c1[1]:+.3f}]"
                 + f"  | gate-full {a['gate'] - a['full']:+.3f} [{c2[0]:+.3f},{c2[1]:+.3f}]"
                 + f"  | FA {f1[0]}/{f1[1]} -> {f2[0]}/{f2[1]}")
    L.append("  clutter types (gate vs GBM; full):")
    for c in ("land_clutter", "other_object", "sea_clutter", "sky_clutter"):
        ii = np.nonzero(md & (y | (cls == c)))[0]
        L.append(f"    {c:13s} gate {roc_auc_score(y[ii], V[st]['gate'][ii]):.3f}  GBM {roc_auc_score(y[ii], GBM[st][ii]):.3f}"
                 f"  full {roc_auc_score(y[ii], V[st]['full'][ii]):.3f}")
    L.append("")

L.append("== sensitivity: AUC over all YU-IRX candidates vs gate threshold (0 = images only, inf = text always)")
ii = np.nonzero(md)[0]
for tau in (0, 4, 8, 12, 16, 20, 25, 30, 40, 50, 75, 100, 10 ** 9):
    L.append(f"  tau={tau if tau < 10 ** 9 else 'inf':>4}  ext {roc_auc_score(y[ii], gate('ext', tau)[ii]):.3f}"
             f"  cv {roc_auc_score(y[ii], gate('cv', tau)[ii]):.3f}")
L.append("")

# fixed-object flag (islet_flag.py definition), on the gated cross-fitted / external probabilities
from islet_flag import flags  # noqa: E402
F = np.array([flags(r)["still"] for r in rows])
for st in ("cv", "ext"):
    s = V[st]["gate"]; call = s >= 0.5; ii = md
    fp = ii & call & ~y; tp = ii & call & y; u = ii & ~F
    L.append(f"== flag ({st}, gate): FP {fp.sum()} (land {(fp & (cls == 'land_clutter')).sum()}), flagged {(ii & F).sum()}"
             f" | FP caught {(fp & F).sum()}/{fp.sum()}, TP flagged {(tp & F).sum()}/{tp.sum()}"
             f" | AUC all {roc_auc_score(y[ii], s[ii]):.3f} unflagged {roc_auc_score(y[u], s[u]):.3f}"
             f" | precision@0.5 all {y[ii & call].mean():.3f} unflagged {y[u & call].mean():.3f}"
             f" | AUC inside flagged {roc_auc_score(y[ii & F], s[ii & F]):.3f}")
L.append("")

# in-domain (IR1000, cross-fitted), needs fold*_notext_rest.jsonl
g = V["cv"]["gate"]
if np.isnan(g[ir]).any():
    L.append(f"== IR1000 in-domain: {np.isnan(g[ir]).sum()} gated predictions missing (run predict_notext_rest)")
else:
    ii = np.nonzero(ir)[0]
    c = boot(ii, g, det)
    L.append(f"== IR1000 in-domain (cv): det {roc_auc_score(y[ii], det[ii]):.3f} full {roc_auc_score(y[ii], V['cv']['full'][ii]):.3f}"
             f" gate {roc_auc_score(y[ii], g[ii]):.3f}  gate-det {roc_auc_score(y[ii], g[ii]) - roc_auc_score(y[ii], det[ii]):+.3f} [{c[0]:+.3f},{c[1]:+.3f}]")
    for name, lo, hi in BINS[2:]:
        jj = np.nonzero(ir & (npe >= lo) & (npe <= hi))[0]
        L.append(f"   {name:6s} det {roc_auc_score(y[jj], det[jj]):.3f} full {roc_auc_score(y[jj], V['cv']['full'][jj]):.3f} gate {roc_auc_score(y[jj], g[jj]):.3f}")
    jj = np.nonzero(pool == "irtest")[0]
    L.append(f"   irtest pool n={len(jj)}: full {roc_auc_score(y[jj], V['cv']['full'][jj]):.3f} gate {roc_auc_score(y[jj], g[jj]):.3f}")

os.makedirs("results/paper2", exist_ok=True)
open(f"results/paper2/gate_eval_tau{TAU}.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))
