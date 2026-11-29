"""Evaluation of the learned crop-classifier baselines (crop_baselines.py) against the gated VLM verifier (2026-11-14).
  conda activate vlm_gpu; cd IRfoundation; python paper2/figures/crop_eval.py -> results/paper2/crop_baselines.txt
"""
import glob
import json
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, ".")
from eval_far import feats  # noqa: E402

TAU = 65
R = [json.loads(l) for l in open("results/far_inputs/cv_manifest.jsonl")]
ids = [r["id"] for r in R]
y = np.array([r["label"] for r in R], bool); n = np.array([r["npix"] for r in R]); ne = np.array([r["npix_eval"] for r in R])
md = np.array([r["data"] == "moredb" for r in R]); ir = ~md; fold = np.array([r["fold"] for r in R])
cl = np.array([r["group"] if r["data"] == "ir1000" else f"{r['group']}_{int(r['t'] // 60)}" for r in R])


def load(pats):
    P = {}
    for p in pats:
        for f in glob.glob(p):
            for l in open(f):
                o = json.loads(l); P[o["id"]] = o["p_vessel"]
    return np.array([P.get(i, np.nan) for i in ids])


D = "results/far_vlm_cv"; C = "results/crop_baselines"
S = {}
for st, pf, pi in (("cv", [f"{D}/fold[0-4]_full.jsonl"], [f"{D}/fold[0-4]_notext.jsonl", f"{D}/fold[0-4]_notext_rest.jsonl"]),
                   ("ext", [f"{D}/fold-1_full.jsonl"], [f"{D}/fold-1_notext.jsonl"])):
    F, I = load(pf), load(pi)
    S[(st, "ours (gated VLM)")] = np.where(n <= TAU, F, I)
    S[(st, "VLM, images only")] = I
X = np.array([feats(r) + [r["npix"]] for r in R], float)
mk = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20, random_state=0)
g = np.zeros(len(R))
for k in range(5):
    g[fold == k] = mk().fit(X[fold != k], y[fold != k]).predict_proba(X[fold == k])[:, 1]
S[("cv", "GBM, measurements")] = g; S[("ext", "GBM, measurements")] = mk().fit(X[ir], y[ir]).predict_proba(X)[:, 1]
det = np.array([r["score"] for r in R])
for st in ("cv", "ext"):
    S[(st, "detector score")] = det
NAMES = {"resnet50": "ResNet-50", "convnext_t": "ConvNeXt-T", "vit_b": "ViT-B/16", "siglip2_b": "SigLIP2 ViT-B/16"}
for m, nm in NAMES.items():
    for v, vn in (("img", "images"), ("fus", "images + measurements")):
        S[("cv", f"{nm}, {vn}")] = load([f"{C}/{m}_{v}_fold[0-4].jsonl"])
        S[("ext", f"{nm}, {vn}")] = load([f"{C}/{m}_{v}_fold-1.jsonl"])

rng = np.random.default_rng(0)
ii = np.nonzero(md)[0]; U = np.unique(cl[ii]); idx = {u: ii[cl[ii] == u] for u in U}
BS = [np.concatenate([idx[u] for u in rng.choice(U, len(U))]) for _ in range(1000)]
BS = [b for b in BS if 0 < y[b].sum() < len(b)]


def auc(s, m):
    return roc_auc_score(y[m], s[m]) if not np.isnan(s[m]).any() else np.nan


def fa(s, m, rt=0.9):
    ss, yy = s[m], y[m]
    t = np.sort(ss[yy])[::-1][int(np.ceil(rt * yy.sum())) - 1]
    return int(((ss >= t) & ~yy).sum())


BINS = [("<=12", md & (ne <= 12)), ("13-30", md & (ne >= 13) & (ne <= 30)), (">30", md & (ne > 30)), ("all", md)]
L = ["Learned crop-classifier baselines vs the gated VLM verifier. YU-IRX 912 (433 negatives); FA@R90 = false alarms passed at 90% recall.",
     "Diff = ours - baseline on all YU-IRX, cluster-bootstrap 95% CI. IR1K = in-domain cross-fitted AUC (cv only).", ""]
for st in ("ext", "cv"):
    L.append(f"== {st}")
    L.append(f"{'scorer':38s} " + " ".join(f"{b:>6s}" for b, _ in BINS) + "  FA@R90   IR1K   diff [CI]")
    ours = S[(st, "ours (gated VLM)")]
    for (s2, nm), s in S.items():
        if s2 != st:
            continue
        if np.isnan(s[md]).any():
            L.append(f"{nm:38s} (missing)"); continue
        a = [auc(s, m) for _, m in BINS]
        irk = auc(s, ir) if st == "cv" else np.nan
        if nm.startswith("ours"):
            d = ""
        else:
            dd = [auc(ours, b) - auc(s, b) for b in BS]; lo, hi = np.percentile(dd, [2.5, 97.5])
            d = f"{auc(ours, md) - a[-1]:+.3f} [{lo:+.3f},{hi:+.3f}]"
        L.append(f"{nm:38s} " + " ".join(f"{v:6.3f}" for v in a) + f"  {fa(s, md):3d}/433  {irk:5.3f}  {d}")
    L.append("")
open("results/paper2/crop_baselines.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))
