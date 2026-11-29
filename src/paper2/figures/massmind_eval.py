"""MassMIND generalisation evaluation (2026-11-14). All models trained on YU-IR1K only.
Subsets: det = detector proposals (as YU-IRX, primary), all = detector proposals + residual peaks.
Scorers: detector score, n_sig and residual z (trivial), GBM (YU-IR1K, measurements recalibrated), crop classifiers
(external models, *_fold-1_mm.jsonl), verifier images only, verifier always-text and gated (tau_n = 65) per assumed
calibration. Intervals: cluster bootstrap over frames (1000), difference gated(mm_h2.5) - scorer.
  python paper2/figures/massmind_eval.py [--hz unet|mask] -> results/paper2/massmind_{hz}.txt
"""
import json
import sys

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, ".")
import calib_robust as CR  # noqa: E402
from eval_far import feats  # noqa: E402

CR.COND.update({"mm_h1.5": (1.5, 75.0, 0.0), "mm_h2.5": (2.5, 75.0, 0.0), "mm_h4": (4.0, 75.0, 0.0), "yu": (5.0, 25.0, 0.0)})
TAU = 65
hz = sys.argv[sys.argv.index("--hz") + 1] if "--hz" in sys.argv else "unet"
Q = [json.loads(l) for l in open(f"results/far_inputs/massmind_{hz}_manifest.jsonl")]
ids = [r["id"] for r in Q]
y = np.array([r["label"] for r in Q], bool); n = np.array([r["npix"] for r in Q])
det_m = np.array([r["src"] == "det" for r in Q]); cl = np.array([r["key"] for r in Q])


def lp(path, filt=None):
    P = {}
    for l in open(path):
        o = json.loads(l)
        if filt is None or o.get("hz") == filt:
            P[o["id"]] = o["p_vessel"]
    return np.array([P.get(i, np.nan) for i in ids])


S = {"detector score": np.array([r["score"] for r in Q]), "n_sig (trivial)": n.astype(float),
     "residual z (trivial)": np.array([r["z"] for r in Q])}
C = [json.loads(l) for l in open("results/far_inputs/cv_manifest.jsonl")]
Xc = np.array([feats(r) + [r["npix"]] for r in C], float); yc = np.array([r["label"] for r in C])
irm = np.array([r["data"] == "ir1000" for r in C])
gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20, random_state=0).fit(Xc[irm], yc[irm])
for c in ("mm_h2.5", "yu"):
    S[f"GBM, measurements ({c})"] = gb.predict_proba(np.array([feats(CR.recal(r, c)) + [r["npix"]] for r in Q], float))[:, 1]
NM = {"resnet50": "ResNet-50", "convnext_t": "ConvNeXt-T", "vit_b": "ViT-B/16", "siglip2_b": "SigLIP2"}
for m, nm in NM.items():
    for v, vn in (("img", ""), ("fus", " + meas.")):
        try:
            S[nm + vn] = lp(f"results/crop_baselines/{m}_{v}_fold-1_mm.jsonl", hz)
        except FileNotFoundError:
            pass
img = lp(f"results/massmind/pred_{hz}_notext.jsonl")
S["verifier, images only"] = img
for c in ("mm_h2.5", "mm_h1.5", "mm_h4", "yu"):
    full = lp(f"results/massmind/pred_{hz}_{c}.jsonl")
    S[f"verifier, always text ({c})"] = full
    S[f"verifier, gated ({c})"] = np.where(n <= TAU, full, img)
ref = S["verifier, gated (mm_h2.5)"]

rng = np.random.default_rng(0)


def boots(mask):
    ii = np.nonzero(mask)[0]; U = np.unique(cl[ii]); idx = {u: ii[cl[ii] == u] for u in U}
    out = [np.concatenate([idx[u] for u in rng.choice(U, len(U))]) for _ in range(1000)]
    return [b for b in out if 0 < y[b].sum() < len(b)]


SUB = [("det", det_m), ("all", np.ones(len(Q), bool))]
BS = {k: boots(m) for k, m in SUB}
L = [f"MassMIND ({hz} horizon): {len(Q)} candidates in {len(set(cl))} frames, {y.sum()} targets; "
     f"detector proposals {det_m.sum()} ({y[det_m].sum()} targets). Models trained on YU-IR1K only.",
     "AUC [det | all]; diff = gated(mm_h2.5) - scorer, 95% frame-bootstrap CI", ""]
for nm, s in S.items():
    if np.isnan(s).any():
        L.append(f"{nm:42s} missing"); continue
    parts = []
    for k, m in SUB:
        a = roc_auc_score(y[m], s[m])
        if s is ref:
            parts.append(f"{a:.3f}                      ")
        else:
            d = [roc_auc_score(y[b], ref[b]) - roc_auc_score(y[b], s[b]) for b in BS[k]]
            lo, hi = np.percentile(d, [2.5, 97.5])
            parts.append(f"{a:.3f} d {roc_auc_score(y[m], ref[m]) - a:+.3f} [{lo:+.3f},{hi:+.3f}]")
    L.append(f"{nm:42s} " + " | ".join(parts))
open(f"results/paper2/massmind_{hz}.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))
