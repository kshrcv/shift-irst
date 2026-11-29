"""MassMIND: the nine IRSTD networks (trained on YU-IR1K only; /hdd10TB/irstd_sota/scripts/massmind_score.py, score_max
inside the box) against the external gated verifier (mm_h2.5) and the trivial scores (2026-11-15). Same subsets and
frame bootstrap as massmind_eval.py.
  python paper2/figures/massmind_irstd_eval.py [--hz unet|mask] -> results/paper2/massmind_irstd_{hz}.txt
"""
import json
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

TAU = 65
hz = sys.argv[sys.argv.index("--hz") + 1] if "--hz" in sys.argv else "unet"
Q = [json.loads(l) for l in open(f"results/far_inputs/massmind_{hz}_manifest.jsonl")]
ids = [(r["id"], r["file"]) for r in Q]
y = np.array([r["label"] for r in Q], bool); n = np.array([r["npix"] for r in Q])
det_m = np.array([r["src"] == "det" for r in Q]); cl = np.array([r["key"] for r in Q])


def lp(path, key="p_vessel", k2=False):
    P = {}
    for l in open(path):
        o = json.loads(l); P[(o["id"], o["file"]) if k2 else o["id"]] = o[key]
    return np.array([P.get(i if k2 else i[0], np.nan) for i in ids])


img, full = lp(f"results/massmind/pred_{hz}_notext.jsonl"), lp(f"results/massmind/pred_{hz}_mm_h2.5.jsonl")
S = {"verifier, gated (mm_h2.5)": np.where(n <= TAU, full, img),
     "detector score": np.array([r["score"] for r in Q], float), "residual z (trivial)": np.array([r["z"] for r in Q])}
for m in ("ACM", "ALCNet", "RDIAN", "DNANet", "UIUNet", "MSHNet", "NS-FPN", "SCTransNet", "SeRankDet"):
    S[m] = lp(f"/hdd10TB/irstd_sota/out/{m}/massmind_cand_scores.jsonl", "score_max", True)
ref = S["verifier, gated (mm_h2.5)"]
rng = np.random.default_rng(0)


def boots(mask):
    ii = np.nonzero(mask)[0]; U = np.unique(cl[ii]); idx = {u: ii[cl[ii] == u] for u in U}
    out = [np.concatenate([idx[u] for u in rng.choice(U, len(U))]) for _ in range(1000)]
    return [b for b in out if 0 < y[b].sum() < len(b)]


SUB = [("det", det_m), ("all", np.ones(len(Q), bool))]
BS = {k: boots(m) for k, m in SUB}


def fa(s, m, rt=0.9):
    ss, yy = s[m], y[m]
    t = np.sort(ss[yy])[::-1][int(np.ceil(rt * yy.sum())) - 1]
    return int(((ss >= t) & ~yy).sum())


L = [f"MassMIND ({hz} horizon), IRSTD networks trained on YU-IR1K only: {len(Q)} candidates, {y.sum()} targets; "
     f"detector proposals {det_m.sum()} ({y[det_m].sum()} targets).",
     "AUC [det | all], FA = false alarms at 90% recall; diff = verifier gated(mm_h2.5) - scorer, 95% frame-bootstrap CI", ""]
for nm, s in S.items():
    if np.isnan(s).any():
        L.append(f"{nm:28s} missing {int(np.isnan(s).sum())}"); continue
    parts = []
    for k, m in SUB:
        a = roc_auc_score(y[m], s[m]); f = f"{a:.3f} FA {fa(s, m):4d}/{int((~y[m]).sum())}"
        if s is not ref:
            d = [roc_auc_score(y[b], ref[b]) - roc_auc_score(y[b], s[b]) for b in BS[k]]
            f += " d %+.3f [%+.3f,%+.3f]" % (roc_auc_score(y[m], ref[m]) - a, *np.percentile(d, [2.5, 97.5]))
        parts.append(f"{f:45s}")
    L.append(f"{nm:28s} " + " | ".join(parts))
open(f"results/paper2/massmind_irstd_{hz}.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))
