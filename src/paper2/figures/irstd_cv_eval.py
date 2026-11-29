"""IRSTD networks retrained under the verifier's cross-fitting (/hdd10TB/irstd_sota/scripts/train_cv.py, 2026-11-14)
against their external (YU-IR1K-only) versions and the cross-fitted gated verifier. Same bins / cluster bootstrap as
crop_eval.py.  python paper2/figures/irstd_cv_eval.py -> results/paper2/irstd_cv.txt
"""
import glob
import json

import numpy as np
from sklearn.metrics import roc_auc_score

TAU = 65
R = [json.loads(l) for l in open("results/far_inputs/cv_manifest.jsonl")]
ids = [r["id"] for r in R]
y = np.array([r["label"] for r in R], bool); n = np.array([r["npix"] for r in R]); ne = np.array([r["npix_eval"] for r in R])
md = np.array([r["data"] == "moredb" for r in R])
cl = np.array([r["group"] if r["data"] == "ir1000" else f"{r['group']}_{int(r['t'] // 60)}" for r in R])


def load(pats, key="p_vessel"):
    P = {}
    for p in pats:
        for f in glob.glob(p):
            for l in open(f):
                o = json.loads(l); P[o["id"]] = o[key]
    return np.array([P.get(i, np.nan) for i in ids])


D = "results/far_vlm_cv"
S = {"verifier, gated (cross-fitted)": np.where(n <= TAU, load([f"{D}/fold[0-4]_full.jsonl"]),
                                                load([f"{D}/fold[0-4]_notext.jsonl", f"{D}/fold[0-4]_notext_rest.jsonl"])),
     "detector score": np.array([r["score"] for r in R], float)}
for m in ("SCTransNet", "SeRankDet"):
    S[f"{m}, external"] = load([f"/hdd10TB/irstd_sota/out/{m}/cand_scores.jsonl"], "score_max")
    S[f"{m}, cross-fitted"] = load([f"/hdd10TB/irstd_sota/out_cv/{m}/fold[0-4]/cand_scores.jsonl"], "score_max")
ref = S["verifier, gated (cross-fitted)"]

rng = np.random.default_rng(0)
ii = np.nonzero(md)[0]; U = np.unique(cl[ii]); idx = {u: ii[cl[ii] == u] for u in U}
BS = [np.concatenate([idx[u] for u in rng.choice(U, len(U))]) for _ in range(1000)]
BS = [b for b in BS if 0 < y[b].sum() < len(b)]


def fa(s, m, rt=0.9):
    ss, yy = s[m], y[m]
    t = np.sort(ss[yy])[::-1][int(np.ceil(rt * yy.sum())) - 1]
    return int(((ss >= t) & ~yy).sum())


BINS = [("<=12", md & (ne <= 12)), ("13-30", md & (ne >= 13) & (ne <= 30)), (">30", md & (ne > 30)), ("all", md)]
L = ["IRSTD networks retrained with the verifier's cross-fitting (YU-IRX videos of the other folds in training).",
     "AUC on YU-IRX (912) by n_sig; FA = false alarms at 90% recall (of 433); diff = verifier cv gated - scorer, cluster-bootstrap 95% CI.", "",
     f"{'scorer':34s} " + " ".join(f"{b:>6s}" for b, _ in BINS) + "   FA   diff [CI]"]
for nm, s in S.items():
    if np.isnan(s[md]).any():
        L.append(f"{nm:34s} missing {int(np.isnan(s[md]).sum())}"); continue
    row = f"{nm:34s} " + " ".join(f"{roc_auc_score(y[m], s[m]):6.3f}" for _, m in BINS) + f" {fa(s, md):4d}"
    if s is not ref:
        d = [roc_auc_score(y[b], ref[b]) - roc_auc_score(y[b], s[b]) for b in BS]
        row += "   %+.3f [%+.3f,%+.3f]" % (roc_auc_score(y[md], ref[md]) - roc_auc_score(y[md], s[md]), *np.percentile(d, [2.5, 97.5]))
    L.append(row)
open("results/paper2/irstd_cv.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))
