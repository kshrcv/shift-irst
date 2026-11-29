"""Reviewer item A4 (2026-11-17): per-video results on YU-IRX and leave-one-video-out pooled AUC.
  python paper2/figures/a4_per_video.py -> results/paper2/a4_per_video.txt
"""
import glob, json
import numpy as np
from sklearn.metrics import roc_auc_score

TAU, D = 65, "results/far_vlm_cv"
R = [json.loads(l) for l in open("results/far_inputs/cv_manifest.jsonl")]
ids = [r["id"] for r in R]
def load(pats):
    P = {}
    for p in pats:
        for f in glob.glob(p):
            for l in open(f):
                o = json.loads(l); P[o["id"]] = o["p_vessel"]
    return np.array([P.get(i, np.nan) for i in ids])
n = np.array([r["npix"] for r in R]); ne = np.array([r["npix_eval"] for r in R])
S = {"detector": np.array([r["score"] for r in R], float),
     "ext gated": np.where(n <= TAU, load([f"{D}/fold-1_full.jsonl"]), load([f"{D}/fold-1_notext.jsonl"])),
     "cv gated": np.where(n <= TAU, load([f"{D}/fold[0-4]_full.jsonl"]),
                          load([f"{D}/fold[0-4]_notext.jsonl", f"{D}/fold[0-4]_notext_rest.jsonl"])),
     "cv images only": load([f"{D}/fold[0-4]_notext.jsonl", f"{D}/fold[0-4]_notext_rest.jsonl"])}
md = np.array([r["data"] == "moredb" for r in R]); y = np.array([r["label"] for r in R], bool)
g = np.array([r["group"] for r in R]); fo = np.array([r["fold"] for r in R])
frames = {}
for r in R:
    if r["data"] == "moredb":
        frames.setdefault(r["group"], set()).add(r["file"])
auc = lambda m, s: roc_auc_score(y[m], s[m]) if 0 < y[m].sum() < m.sum() else float("nan")
L = ["Per video (YU-IRX). AUC; n<=12 = candidates with n_sig<=12.", "",
     f"{'video':28s} fold frames  cand  ves  n<=12 " + " ".join(f"{k:>14s}" for k in S)]
for v in sorted(set(g[md]), key=lambda v: -(md & (g == v)).sum()):
    m = md & (g == v)
    L.append(f"{v:28s} {fo[m][0]:4d} {len(frames[v]):6d} {m.sum():5d} {y[m].sum():4d} {(m & (ne <= 12)).sum():6d} "
             + " ".join(f"{auc(m, s):14.3f}" for s in S.values()))
L.append(f"{'all':28s} {'':4s} {sum(len(f) for f in frames.values()):6d} {md.sum():5d} {y[md].sum():4d} {(md & (ne <= 12)).sum():6d} "
         + " ".join(f"{auc(md, s):14.3f}" for s in S.values()))
L += ["", "Leave one video out (pooled AUC of the remaining six videos):"]
for v in sorted(set(g[md])):
    m = md & (g != v)
    L.append(f"  without {v:28s} " + " ".join(f"{k} {auc(m, s):.3f}" for k, s in S.items()))
L += ["", "Gated - images only (cv) per video, all and n_sig<=65:"]
for v in sorted(set(g[md])):
    m = md & (g == v); m2 = m & (n <= TAU)
    L.append(f"  {v:28s} all {auc(m, S['cv gated']) - auc(m, S['cv images only']):+.3f}   <=65 (n={m2.sum()}, ves {y[m2].sum()}) "
             f"{auc(m2, S['cv gated']) - auc(m2, S['cv images only']):+.3f}")
open("results/paper2/a4_per_video.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))
