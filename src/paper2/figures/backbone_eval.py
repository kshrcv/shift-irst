"""Backbone ablation (backbone_ablation.py): the same recipe and gate on Qwen3-VL-8B (main), InternVL3.5-8B and
Qwen3.5-27B (2026-11-14). Same bins / cluster bootstrap as crop_eval.py.
  conda activate vlm_gpu; cd IRfoundation; python paper2/figures/backbone_eval.py -> results/paper2/backbone_ablation.txt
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


def load(pats):
    P = {}
    for p in pats:
        for f in glob.glob(p):
            for l in open(f):
                o = json.loads(l); P[o["id"]] = o["p_vessel"]
    return np.array([P.get(i, np.nan) for i in ids])


D = "results/far_vlm_cv"
SRC = {"Qwen3-VL-8B (main)": ({"cv": [f"{D}/fold[0-4]_full.jsonl"], "ext": [f"{D}/fold-1_full.jsonl"]},
                              {"cv": [f"{D}/fold[0-4]_notext.jsonl", f"{D}/fold[0-4]_notext_rest.jsonl"], "ext": [f"{D}/fold-1_notext.jsonl"]})}
for key, nm in (("internvl35_8b", "InternVL3.5-8B"), ("qwen35_27b", "Qwen3.5-27B")):
    B = f"results/far_vlm_bb/{key}"
    SRC[nm] = ({"cv": [f"{B}/fold[0-4]_full.jsonl"], "ext": [f"{B}/fold-1_full.jsonl"]},
               {"cv": [f"{B}/fold[0-4]_notext.jsonl"], "ext": [f"{B}/fold-1_notext.jsonl"]})
S = {}
for nm, (pf, pi) in SRC.items():
    for st in ("ext", "cv"):
        F, I = load(pf[st]), load(pi[st])
        S[(st, nm, "gated")] = np.where(n <= TAU, F, I)
        S[(st, nm, "always text")] = F
        S[(st, nm, "images only")] = I

rng = np.random.default_rng(0)
ii = np.nonzero(md)[0]; U = np.unique(cl[ii]); idx = {u: ii[cl[ii] == u] for u in U}
BS = [np.concatenate([idx[u] for u in rng.choice(U, len(U))]) for _ in range(1000)]
BS = [b for b in BS if 0 < y[b].sum() < len(b)]


def fa(s, m, rt=0.9):
    ss, yy = s[m], y[m]
    t = np.sort(ss[yy])[::-1][int(np.ceil(rt * yy.sum())) - 1]
    return int(((ss >= t) & ~yy).sum())


def ci(a, b):
    d = [roc_auc_score(y[k], a[k]) - roc_auc_score(y[k], b[k]) for k in BS]
    return roc_auc_score(y[md], a[md]) - roc_auc_score(y[md], b[md]), *np.percentile(d, [2.5, 97.5])


BINS = [("<=12", md & (ne <= 12)), ("13-30", md & (ne >= 13) & (ne <= 30)), (">30", md & (ne > 30)), ("all", md)]
L = ["Backbone ablation on YU-IRX (912). Same recipe, prompt, folds and gate (tau_n = 65). FA = false alarms at 90% recall.",
     "text gain = gated - images only of the same backbone; vs main = gated - gated Qwen3-VL-8B; cluster-bootstrap 95% CI.", ""]
for st in ("ext", "cv"):
    L.append(f"== {st}")
    L.append(f"{'backbone / variant':36s} " + " ".join(f"{b:>6s}" for b, _ in BINS) + "   FA   text gain [CI]          vs main [CI]")
    for nm in SRC:
        for v in ("gated", "always text", "images only"):
            s = S[(st, nm, v)]
            if np.isnan(s[md]).any():
                L.append(f"{nm + ', ' + v:36s} missing ({int(np.isnan(s[md]).sum())} rows)"); continue
            row = f"{nm + ', ' + v:36s} " + " ".join(f"{roc_auc_score(y[m], s[m]):6.3f}" for _, m in BINS) + f" {fa(s, md):4d}"
            if v == "gated":
                row += "   %+.3f [%+.3f,%+.3f]" % ci(s, S[(st, nm, "images only")])
                if nm != "Qwen3-VL-8B (main)":
                    row += "   %+.3f [%+.3f,%+.3f]" % ci(s, S[(st, "Qwen3-VL-8B (main)", "gated")])
            L.append(row)
    L.append("")
open("results/paper2/backbone_ablation.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))
