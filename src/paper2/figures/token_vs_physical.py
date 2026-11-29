"""Images-only (target + context visual tokens) vs full verifier (with physical-relation text), YU-IRX 912.
Same fine-tuned model; 'notext' = evidence text removed at test (trained with p=0.15 text dropout).
-> results/paper2/token_vs_physical.txt"""
import json, numpy as np
from sklearn.metrics import roc_auc_score
D = "results/far_vlm_cv"
R = [json.loads(l) for l in open("results/far_inputs/cv_manifest.jsonl")]
md = [r for r in R if r["data"] == "moredb"]
ids = [r["id"] for r in md]; y = np.array([r["label"] for r in md], bool); npx = np.array([r["npix"] for r in md])
cl = np.array([f'{r["video"]}_{int(r.get("t", 0) // 60)}' for r in md])
def load(files):
    P = {}
    for f in files:
        for l in open(f):
            o = json.loads(l); P[o["id"]] = o["p_vessel"]
    return np.array([P[i] for i in ids])
S = {}
for cond in ("full", "notext", "notext_nocontext", "notext_nodetail"):
    S[("cv", cond)] = load([f"{D}/fold{k}_{cond}.jsonl" for k in range(5)])
    S[("ext", cond)] = load([f"{D}/fold-1_{cond}.jsonl"])
rng = np.random.default_rng(0); U = np.unique(cl)
def boot(m, a, b):
    idx = {u: np.where((cl == u) & m)[0] for u in U}
    out = []
    for _ in range(1000):
        ii = np.concatenate([idx[u] for u in rng.choice(U, len(U))])
        if y[ii].all() or (~y[ii]).all(): continue
        out.append(roc_auc_score(y[ii], a[ii]) - roc_auc_score(y[ii], b[ii]))
    return np.percentile(out, [2.5, 97.5])
def fa(s, m, rt=0.9):
    ss, yy = s[m], y[m]; t = np.sort(ss[yy])[::-1][int(np.ceil(rt * yy.sum())) - 1]
    return int(((ss >= t) & ~yy).sum()), int((~yy).sum())
L = ["YU-IRX 912: images-only (target+context tokens) vs full (+ physical-relation text). Cluster bootstrap 1000 (video x 60 s).", ""]
for st in ("cv", "ext"):
    L.append(f"== {st}")
    L.append(f"{'bin':9s} {'n':>4s} {'pos':>4s} {'full':>6s} {'imgonly':>7s} {'tgtonly':>7s} {'ctxonly':>7s}  full-imgonly [95% CI]   FA@R90 full / imgonly")
    for lab, m in (("<=12", npx <= 12), ("13-30", (npx > 12) & (npx <= 30)), (">30", npx > 30), ("all", np.ones(len(md), bool))):
        a = {c: roc_auc_score(y[m], S[(st, c)][m]) for c in ("full", "notext", "notext_nocontext", "notext_nodetail")}
        lo, hi = boot(m, S[(st, "full")], S[(st, "notext")])
        f1, n0 = fa(S[(st, "full")], m); f2, _ = fa(S[(st, "notext")], m)
        L.append(f"{lab:9s} {m.sum():4d} {y[m].sum():4d} {a['full']:6.3f} {a['notext']:7.3f} {a['notext_nocontext']:7.3f} {a['notext_nodetail']:7.3f}  {a['full']-a['notext']:+.3f} [{lo:+.3f},{hi:+.3f}]   {f1}/{n0} vs {f2}/{n0}")
    L.append("")
open("results/paper2/token_vs_physical.txt", "w").write("\n".join(L)); print("\n".join(L))
