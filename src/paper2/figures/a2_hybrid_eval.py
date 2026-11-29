"""Reviewer item A2 (2026-11-17): does the VLM reading the evidence text add anything over simple combinations of a
measurement-only GBM and the images-only verifier?
  H1 hybrid : GBM if n_sig <= 65 else images-only verifier (same gate, no VLM text reasoning)
  H2 stack  : GBM on [measurements, n_sig, p_img]  (late fusion of the images-only verifier)
              cv : trained in the same video folds on out-of-fold p_img
              ext: trained on YU-IR1K with the cross-fitted (out-of-fold) p_img of YU-IR1K, applied with the external p_img
  H3 hybrid-stack : H2 if n_sig <= 65 else images-only verifier
Same bins / cluster bootstrap as gate_eval.py.
  conda activate vlm_gpu; cd IRfoundation; python paper2/figures/a2_hybrid_eval.py -> results/paper2/a2_hybrid.txt
"""
import glob, json, sys
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
sys.path.insert(0, ".")
from eval_far import feats  # noqa: E402

TAU = 65
D = "results/far_vlm_cv"
rows = [json.loads(l) for l in open("results/far_inputs/cv_manifest.jsonl")]
ids = [r["id"] for r in rows]
y = np.array([r["label"] for r in rows], bool)
npx = np.array([r["npix"] for r in rows]); npe = np.array([r["npix_eval"] for r in rows])
md = np.array([r["data"] == "moredb" for r in rows]); ir = ~md
fold = np.array([r["fold"] for r in rows])
cl = np.array([r["group"] if r["data"] == "ir1000" else f"{r['group']}_{int(r['t'] // 60)}" for r in rows])


def load(pats):
    P = {}
    for p in pats:
        for f in glob.glob(p):
            for l in open(f):
                o = json.loads(l); P[o["id"]] = o["p_vessel"]
    return np.array([P.get(i, np.nan) for i in ids])


V = {"cv": {"full": load([f"{D}/fold[0-4]_full.jsonl"]),
            "img": load([f"{D}/fold[0-4]_notext.jsonl", f"{D}/fold[0-4]_notext_rest.jsonl"])},
     "ext": {"full": load([f"{D}/fold-1_full.jsonl"]), "img": load([f"{D}/fold-1_notext.jsonl"])}}
for st in V:
    V[st]["gate"] = np.where(npx <= TAU, V[st]["full"], V[st]["img"])
assert not np.isnan(V["cv"]["img"]).any(), "cv img missing"

X = np.array([feats(r) + [r["npix"]] for r in rows], float)
HP = dict(max_iter=300, learning_rate=0.05, min_samples_leaf=20, random_state=0)
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
G, S = {}, {}
g = np.zeros(len(rows)); s = np.zeros(len(rows)); Xs = np.c_[X, lg(V["cv"]["img"])]
for k in range(5):
    tr, te = fold != k, fold == k
    g[te] = HistGradientBoostingClassifier(**HP).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    s[te] = HistGradientBoostingClassifier(**HP).fit(Xs[tr], y[tr]).predict_proba(Xs[te])[:, 1]
G["cv"], S["cv"] = g, s
G["ext"] = HistGradientBoostingClassifier(**HP).fit(X[ir], y[ir]).predict_proba(X)[:, 1]
pe = np.where(ir, V["cv"]["img"], V["ext"]["img"])           # OOF p_img on YU-IR1K for training, external p_img on YU-IRX
Xe = np.c_[X, lg(pe)]
S["ext"] = HistGradientBoostingClassifier(**HP).fit(Xe[ir], y[ir]).predict_proba(Xe)[:, 1]

rng = np.random.default_rng(0)


def boot(ii, a, b, n=1000):
    u = np.unique(cl[ii]); idx = {c: ii[cl[ii] == c] for c in u}; out = []
    for _ in range(n):
        jj = np.concatenate([idx[c] for c in rng.choice(u, len(u))])
        if 0 < y[jj].sum() < len(jj):
            out.append(roc_auc_score(y[jj], a[jj]) - roc_auc_score(y[jj], b[jj]))
    return np.percentile(out, [2.5, 97.5])


def fa(sc, ii, rt=0.9):
    ss, yy = sc[ii], y[ii]
    t = np.sort(ss[yy])[::-1][int(np.ceil(rt * yy.sum())) - 1]
    return int(((ss >= t) & ~yy).sum())


BINS = [("<=12", 0, 12), ("13-30", 13, 30), (">30", 31, 10 ** 9), ("<=65", 0, 65), ("all", 0, 10 ** 9)]
L = ["A2: gated verifier vs combinations of GBM (measurements) and the images-only verifier. YU-IRX 912.",
     "AUC per n_sig bin; FA = false alarms at 90% recall (all, of 433); diff = verifier gated - scorer, cluster bootstrap 95% CI.", ""]
for st in ("ext", "cv"):
    sc = {"GBM": G[st], "verifier images only": V[st]["img"],
          "H1 GBM<=65 | img>65": np.where(npx <= TAU, G[st], V[st]["img"]),
          "H2 GBM(meas + p_img)": S[st],
          "H3 H2<=65 | img>65": np.where(npx <= TAU, S[st], V[st]["img"]),
          "verifier gated": V[st]["gate"]}
    L.append(f"== {st}")
    L.append(f"{'scorer':24s} " + " ".join(f"{b:>6s}" for b, *_ in BINS) + "   FA   diff all [CI]        diff <=65 [CI]")
    ref = sc["verifier gated"]
    for nm, v in sc.items():
        row = f"{nm:24s} "
        for b, lo, hi in BINS:
            ii = np.nonzero(md & (npe >= lo) & (npe <= hi))[0]
            row += f"{roc_auc_score(y[ii], v[ii]):6.3f} "
        row += f" {fa(v, np.nonzero(md)[0]):4d}"
        if v is not ref:
            for m in (md, md & (npx <= TAU)):
                ii = np.nonzero(m)[0]; c = boot(ii, ref, v)
                row += f"   {roc_auc_score(y[ii], ref[ii]) - roc_auc_score(y[ii], v[ii]):+.3f} [{c[0]:+.3f},{c[1]:+.3f}]"
        L.append(row)
    L.append("")
open("results/paper2/a2_hybrid.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))
