"""Classical horizon-row background removal as a scorer on YU-IRX (2026-11-22, related-work differentiation).
Residual z = peak of the row-detrended residual r (Eq. npix: running median along each row, the local directional
background estimation of Kim & Lee 2014, Sensors 14:13210, Eq. 10) divided by the clipped background std, i.e. an SCR.
AUC of z (and of |z|) per n_sig bin, against the gated verifier; same cluster bootstrap as a2_hybrid_eval.py.
  conda activate vlm_gpu; cd IRfoundation; python paper2/figures/row_background_eval.py -> results/paper2/row_background.txt
"""
import glob, json
import numpy as np
from sklearn.metrics import roc_auc_score

TAU = 65
D = "results/far_vlm_cv"
rows = [json.loads(l) for l in open("results/far_inputs/cv_manifest.jsonl")]
md = np.array([r["data"] == "moredb" for r in rows])
rows = [r for r, m in zip(rows, md) if m]
ids = [r["id"] for r in rows]
y = np.array([r["label"] for r in rows], bool)
npx = np.array([r["npix"] for r in rows])
cl = np.array([f"{r['group']}_{int(r['t'] // 60)}" for r in rows])
man = {json.loads(l)["id"]: json.loads(l) for l in open("results/far_inputs/moredb_manifest.jsonl")}
z = np.array([man[i]["z"] for i in ids], float)


def load(pats):
    P = {}
    for p in pats:
        for f in glob.glob(p):
            for l in open(f):
                o = json.loads(l); P[o["id"]] = o["p_vessel"]
    return np.array([P.get(i, np.nan) for i in ids])


V = {}
for st, full, img in (("cv", [f"{D}/fold[0-4]_full.jsonl"], [f"{D}/fold[0-4]_notext.jsonl", f"{D}/fold[0-4]_notext_rest.jsonl"]),
                      ("ext", [f"{D}/fold-1_full.jsonl"], [f"{D}/fold-1_notext.jsonl"])):
    V[st] = np.where(npx <= TAU, load(full), load(img))
rng = np.random.default_rng(0)


def boot(ii, a, b=None, n=1000):
    u = np.unique(cl[ii]); idx = {c: ii[cl[ii] == c] for c in u}; out = []
    for _ in range(n):
        jj = np.concatenate([idx[c] for c in rng.choice(u, len(u))])
        if 0 < y[jj].sum() < len(jj):
            out.append(roc_auc_score(y[jj], a[jj]) - (0.5 if b is None else roc_auc_score(y[jj], b[jj])))
    return np.percentile(out, [2.5, 97.5])


L = [f"Row-background residual z (SCR) on YU-IRX: {len(ids)} candidates, {y.sum()} vessels; "
     "AUC [95% cluster-bootstrap CI]; verifier = gated (external / cross-fitted).", ""]
for name, lo, hi in (("<=12", 0, 12), ("13-30", 13, 30), (">30", 31, 10 ** 9), ("all", 0, 10 ** 9)):
    ii = np.where((npx >= lo) & (npx <= hi))[0]
    a = roc_auc_score(y[ii], z[ii]); ci = boot(ii, z) + 0.5
    L.append(f"{name:6s} n={len(ii):4d} pos={y[ii].sum():4d}  z {a:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]  |z| {roc_auc_score(y[ii], np.abs(z[ii])):.3f}"
             f"  verifier {roc_auc_score(y[ii], V['ext'][ii]):.3f} / {roc_auc_score(y[ii], V['cv'][ii]):.3f}")
neg = ~y
L += ["", f"median z: vessels {np.median(z[y]):.1f}, false alarms {np.median(z[neg]):.1f}"]
for c in ("land_clutter", "other_object", "sea_clutter", "sky_clutter"):
    m = np.array([man[i]["cls"] == c for i in ids])
    L.append(f"  {c:13s} n={m.sum():4d} median z {np.median(z[m]):.1f}  AUC vessels vs {c}: {roc_auc_score(np.r_[np.ones(y.sum()), np.zeros(m.sum())], np.r_[z[y], z[m]]):.3f}")
open("results/paper2/row_background.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))
