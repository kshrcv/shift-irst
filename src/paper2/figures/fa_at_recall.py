"""False alarms passed at fixed vessel recall on YU-IRX (moreDB 912), per signal-pixel bin. -> results/paper2/fa_at_recall.txt"""
import json, numpy as np, sys
sys.path.insert(0, ".")
from sklearn.ensemble import HistGradientBoostingClassifier
from eval_far import feats
R = [json.loads(l) for l in open("results/far_inputs/cv_manifest.jsonl")]
md = [r for r in R if r["data"] == "moredb"]
y = np.array([r["label"] for r in md], bool)
ids = [r["id"] for r in md]
def load(paths):
    P = {}
    for p in paths:
        for l in open(p):
            o = json.loads(l); P[o["id"]] = o["p_vessel"]
    return np.array([P[i] for i in ids])
S = {"detector": np.array([r["score"] for r in md]),
     "verifier ext": load(["results/far_vlm_cv/fold-1_full.jsonl"]),
     "verifier cv": load([f"results/far_vlm_cv/fold{k}_full.jsonl" for k in range(5)])}
X = np.array([feats(r) + [r["npix"]] for r in R], float); yy = np.array([r["label"] for r in R])
ir = np.array([r["data"] == "ir1000" for r in R]); mdm = ~ir
hg = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20, random_state=0).fit(X[ir], yy[ir])
S["GBM ext"] = hg.predict_proba(X[mdm])[:, 1]
cv = np.zeros(len(R)); fold = np.array([r["fold"] for r in R])
for k in range(5):
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20, random_state=0).fit(X[fold != k], yy[fold != k])
    cv[fold == k] = m.predict_proba(X[fold == k])[:, 1]
S["GBM cv"] = cv[mdm]
for name in ("SCTransNet", "SeRankDet"):
    P = {json.loads(l)["id"]: json.loads(l)["score_max"] for l in open(f"/hdd10TB/irstd_sota/out/{name}/cand_scores.jsonl")}
    S[name] = np.array([P[i] for i in ids])
npx = np.array([r["npix"] for r in md])  # vessel = own box for moreDB
from sklearn.metrics import roc_auc_score
L = ["False alarms passed at fixed vessel recall, YU-IRX (912 cand.). threshold = largest t with recall >= target.", ""]
for lab, m in (("all", np.ones(len(md), bool)), ("<=12 px", npx <= 12), ("13-30 px", (npx > 12) & (npx <= 30)), (">30 px", npx > 30)):
    L.append(f"== {lab}: n={m.sum()} vessels={y[m].sum()} negatives={(~y[m]).sum()}")
    L.append(f"{'score':14s} {'AUC':>6s} " + " ".join(f"FA@R{int(r*100):d}" for r in (0.8, 0.9, 0.95)))
    for k, s in S.items():
        ss, yy_ = s[m], y[m]
        out = []
        for rt in (0.8, 0.9, 0.95):
            t = np.sort(ss[yy_])[::-1][int(np.ceil(rt * yy_.sum())) - 1]
            out.append(f"{int(((ss >= t) & ~yy_).sum()):4d}/{(~yy_).sum()}")
        L.append(f"{k:14s} {roc_auc_score(yy_, ss):6.3f} " + " ".join(f"{o:>8s}" for o in out))
    L.append("")
open("results/paper2/fa_at_recall.txt", "w").write("\n".join(L)); print("\n".join(L))
