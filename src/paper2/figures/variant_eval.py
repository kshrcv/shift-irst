"""Reviewer ablations (2026-11-17), evaluation of finetune_far_vlm_variant.py.
  noD    (A6) detector-score line removed from the evidence
  pxonly (A3) pixel offset only; no range / height / length / camera constants
  ir1k   (A5) models trained on YU-IR1K rows only -> tau_n selection without YU-IRX in any model
For noD / pxonly: AUC per n_sig bin of full / images only / gated (tau 65) on YU-IRX, FA at 90% recall,
and main-minus-variant differences of the gated score (video x 60 s cluster bootstrap, 1000).
  conda activate vlm_gpu; cd IRfoundation; python paper2/figures/variant_eval.py -> results/paper2/variant_eval.txt
"""
import glob, json, os
import numpy as np
from sklearn.metrics import roc_auc_score

TAU = 65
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


def setpair(D, st):
    if st == "cv":
        F = load([f"{D}/fold[0-4]_full.jsonl"]); I = load([f"{D}/fold[0-4]_notext.jsonl", f"{D}/fold[0-4]_notext_rest.jsonl"])
    else:
        F = load([f"{D}/fold-1_full.jsonl"]); I = load([f"{D}/fold-1_notext.jsonl"])
    return {"full": F, "img": I, "gate": np.where(npx <= TAU, F, I)}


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
L = ["Reviewer ablations A6 (noD), A3 (pxonly), A5 (ir1k). YU-IRX 912 candidates; bins by n_sig (eval).",
     "diff = main gated - variant gated (and main full - variant full), cluster bootstrap 95% CI.", ""]
MAIN = {st: setpair("results/far_vlm_cv", st) for st in ("ext", "cv")}
for v in ("noD", "pxonly"):
    D = f"results/far_vlm_var_{v}"
    for st in ("ext", "cv"):
        S = setpair(D, st)
        if np.isnan(S["full"][md]).any():
            L.append(f"== {v} {st}: missing predictions ({np.isnan(S['full'][md]).sum()}), skipped"); continue
        L.append(f"== {v} {st}")
        L.append(f"{'score':18s} " + " ".join(f"{b:>6s}" for b, *_ in BINS) + "   FA   diff all [CI]          diff <=12 [CI]         diff <=65 [CI]")
        for nm, sc in (("main full", MAIN[st]["full"]), ("main images", MAIN[st]["img"]), ("main gated", MAIN[st]["gate"]),
                       (f"{v} full", S["full"]), (f"{v} images", S["img"]), (f"{v} gated", S["gate"])):
            row = f"{nm:18s} "
            for b, lo, hi in BINS:
                ii = np.nonzero(md & (npe >= lo) & (npe <= hi))[0]
                row += f"{roc_auc_score(y[ii], sc[ii]):6.3f} "
            row += f" {fa(sc, np.nonzero(md)[0]):4d}"
            if nm.startswith(v) and not nm.endswith("images"):
                ref = MAIN[st]["gate"] if nm.endswith("gated") else MAIN[st]["full"]
                for m in (md, md & (npe <= 12), md & (npx <= TAU)):
                    ii = np.nonzero(m)[0]; c = boot(ii, ref, sc)
                    row += f"   {roc_auc_score(y[ii], ref[ii]) - roc_auc_score(y[ii], sc[ii]):+.3f} [{c[0]:+.3f},{c[1]:+.3f}]"
            L.append(row)
        L.append("")

# ---- A5: tau selection from YU-IR1K-only models
INF = 10 ** 9
T = list(range(0, 201, 5)) + [INF]
K = setpair("results/far_vlm_var_ir1k", "cv")
assert not np.isnan(K["full"][ir]).any() and not np.isnan(K["img"][ir]).any()
g = lambda F, I, t: np.where(npx <= t, F, I)
auc = lambda m, s: roc_auc_score(y[m], s[m])
sel = [auc(ir, g(K["full"], K["img"], t)) for t in T]
tau = T[int(np.argmax(sel))]
L.append("== ir1k (A5): models trained on YU-IR1K rows only, out-of-fold on YU-IR1K (6752)")
L.append(f"OOF AUC full {auc(ir, K['full']):.4f}, images only {auc(ir, K['img']):.4f}")
L.append(f"selected tau = {tau if tau < INF else 'inf'}  AUC {max(sel):.4f}   (tau 0: {sel[0]:.4f}, 65: {sel[T.index(65)]:.4f}, inf: {sel[-1]:.4f})")
nested = [T[int(np.argmax([auc(ir & (fold != k), g(K['full'], K['img'], t)) for t in T]))] for k in range(5)]
L.append(f"nested (other folds): {nested}")
U = np.unique(cl[ir]); idx = {u: np.where(ir & (cl == u))[0] for u in U}; bs = []
for _ in range(200):
    ii = np.concatenate([idx[u] for u in rng.choice(U, len(U))])
    bs.append(T[int(np.argmax([roc_auc_score(y[ii], g(K['full'], K['img'], t)[ii]) for t in T]))])
bs = np.array(bs)
L.append(f"bootstrap (200, video clusters): median {np.median(bs):.0f}, 5-95% {np.percentile(bs, 5):.0f}-{np.percentile(bs, 95):.0f}")
near = [t for t, a in zip(T, sel) if a >= max(sel) - 0.001]
L.append(f"taus within 0.001 of the max: {[t if t < INF else 'inf' for t in near]}")
L.append("YU-IRX AUC of the main models with this tau (ext / cv): "
         f"{auc(md, g(MAIN['ext']['full'], MAIN['ext']['img'], tau)):.4f} / {auc(md, g(MAIN['cv']['full'], MAIN['cv']['img'], tau)):.4f}"
         f"   (tau 65: {auc(md, MAIN['ext']['gate']):.4f} / {auc(md, MAIN['cv']['gate']):.4f})")
L += ["", "tau   YU-IR1K OOF (ir1k models)"] + [f"{t if t < INF else 'inf':>4}  {a:.4f}" for t, a in zip(T, sel)]
os.makedirs("results/paper2", exist_ok=True)
open("results/paper2/variant_eval.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L[:60]))
