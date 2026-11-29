"""
Evaluation of the cross-fitted far VLM v2 (finetune_far_vlm_cv.py), 2026-11-07.

Scorers (all out-of-video): detector score, residual z, evidence HGB (same folds,
same rows, same evidence + npix), VLM full.  Bins: npix_eval (vessel GT box for
IR1000 positives).  CIs: cluster bootstrap by source video (IR1000) and
video x 60 s segment (moreDB).
Reliance: on the ablation rows (npix <= 30 + all moreDB), AUC drop when the
context image is blanked (= context reliance) vs when the detail image is
blanked (= target reliance), per pixel bin, paired bootstrap.
External: fold -1 (IR1000-only training) on IR_moreDB.

  python eval_far_cv.py [--model qwen35_27b]   -> results/far_vlm_cv{_tag}/eval.txt
"""
import argparse
import glob
import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from eval_far import feats

BINS = [(0, 4, "<=4 px"), (5, 12, "5-12 px"), (13, 30, "13-30 px"), (31, 10 ** 9, ">30 px"), (0, 10 ** 9, "all")]


def preds(rd, cond, folds):
    P = {}
    for k in folds:
        for f in glob.glob(f"{rd}/fold{k}_{cond}.jsonl"):
            for l in open(f):
                q = json.loads(l)
                P[q["id"]] = q["p_vessel"]
    return P


def cluster(r):
    return r["group"] if r["data"] == "ir1000" else f"{r['group']}_{int(r['t'] // 60)}"


def boot_ci(y, scores, cl, rng, n=1000):
    """scores: list of arrays; returns CI of AUC(scores[0]) - AUC(scores[1]) (or of AUC(scores[0]) if one)."""
    u = np.unique(cl)
    idx = {c: np.nonzero(cl == c)[0] for c in u}
    d = []
    for _ in range(n):
        ii = np.concatenate([idx[c] for c in rng.choice(u, len(u))])
        if 0 < y[ii].sum() < len(ii):
            a = [roc_auc_score(y[ii], s[ii]) for s in scores]
            d.append(a[0] - a[1] if len(a) > 1 else a[0])
    return np.percentile(d, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3vl_8b")
    a = ap.parse_args()
    rd = "results/far_vlm_cv" + ("" if a.model == "qwen3vl_8b" else "_" + a.model)
    rows = [json.loads(l) for l in open("results/far_inputs/cv_manifest.jsonl")]
    X = np.array([feats(r) + [r["npix"]] for r in rows], float)
    y = np.array([r["label"] for r in rows])
    fold = np.array([r["fold"] for r in rows])
    hgb = np.zeros(len(rows))
    for k in range(5):
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20, random_state=0)
        m.fit(X[fold != k], y[fold != k])
        hgb[fold == k] = m.predict_proba(X[fold == k])[:, 1]
    P = {c: preds(rd, c, range(5)) for c in ("full", "nocontext", "nodetail")}
    get = lambda c: np.array([P[c].get(r["id"], np.nan) for r in rows])
    S = {"det": np.array([r["score"] for r in rows]), "z": np.array([r["z"] for r in rows]), "HGB": hgb, "VLM": get("full")}
    nc, nd = get("nocontext"), get("nodetail")
    npx = np.array([r["npix_eval"] for r in rows])
    data = np.array([r["data"] for r in rows])
    cl = np.array([cluster(r) for r in rows])
    rng = np.random.default_rng(0)
    L = [f"Far VLM v2 ({a.model}) cross-fitted, out-of-video predictions for {np.sum(~np.isnan(S['VLM']))} / {len(rows)} rows", ""]

    for ds in ("ir1000", "moredb", "both"):
        base = ~np.isnan(S["VLM"]) & ((data == ds) if ds != "both" else True)
        L.append(f"== {ds}: AUC by target pixels ==")
        L.append(f"{'pixels':10s} {'n':>5s} {'pos':>4s} " + " ".join(f"{k:>7s}" for k in S) + "   VLM-HGB [95% CI]      VLM-det [95% CI]")
        for lo, hi, name in BINS:
            sel = base & (npx >= lo) & (npx <= hi)
            if y[sel].sum() < 5 or (~y[sel]).sum() < 5:
                L.append(f"{name:10s} {sel.sum():5d} {y[sel].sum():4d}   (too few)")
                continue
            ii = np.nonzero(sel)[0]
            au = {k: roc_auc_score(y[ii], v[ii]) for k, v in S.items()}
            c1 = boot_ci(y[ii], [S["VLM"][ii], S["HGB"][ii]], cl[ii], rng)
            c2 = boot_ci(y[ii], [S["VLM"][ii], S["det"][ii]], cl[ii], rng)
            L.append(f"{name:10s} {len(ii):5d} {y[ii].sum():4d} " + " ".join(f"{au[k]:7.3f}" for k in S)
                     + f"   {au['VLM'] - au['HGB']:+.3f} [{c1[0]:+.3f},{c1[1]:+.3f}]   {au['VLM'] - au['det']:+.3f} [{c2[0]:+.3f},{c2[1]:+.3f}]")
        L.append("")

    L.append("== reliance inside the VLM: AUC drop when an image is blanked (ablation rows, both datasets) ==")
    L.append(f"{'pixels':10s} {'n':>5s} {'pos':>4s} {'full':>6s} {'-ctx':>6s} {'-det':>6s}   ctx reliance [CI]       target reliance [CI]")
    base = ~np.isnan(nc) & ~np.isnan(nd) & ~np.isnan(S["VLM"])
    for lo, hi, name in BINS[:3] + [(0, 30, "<=30 px")]:
        ii = np.nonzero(base & (npx >= lo) & (npx <= hi))[0]
        if y[ii].sum() < 5 or (~y[ii]).sum() < 5:
            continue
        f, c, d = (roc_auc_score(y[ii], v[ii]) for v in (S["VLM"], nc, nd))
        ci_c = boot_ci(y[ii], [S["VLM"][ii], nc[ii]], cl[ii], rng)
        ci_d = boot_ci(y[ii], [S["VLM"][ii], nd[ii]], cl[ii], rng)
        L.append(f"{name:10s} {len(ii):5d} {y[ii].sum():4d} {f:6.3f} {c:6.3f} {d:6.3f}   {f - c:+.3f} [{ci_c[0]:+.3f},{ci_c[1]:+.3f}]"
                 f"   {f - d:+.3f} [{ci_d[0]:+.3f},{ci_d[1]:+.3f}]")
    L.append("")

    X6 = {c: get(c) if c in P else np.array([preds(rd, c, range(5)).get(r["id"], np.nan) for r in rows])
          for c in ("full", "nocontext", "nodetail", "notext", "notext_nocontext", "notext_nodetail")}
    L.append("== image-only reliance (no evidence text): target-only vs context-only, per dataset and pixel bin ==")
    L.append(f"{'data':7s} {'pixels':9s} {'n':>5s} {'pos':>4s} " + " ".join(f"{c[:14]:>14s}" for c in X6)
             + "   target-only - context-only [95% CI]")
    for ds in ("moredb", "ir1000", "both"):
        for lo, hi, name in [(0, 12, "<=12 px"), (13, 30, "13-30 px"), (31, 10 ** 9, ">30 px")]:
            ok = np.all([~np.isnan(v) for v in X6.values()], axis=0) & (npx >= lo) & (npx <= hi)
            if ds != "both":
                ok &= data == ds
            ii = np.nonzero(ok)[0]
            if y[ii].sum() < 5 or (~y[ii]).sum() < 5:
                continue
            au = {c: roc_auc_score(y[ii], v[ii]) for c, v in X6.items()}
            ci = boot_ci(y[ii], [X6["notext_nocontext"][ii], X6["notext_nodetail"][ii]], cl[ii], rng)
            L.append(f"{ds:7s} {name:9s} {len(ii):5d} {y[ii].sum():4d} " + " ".join(f"{au[c]:14.3f}" for c in X6)
                     + f"   {au['notext_nocontext'] - au['notext_nodetail']:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]")
    L.append("")

    md = ~np.isnan(S["VLM"]) & (data == "moredb")
    cls = np.array([r.get("cls", "") for r in rows])
    L.append("== moreDB: vessel vs each clutter type (cross-fitted) ==")
    L.append(f"{'negatives':14s} {'neg':>4s} " + " ".join(f"{k:>7s}" for k in S) + "   VLM-HGB [95% CI]")
    for c in ("sea_clutter", "sky_clutter", "land_clutter", "other_object"):
        ii = np.nonzero(md & (y | (cls == c)))[0]
        au = {k: roc_auc_score(y[ii], v[ii]) for k, v in S.items()}
        ci = boot_ci(y[ii], [S["VLM"][ii], S["HGB"][ii]], cl[ii], rng)
        L.append(f"{c:14s} {(md & (cls == c)).sum():4d} " + " ".join(f"{au[k]:7.3f}" for k in S)
                 + f"   {au['VLM'] - au['HGB']:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]")
    L.append("")

    E = preds(rd, "full", [-1])
    if E:
        ir = data == "ir1000"
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20, random_state=0).fit(X[ir], y[ir])
        he = m.predict_proba(X)[:, 1]
        ve = np.array([E.get(r["id"], np.nan) for r in rows])
        L.append("== external: trained on IR1000 only, tested on IR_moreDB ==")
        L.append(f"{'pixels':10s} {'n':>5s} {'pos':>4s} {'det':>7s} {'HGB':>7s} {'VLM':>7s}   VLM-HGB [95% CI]")
        for lo, hi, name in BINS:
            ii = np.nonzero(md & ~np.isnan(ve) & (npx >= lo) & (npx <= hi))[0]
            if y[ii].sum() < 5 or (~y[ii]).sum() < 5:
                continue
            au = [roc_auc_score(y[ii], v[ii]) for v in (S["det"], he, ve)]
            ci = boot_ci(y[ii], [ve[ii], he[ii]], cl[ii], rng)
            L.append(f"{name:10s} {len(ii):5d} {y[ii].sum():4d} " + " ".join(f"{v:7.3f}" for v in au)
                     + f"   {au[2] - au[1]:+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}]")
        for c in ("sea_clutter", "sky_clutter", "land_clutter", "other_object"):
            ii = np.nonzero(md & ~np.isnan(ve) & (y | (cls == c)))[0]
            L.append(f"  vs {c:14s} HGB {roc_auc_score(y[ii], he[ii]):.3f}  VLM {roc_auc_score(y[ii], ve[ii]):.3f}")
    txt = "\n".join(L)
    print(txt)
    open(f"{rd}/eval.txt", "w").write(txt + "\n")


if __name__ == "__main__":
    main()
