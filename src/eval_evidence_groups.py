"""
Which evidence does the far VLM v2 rely on, by target pixel count (2026-11-07)?
Evidence-group ablations (finetune_far_vlm_cv.py predict_textsplit; images kept):
  T target measurements (px size, contrast, residual z, signal pixels)
  C scene-context measurements (horizon geometry -> range/height/length, horizon background, relations)
  D detector score
Reliance on a group = AUC(ev_all) - AUC(without the group); "only" conditions keep
one group. Cluster bootstrap (IR1000 video; moreDB video x 60 s) for the drops and
for drop(C) - drop(T).
  cross-fit  folds 0-4 (out-of-video), IR1000 / moreDB / both
  external   fold -1 (IR1000-only model) on moreDB

  python eval_evidence_groups.py   -> results/far_vlm_cv/eval_evidence_groups.txt
"""
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from eval_far_cv import cluster, preds

CONDS = ["ev_all", "ev_noT", "ev_noC", "ev_noD", "ev_onlyT", "ev_onlyC", "notext"]
BINS = [(0, 4, "<=4 px"), (5, 12, "5-12 px"), (0, 12, "<=12 px"), (13, 30, "13-30 px"), (31, 10 ** 9, ">30 px")]


def table(rows, P, sets, L, rng):
    y = np.array([r["label"] for r in rows])
    npx = np.array([r["npix_eval"] for r in rows])
    data = np.array([r["data"] for r in rows])
    cl = np.array([cluster(r) for r in rows])
    S = {c: np.array([P[c].get(r["id"], np.nan) for r in rows]) for c in CONDS}
    have = np.all([~np.isnan(v) for v in S.values()], axis=0)
    L.append(f"{'data':7s} {'pixels':9s} {'n':>5s} {'pos':>4s} {'all':>6s} | drop: {'-T':>7s} {'-C':>7s} {'-D':>7s} {'-text':>7s}"
             f" | only: {'T':>6s} {'C':>6s} |  drop(C) [CI]           drop(T) [CI]           drop(C)-drop(T) [CI]")
    for ds in sets:
        for lo, hi, name in BINS:
            sel = have & (npx >= lo) & (npx <= hi) & ((data == ds) if ds != "both" else True)
            ii = np.nonzero(sel)[0]
            if y[ii].sum() < 5 or (~y[ii]).sum() < 5:
                continue
            a = {c: roc_auc_score(y[ii], S[c][ii]) for c in CONDS}
            u = np.unique(cl[ii])
            idx = {c: ii[cl[ii] == c] for c in u}
            B = []
            for _ in range(1000):
                jj = np.concatenate([idx[c] for c in rng.choice(u, len(u))])
                if 0 < y[jj].sum() < len(jj):
                    b = {c: roc_auc_score(y[jj], S[c][jj]) for c in ("ev_all", "ev_noT", "ev_noC")}
                    B.append((b["ev_all"] - b["ev_noC"], b["ev_all"] - b["ev_noT"],
                              (b["ev_all"] - b["ev_noC"]) - (b["ev_all"] - b["ev_noT"])))
            B = np.array(B)
            ci = lambda k: f"[{np.percentile(B[:, k], 2.5):+.3f},{np.percentile(B[:, k], 97.5):+.3f}]"
            dC, dT = a["ev_all"] - a["ev_noC"], a["ev_all"] - a["ev_noT"]
            L.append(f"{ds:7s} {name:9s} {len(ii):5d} {y[ii].sum():4d} {a['ev_all']:6.3f} |       {dT:+7.3f} {dC:+7.3f} "
                     f"{a['ev_all'] - a['ev_noD']:+7.3f} {a['ev_all'] - a['notext']:+7.3f} |       {a['ev_onlyT']:6.3f} "
                     f"{a['ev_onlyC']:6.3f} |  {dC:+.3f} {ci(0)}   {dT:+.3f} {ci(1)}   {dC - dT:+.3f} {ci(2)}")
    L.append("")


CCONDS = ["ev_all", "ev_noG", "ev_noB", "ev_noR", "ev_onlyG", "ev_onlyB", "ev_onlyR", "ev_onlyC"]


def ctx_table(rows, P, sets, L, rng):
    """which scene-context item: G geometry, B horizon background, R relations; drop vs ev_all with CIs."""
    y = np.array([r["label"] for r in rows])
    npx = np.array([r["npix_eval"] for r in rows])
    data = np.array([r["data"] for r in rows])
    cl = np.array([cluster(r) for r in rows])
    S = {c: np.array([P[c].get(r["id"], np.nan) for r in rows]) for c in CCONDS}
    have = np.all([~np.isnan(v) for v in S.values()], axis=0)
    L.append(f"{'data':7s} {'pixels':9s} {'n':>5s} {'pos':>4s} {'all':>6s} |  drop -G [CI]            drop -B [CI]            "
             f"drop -R [CI]           | only: {'G':>6s} {'B':>6s} {'R':>6s} {'C':>6s}")
    for ds in sets:
        for lo, hi, name in BINS:
            ii = np.nonzero(have & (npx >= lo) & (npx <= hi) & ((data == ds) if ds != "both" else True))[0]
            if y[ii].sum() < 5 or (~y[ii]).sum() < 5:
                continue
            a = {c: roc_auc_score(y[ii], S[c][ii]) for c in CCONDS}
            u = np.unique(cl[ii])
            idx = {c: ii[cl[ii] == c] for c in u}
            B = []
            for _ in range(1000):
                jj = np.concatenate([idx[c] for c in rng.choice(u, len(u))])
                if 0 < y[jj].sum() < len(jj):
                    b0 = roc_auc_score(y[jj], S["ev_all"][jj])
                    B.append([b0 - roc_auc_score(y[jj], S[c][jj]) for c in ("ev_noG", "ev_noB", "ev_noR")])
            B = np.array(B)
            cells = []
            for k, c in enumerate(("ev_noG", "ev_noB", "ev_noR")):
                cells.append(f"{a['ev_all'] - a[c]:+.3f} [{np.percentile(B[:, k], 2.5):+.3f},{np.percentile(B[:, k], 97.5):+.3f}]")
            L.append(f"{ds:7s} {name:9s} {len(ii):5d} {y[ii].sum():4d} {a['ev_all']:6.3f} |  " + "   ".join(cells)
                     + f"  |       {a['ev_onlyG']:6.3f} {a['ev_onlyB']:6.3f} {a['ev_onlyR']:6.3f} {a['ev_onlyC']:6.3f}")
    L.append("")


def main():
    rows = [json.loads(l) for l in open("results/far_inputs/cv_manifest.jsonl")]
    rng = np.random.default_rng(0)
    L = ["Evidence-group reliance of the far VLM v2 (8B). T = target measurements, C = scene-context measurements, "
         "D = detector score; images kept in every condition.", "", "== cross-fitted (out-of-video) =="]
    table(rows, {c: preds("results/far_vlm_cv", c, range(5)) for c in CONDS}, ("moredb", "ir1000", "both"), L, rng)
    L.append("== external: IR1000-only model on IR_moreDB ==")
    table(rows, {c: preds("results/far_vlm_cv", c, [-1]) for c in CONDS}, ("moredb",), L, rng)
    L += ["== scene-context items (G geometry, B horizon background, R relations): cross-fitted =="]
    ctx_table(rows, {c: preds("results/far_vlm_cv", c, range(5)) for c in CCONDS}, ("moredb",), L, rng)
    L.append("== scene-context items: external (IR1000-only model on IR_moreDB) ==")
    ctx_table(rows, {c: preds("results/far_vlm_cv", c, [-1]) for c in CCONDS}, ("moredb",), L, rng)
    txt = "\n".join(L)
    print(txt)
    open("results/far_vlm_cv/eval_evidence_groups.txt", "w").write(txt + "\n")


if __name__ == "__main__":
    main()
