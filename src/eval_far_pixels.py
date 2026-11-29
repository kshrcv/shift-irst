"""
VLM vs evidence classifier vs detector by TARGET PIXEL COUNT (2026-11-07).

Pool: far verifier candidates (far_pool.py): det 0.1-0.42 + residual peaks with
the geometry prefilter. Fragment policy: a positive must overlap its vessel's GT box with IoU >= 0.3
(smaller hits on a vessel = fragments, dropped). Pixel bin = the VESSEL's
signal pixels (GT box) for positives, the candidate's own for negatives.
Signal pixels: pixels in the box whose
row-detrended residual exceeds 3 sigma in the target polarity
(pilot_reliance.signal_pixels logic).
  IR1000  AUC per pixel bin on irtest + irtrain/val (the VLM never saw them),
          bootstrap by source video for VLM - HGB.
  videos  the user-verified receding target only (other objects unlabelled):
          detection rate per pixel bin at the threshold that gives a fixed
          false-positive rate on the fully labelled IR1000 negatives.

  python eval_far_pixels.py     -> results/far_inputs/eval_far_pixels.txt
"""
import glob
import json
import os

import cv2
import numpy as np
from scipy.ndimage import median_filter
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from eval_far import feats
from render_context_inputs import IMG_DIR
from video_far_recall import clipped_std

BINS = [(0, 4, "<=4 px"), (5, 12, "5-12 px"), (13, 30, "13-30 px"), (31, 10 ** 9, ">30 px")]
CACHE = "results/far_inputs/signal_pixels_v2.json"


def npix(g, b):
    H, W = g.shape
    x1, y1, x2, y2 = [int(round(v)) for v in b]
    x1, y1 = min(max(0, x1), W - 1), min(max(0, y1), H - 1)
    x2, y2 = min(max(x2, x1 + 1), W), min(max(y2, y1 + 1), H)
    w = x2 - x1
    Y1, Y2 = max(0, y1 - 12), min(H, y2 + 12)
    X1, X2 = max(0, x1 - 4 * w - 20), min(W, x2 + 4 * w + 20)
    sub = g[Y1:Y2, X1:X2]
    res = sub - median_filter(sub, size=(1, max(41, 4 * w) | 1), mode="reflect")
    s = clipped_std(res)
    inner = res[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1]
    pol = 1.0 if inner.max() >= -inner.min() else -1.0
    return int((pol * inner > 3 * s).sum())


def pixels(rows, boxes=None):
    boxes = boxes or [r["box"] for r in rows]
    C = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    key = lambda r, b: r["file"] + "|" + "_".join(f"{v:.1f}" for v in b)
    by = {}
    for r, b in zip(rows, boxes):
        if key(r, b) not in C:
            by.setdefault(r["file"], []).append((r, b))
    for f, rbs in by.items():
        g = cv2.imread(f if "/" in f else f"{IMG_DIR}/{f}", cv2.IMREAD_GRAYSCALE).astype(np.float32)
        for r, b in rbs:
            C[key(r, b)] = npix(g, b)
    if by:
        json.dump(C, open(CACHE, "w"))
    return np.array([C[key(r, b)] for r, b in zip(rows, boxes)])


def clean(rows, gtbox):
    """fragment policy: a positive must cover the vessel (IoU >= 0.3 with its GT box); smaller hits on a vessel
    are fragments -> dropped. The pixel bin is the VESSEL's signal pixel count (GT box), negatives keep their
    own. Returns rows, pixel-box per row."""
    out, pbox = [], []
    for r in rows:
        if r["label"]:
            g = gtbox(r)
            b = r["box"]
            inter = max(0, min(b[2], g[2]) - max(b[0], g[0])) * max(0, min(b[3], g[3]) - max(b[1], g[1]))
            iou = inter / ((b[2] - b[0]) * (b[3] - b[1]) + (g[2] - g[0]) * (g[3] - g[1]) - inter)
            if iou < 0.3:
                continue
            out.append(r)
            pbox.append(g)
        else:
            out.append(r)
            pbox.append(r["box"])
    return out, pbox


def vlm_scores(rows, tag="full"):
    acc = {}
    for f in glob.glob(f"results/far_vlm/{tag}_seed*_*.jsonl"):
        for l in open(f):
            q = json.loads(l)
            acc.setdefault(q["id"], []).append(q["p_vessel"])
    return np.array([np.mean(acc[r["id"]]) if r["id"] in acc else np.nan for r in rows])


def main():
    load = lambda p: [json.loads(l) for l in open(f"results/far_inputs/{p}_manifest.jsonl")]
    tr_all, te, vd = load("irtrain"), load("irtest"), load("video")
    tr = [r for r in tr_all if r["split"] == "train"]
    ev = [r for r in tr_all if r["split"] == "val"] + te           # never seen by the VLM
    hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20, random_state=0)
    hgb.fit(np.array([feats(r) for r in tr], float), np.array([r["label"] for r in tr]))
    q = {json.loads(l)["file"].rsplit(".", 1)[0]: json.loads(l)["video"] for l in open("gt/ir1000_queue.jsonl")}

    def score_all(rows):
        return {"det": np.array([r["score"] for r in rows]), "z": np.array([r["z"] for r in rows]),
                "HGB evidence": hgb.predict_proba(np.array([feats(r) for r in rows], float))[:, 1],
                "VLM": vlm_scores(rows)}

    from analyze_1248_pipeline_all import load_gt
    from far_pool import inside
    GT = {**load_gt("train"), **load_gt("val"), **load_gt("test")}
    ev, pb = clean(ev, lambda r: next(g for g in GT[r["file"].rsplit(".", 1)[0]] if inside(r["box"], g)))
    S, y, n = score_all(ev), np.array([r["label"] for r in ev]), pixels(ev, pb)
    src = np.array([r["src"] for r in ev])
    vid = np.array([q[r["file"].rsplit(".", 1)[0]] for r in ev])
    ok = ~np.isnan(S["VLM"])
    L = [f"IR1000 eval (irtrain/val + irtest): {ok.sum()} candidates with VLM scores, {y[ok].sum()} vessels", ""]
    L.append(f"{'pixels':10s} {'n':>5s} {'pos':>4s} {'res%':>5s} " + " ".join(f"{k:>13s}" for k in S)
             + "   VLM - HGB [95% CI, video bootstrap]")
    rng = np.random.default_rng(0)
    for lo, hi, name in BINS + [(0, 10 ** 9, "all")]:
        sel = ok & (n >= lo) & (n <= hi)
        if y[sel].sum() < 3 or (~y[sel]).sum() < 3:
            L.append(f"{name:10s} {sel.sum():5d} {y[sel].sum():4d}   (too few)")
            continue
        a = {k: roc_auc_score(y[sel], v[sel]) for k, v in S.items()}
        uv = np.unique(vid[sel])
        idx = {u: np.nonzero(sel & (vid == u))[0] for u in uv}
        d = []
        for _ in range(1000):
            ii = np.concatenate([idx[u] for u in rng.choice(uv, len(uv))])
            if 0 < y[ii].sum() < len(ii):
                d.append(roc_auc_score(y[ii], S["VLM"][ii]) - roc_auc_score(y[ii], S["HGB evidence"][ii]))
        L.append(f"{name:10s} {sel.sum():5d} {y[sel].sum():4d} {100 * np.mean(src[sel] == 'res'):5.0f} "
                 + " ".join(f"{a[k]:13.3f}" for k in S)
                 + f"   {a['VLM'] - a['HGB evidence']:+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]")

    # videos: target detection rate at a fixed FPR on the IR1000 negatives (per scorer, all pixel bins pooled)
    VG = {}
    for c in {r["case"] for r in vd}:
        for l in open(f"gt/video_gt_{c}.jsonl"):
            g = json.loads(l)
            VG[(c, g["idx"])] = g["box"]
    vd, pbv = clean(vd, lambda r: VG[(r["case"], r["idx"])])
    Sv, yv, nv = score_all(vd), np.array([r["label"] for r in vd]), pixels(vd, pbv)
    case = np.array([r["case"] for r in vd])
    L += ["", "Videos: user-verified target candidates; detection rate at the threshold giving FPR f on the IR1000 "
          "eval negatives (other video objects are unlabelled and not used)"]
    for fpr in (0.01, 0.05):
        L.append(f"\n  FPR {fpr}")
        L.append(f"  {'pixels':10s} {'targets':>7s} " + " ".join(f"{k:>13s}" for k in S))
        th = {k: np.nanpercentile(v[ok & ~y], 100 * (1 - fpr)) for k, v in S.items()}
        for lo, hi, name in BINS + [(0, 10 ** 9, "all")]:
            sel = yv & (nv >= lo) & (nv <= hi) & ~np.isnan(Sv["VLM"])
            if sel.sum() < 5:
                continue
            L.append(f"  {name:10s} {sel.sum():7d} " + " ".join(f"{np.mean(v[sel] >= th[k]):13.2f}" for k, v in Sv.items())
                     + "   (" + ", ".join(f"{c[:5]} {(sel & (case == c)).sum()}" for c in np.unique(case[sel])) + ")")
    txt = "\n".join(L)
    print(txt)
    open("results/far_inputs/eval_far_pixels.txt", "w").write(txt + "\n")


if __name__ == "__main__":
    main()
