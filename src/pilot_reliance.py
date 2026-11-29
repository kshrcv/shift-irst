"""
Pilot (2026-11-07): does the decision rely less on the target itself and more
on context as range grows?  IR1000, all candidates (not only tier B).

Pool per image: RT-DETR-x candidates >= 0.1 (trainval: video-grouped OOF
detector; test: production detector) + residual peaks z >= 5 in the horizon
band not inside any of them (video_far_recall.residual_cands).
Labels: pos = centre inside a GT box (one per GT: highest det score, else highest
z; other hits on the same GT = ignore); neg = overlaps no GT (+2 px);
otherwise ignore.
Features: thermal_signature.process (AGC-invariant).  Groups
  T  target appearance   lc_*, psf_*, vp_*, fq_*, ph_mirror_corr
  C  scene context       cx_* (sea clutter, wave rows, sea-sky, horizon band,
                         dy, containment, neighbours), ph_log_range,
                         ph_n_refs, ph_log_range_vs_refs
  S  size/contrast at range  ph_height_m, ph_length_m, ph_rel_contrast,
                         ph_log_rel_contrast
HGB on trainval, evaluated on test per range bin; Shapley decomposition of
(AUC - 0.5) over {T, C, S} from the 7 subset models; image-bootstrap CIs.

  python pilot_reliance.py build --pool trainval|test   -> results/pilot_reliance/<pool>.jsonl
  python pilot_reliance.py eval [--subset all|hard]       -> results/pilot_reliance/eval_<subset>.txt
"""
import argparse
import itertools
import json
import math
import os
from multiprocessing import Pool

import cv2
import numpy as np

from analyze_1248_pipeline_all import load_candidates, load_gt
from far_pool import inside, overlap
from render_context_inputs import IMG_DIR
from render_tierb_inputs import ACCEPT
from render_tierb_inputs_v2 import load_horizons, measure
from thermal_signature import process
from video_far_recall import residual_cands

OUT = "results/pilot_reliance"


def build_job(args):
    stem, split, hz, dets, gts = args
    g = cv2.imread(f"{IMG_DIR}/{stem}.png", cv2.IMREAD_GRAYSCALE)
    dets = [(b, s) for b, s in dets if s >= 0.1]
    cands = [(b, s, 0.0, "det") for b, s in dets]
    for rb, z in residual_cands(g, hz, 5.0):
        if not any(inside(rb, b, 2) for b, _ in dets):
            cands.append((rb, 0.0, z, "res"))
    best = {}
    for i, (b, s, z, src) in enumerate(cands):
        for j, gt in enumerate(gts):
            if inside(b, gt):
                if j not in best or (s, z) > (cands[best[j]][1], cands[best[j]][2]):
                    best[j] = i
    pos = set(best.values())
    acc = [b for b, s in dets if s >= ACCEPT]
    rows = []
    for i, (b, s, z, src) in enumerate(cands):
        if i in pos:
            lab = True
        elif not any(overlap(b, gt) for gt in gts):
            lab = False
        else:
            continue
        others = [o for o in acc if o != b]
        m = measure(g, b, hz, others, s)
        rows.append({"id": f"{stem}_{int(b[0])}_{int(b[1])}_{int(b[2])}_{int(b[3])}_{src}", "file": stem + ".png",
                     "split": split, "box": b, "score": s, "z": z, "src": src, "label": lab, "hz": list(hz), "meas": m})
    if not rows:
        return []
    try:
        out = process((stem, rows, acc))
    except (ValueError, IndexError):  # a degenerate box (empty slice in thermal_signature.context): drop it
        keep = []
        for r in rows:
            try:
                process((stem, [r], acc))
                keep.append(r)
            except (ValueError, IndexError):
                pass
        rows = keep
        out = process((stem, rows, acc)) if rows else []
    for o, r in zip(out, rows):
        o |= {"src": r["src"], "z": r["z"], "dy": r["meas"]["dy"], "range_m": r["meas"].get("range_m")}
    return out


def build(pool):
    HZ = load_horizons()
    if pool == "trainval":
        gva = load_gt("val")
        gt = {**load_gt("train"), **gva}
        cand = load_candidates("results/trainval_candidates_rtdetrx_oof.jsonl")
        split = lambda s: "val" if s in gva else "train"
    else:
        gt = load_gt("test")
        cand = load_candidates("ir_detector/results/test_candidates_rtdetrx_raw.jsonl")
        split = lambda s: "test"
    jobs = [(s, split(s), HZ[s], cand.get(s, []), gt[s]) for s in sorted(gt)]
    os.makedirs(OUT, exist_ok=True)
    with Pool(24) as p:
        res = [r for rs in p.imap_unordered(build_job, jobs, chunksize=4) for r in rs]
    res.sort(key=lambda r: r["id"])
    with open(f"{OUT}/{pool}.jsonl", "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    print(f"{pool}: {len(res)} candidates, {sum(r['label'] for r in res)} pos "
          f"(det {sum(r['src'] == 'det' for r in res)}, res {sum(r['src'] == 'res' for r in res)})")


GROUPS = {"T": ("lc_", "psf_", "vp_", "fq_", "ph_mirror_corr"),
          "C": ("cx_", "ph_log_range", "ph_n_refs", "ph_log_range_vs_refs"),
          "S": ("ph_height_m", "ph_length_m", "ph_rel_contrast", "ph_log_rel_contrast")}


def group_of(k):
    for gname, pre in GROUPS.items():
        if any(k == p or (p.endswith("_") and k.startswith(p)) for p in pre):
            return gname
    raise KeyError(k)


def range_bin(r):
    dy = r["dy"]
    if dy < -1.5:
        return "sky (above hz)"
    if dy <= 1.5:
        return "on horizon"
    R = r["range_m"]
    for lo, hi, name in ((0, 500, "<0.5 km"), (500, 1000, "0.5-1 km"), (1000, 1500, "1-1.5 km"), (1500, 1e9, ">=1.5 km")):
        if lo <= R < hi:
            return name


BINS = ["<0.5 km", "0.5-1 km", "1-1.5 km", ">=1.5 km", "on horizon", "sky (above hz)"]
PIX_BINS = ["<=4 px", "5-12 px", "13-30 px", "31-80 px", ">80 px"]


def signal_pixels(rows):
    """target pixel count: pixels inside the candidate box whose row-detrended residual (1 x max(41, 4w) running
    median, sigma-clipped std of the surrounding strip) exceeds 3 sigma in the target polarity."""
    import cv2
    from scipy.ndimage import median_filter
    from video_far_recall import clipped_std
    out = {}
    by = {}
    for r in rows:
        by.setdefault(r["file"], []).append(r)
    for f, rs in by.items():
        g = cv2.imread(f"{IMG_DIR}/{f}", cv2.IMREAD_GRAYSCALE).astype(np.float32)
        H, W = g.shape
        for r in rs:
            x1, y1, x2, y2 = map(int, r["id"].rsplit("_", 5)[1:5])
            x1, y1 = min(max(0, x1), W - 1), min(max(0, y1), H - 1)
            x2, y2 = min(max(x2, x1 + 1), W), min(max(y2, y1 + 1), H)
            w = max(1, x2 - x1)
            Y1, Y2 = max(0, y1 - 12), min(H, y2 + 12)
            X1, X2 = max(0, x1 - 4 * w - 20), min(W, x2 + 4 * w + 20)
            sub = g[Y1:Y2, X1:X2]
            res = sub - median_filter(sub, size=(1, max(41, 4 * w) | 1), mode="reflect")
            s = clipped_std(res)
            inner = res[y1 - Y1:max(y2 - Y1, y1 - Y1 + 1), x1 - X1:max(x2 - X1, x1 - X1 + 1)]
            pol = 1.0 if inner.max() >= -inner.min() else -1.0
            out[r["id"]] = int((pol * inner > 3 * s).sum())
    return out


def pix_bin(n):
    for hi, name in ((4, "<=4 px"), (12, "5-12 px"), (30, "13-30 px"), (80, "31-80 px")):
        if n <= hi:
            return name
    return ">80 px"


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


def hard(r):
    """decision-relevant candidates: detector-uncertain (0.1 <= det < 0.42) or residual peaks passing the
    far_pool geometry prefilter (sea side of the horizon, dy <= 30, area < 600, 2-150 m long at range)."""
    if r["src"] == "det":
        return r["score"] < ACCEPT
    x1, y1, x2, y2 = map(int, r["id"].rsplit("_", 5)[1:5])
    dy = r["dy"]
    if dy < -1.5 or dy > 30 or (x2 - x1) * (y2 - y1) >= 600:
        return False
    if dy > 1.5:
        from render_tierb_inputs import IFOV, range_m
        return 2.0 <= (x2 - x1) * IFOV * range_m(dy) <= 150.0
    return True


def evaluate(subset, pooled_cv=False, binning="range"):
    from sklearn.ensemble import HistGradientBoostingClassifier
    tr = [json.loads(l) for l in open(f"{OUT}/trainval.jsonl")]
    te = [json.loads(l) for l in open(f"{OUT}/test.jsonl")]
    if subset == "hard":
        tr, te = [r for r in tr if hard(r)], [r for r in te if hard(r)]
    cv = pooled_cv
    if cv:      # pool trainval + test, out-of-fold by video (GroupKFold 5), bootstrap by video
        te = tr + te
    keys = sorted(tr[0]["f"])
    gk = {g: [i for i, k in enumerate(keys) if group_of(k) == g] for g in GROUPS}
    X = lambda rows: np.array([[r["f"][k] for k in keys] for r in rows], float)
    Xtr, Xte = X(tr), X(te)
    ytr, yte = np.array([r["label"] for r in tr]), np.array([r["label"] for r in te])
    if binning == "range":
        bins_te = np.array([range_bin(r) for r in te])
        bin_names = BINS
    else:
        cache = f"{OUT}/signal_pixels.json"
        npx = json.load(open(cache)) if os.path.exists(cache) else {}
        miss = [r for r in te if r["id"] not in npx]
        if miss:
            npx |= signal_pixels(miss)
            json.dump(npx, open(cache, "w"))
        bins_te = np.array([pix_bin(npx[r["id"]]) for r in te])
        bin_names = PIX_BINS
    preds = {}
    names = list(GROUPS)
    subsets = [c for n in range(1, 4) for c in itertools.combinations(names, n)]
    q = {json.loads(l)["file"].rsplit(".", 1)[0]: json.loads(l)["video"] for l in open("gt/ir1000_queue.jsonl")}
    vid = np.array([q[r["file"][:-4]] for r in te])
    imgs = vid                                    # bootstrap unit = video
    for sub in subsets:
        cols = sorted(i for g in sub for i in gk[g])
        mk = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20, random_state=0)
        if cv:
            from sklearn.model_selection import GroupKFold
            p = np.zeros(len(te))
            for a_, b_ in GroupKFold(5).split(Xte, yte, vid):
                p[b_] = mk().fit(Xte[a_][:, cols], yte[a_]).predict_proba(Xte[b_][:, cols])[:, 1]
            preds[sub] = p
        else:
            preds[sub] = mk().fit(Xtr[:, cols], ytr).predict_proba(Xte[:, cols])[:, 1]
    preds["det"] = np.array([r["score"] for r in te])
    # range-bin specific evaluation with image bootstrap
    rng = np.random.default_rng(0)
    uimg = np.unique(imgs)
    idx_of = {u: np.nonzero(imgs == u)[0] for u in uimg}
    L = [f"train {len(tr)} ({ytr.sum()} pos)  test {len(te)} ({yte.sum()} pos)",
         "features per group: " + ", ".join(f"{g} {len(v)}" for g, v in gk.items()), ""]

    def shap(a):  # a: dict subset -> AUC ; value v(S) = AUC - 0.5, v(empty) = 0
        v = lambda s: 0.0 if not s else a[tuple(sorted(s, key=names.index))] - 0.5
        phi = {}
        for g in names:
            others = [o for o in names if o != g]
            tot = 0.0
            for n in range(3):
                for c in itertools.combinations(others, n):
                    w = math.factorial(n) * math.factorial(2 - n) / math.factorial(3)
                    tot += w * (v(set(c) | {g}) - v(set(c)))
            phi[g] = tot
        return phi

    def drop(a):   # leave-one-group-out AUC loss
        full = a[tuple(names)]
        return {g: full - a[tuple(o for o in names if o != g)] for g in names}

    hdr = f"{'bin':16s} {'n':>5s} {'pos':>4s} {'det':>6s} {'T':>6s} {'C':>6s} {'S':>6s} {'T+C+S':>6s}   " \
          f"{'share T':>16s} {'share C':>16s} {'share S':>16s}   LOGO drop T / C / S"
    L.append(hdr)
    for b in bin_names + ["all"]:
        sel = np.ones(len(te), bool) if b == "all" else bins_te == b
        if sel.sum() < 20 or yte[sel].sum() < 5 or (~yte[sel]).sum() < 5:
            L.append(f"{b:16s} {sel.sum():5d} {yte[sel].sum():4d}   (too few)")
            continue
        a = {s: auc(yte[sel], p[sel]) for s, p in preds.items()}
        ph = shap(a)
        tot = sum(ph.values())
        share = {g: ph[g] / tot for g in names}
        # bootstrap shares
        bs = {g: [] for g in names}
        imgs_b = np.unique(imgs[sel])
        for _ in range(300):
            pick = rng.choice(imgs_b, len(imgs_b))
            ii = np.concatenate([idx_of[u][sel[idx_of[u]]] for u in pick])
            yy = yte[ii]
            if yy.sum() < 2 or (~yy).sum() < 2:
                continue
            ab = {s: auc(yy, p[ii]) for s, p in preds.items() if s != "det"}
            pb = shap(ab)
            t = sum(pb.values())
            for g in names:
                bs[g].append(pb[g] / t)
        ci = {g: np.percentile(bs[g], [2.5, 97.5]) for g in names}
        L.append(f"{b:16s} {sel.sum():5d} {yte[sel].sum():4d} {a['det']:6.3f} {a[('T',)]:6.3f} {a[('C',)]:6.3f} "
                 f"{a[('S',)]:6.3f} {a[('T', 'C', 'S')]:6.3f}   "
                 + " ".join(f"{share[g]:5.2f} [{ci[g][0]:4.2f},{ci[g][1]:4.2f}]" for g in names)
                 + "   " + " / ".join(f"{v:+.3f}" for v in drop(a).values()))
    txt = "\n".join(L)
    print(txt)
    open(f"{OUT}/eval_{subset}{'_cv' if cv else ''}{'' if binning == 'range' else '_' + binning}.txt", "w").write(txt + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "eval"])
    ap.add_argument("--pool", choices=["trainval", "test"])
    ap.add_argument("--subset", choices=["all", "hard"], default="hard")
    ap.add_argument("--cv", action="store_true", help="pool trainval+test, out-of-fold by video")
    ap.add_argument("--bin", choices=["range", "pixels"], default="range")
    a = ap.parse_args()
    build(a.pool) if a.cmd == "build" else evaluate(a.subset, a.cv, a.bin)
