"""Pipeline-level evaluation (2026-11-15): detector + verifier as a whole system against detectors alone.

YU-IR1K test (complete box ground truth), frame level:
  output boxes = RT-DETR-x boxes with s >= tau_a, plus the far-band candidates (far_pool.candidates: proposals with
  s in [0.1, tau_a) and residual peaks, geometry-filtered) that the cross-fitted gated verifier accepts (p >= 0.5,
  no tuning). Candidates outside the far band are dropped, as in the design.
  Protocol (the candidate-labelling rule of far_pool.py): a GT vessel is detected when the centre of an output box lies
  inside it (+2 px); an output box is a false alarm when it overlaps no GT box (+2 px); boxes overlapping a GT box
  without detecting it (parts, duplicates) are neither. Pd = detected / GT; FA = false alarms per image;
  F1 = 2TP / (2TP + FP + FN).
  Detectors alone: RT-DETR-x, YOLOv11x and Cascade R-CNN (+NWD), each at its F1-optimal threshold on YU-IR1K val
  under the same protocol, and RT-DETR-x at the threshold that matches the pipeline's false alarms (on test, which
  favours the detector).
  95% CIs: bootstrap over videos (gt/ir1000_queue.jsonl).
YU-IRX (no complete ground truth): operating point p >= 0.5 on the 912 labelled candidates, against the detector score
at the same number of admitted false alarms.
  conda activate vlm_gpu; cd IRfoundation; python paper2/figures/pipeline_eval.py -> results/paper2/pipeline.txt
"""
import glob
import json
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.getcwd())
from analyze_1248_pipeline_all import load_candidates, load_gt  # noqa: E402
from far_pool import candidates, inside, overlap  # noqa: E402
from render_context_inputs import IMG_DIR  # noqa: E402
from render_tierb_inputs import ACCEPT  # noqa: E402
from render_tierb_inputs_v2 import load_horizons  # noqa: E402

TAU, PT = 65, 0.5
R = [json.loads(l) for l in open("results/far_inputs/cv_manifest.jsonl")]
M = {r["id"]: r for r in R}


def load(pats):
    P = {}
    for p in pats:
        for f in glob.glob(p):
            for l in open(f):
                o = json.loads(l); P[o["id"]] = o["p_vessel"]
    return P


D = "results/far_vlm_cv"
PF, PI = load([f"{D}/fold[0-4]_full.jsonl"]), load([f"{D}/fold[0-4]_notext.jsonl", f"{D}/fold[0-4]_notext_rest.jsonl"])
PG = {i: (PF[i] if M[i]["npix"] <= TAU else PI[i]) for i in M if i in PF and i in PI}


def count(gts, outs):
    """-> tp, fp, fn for one image"""
    det = [any(inside(b, g) for b in outs) for g in gts]
    fp = sum(not any(overlap(b, g) for g in gts) for b in outs)
    return sum(det), fp, len(gts) - sum(det)


# ---------------- YU-IR1K test
gt = load_gt("test"); HZ = load_horizons()
cand = {"rtdetrx": load_candidates("ir_detector/results/test_candidates_rtdetrx_raw.jsonl"),
        "yolo11x": load_candidates("ir_detector/results/test_candidates_yolo11x_raw.jsonl"),
        "cascade": load_candidates("ir_detector/results/test_candidates_v2.jsonl")}
vcand = {"rtdetrx": load_candidates("ir_detector/results/val_candidates_rtdetrx_raw.jsonl"),
         "yolo11x": load_candidates("ir_detector/results/val_candidates_yolo11x_raw.jsonl"),
         "cascade": load_candidates("ir_detector/results/val_candidates_v2.jsonl")}
gval = load_gt("val")
vid = {os.path.splitext(json.loads(l)["file"])[0]: json.loads(l)["video"] for l in open("gt/ir1000_queue.jsonl")}
stems = sorted(gt)


def far_job(s):
    g = cv2.imread(f"{IMG_DIR}/{s}.png", cv2.IMREAD_GRAYSCALE)
    cs, _ = candidates(g, HZ[s], cand["rtdetrx"].get(s, []))
    return s, [(b, f"{s}_{int(b[0])}_{int(b[1])}_{int(b[2])}_{int(b[3])}_{src}") for b, _, _, src in cs]


with Pool(16) as p:
    FAR = dict(p.map(far_job, stems))
miss = [rid for s in stems for _, rid in FAR[s] if rid not in M]          # 'ignore' candidates (overlap a GT box)
nolab = [rid for s in stems for _, rid in FAR[s] if rid in M and rid not in PG]


def per_image(sel):
    """sel(stem) -> output boxes; -> array [n_img, 3] of tp, fp, fn"""
    return np.array([count(gt[s], sel(s)) for s in stems])


def thr_sel(name, t, C=None):
    C = C or cand[name]
    return lambda s: [b for b, sc in C.get(s, []) if sc >= t]


def best_thr(name):
    ts = np.round(np.arange(0.05, 0.96, 0.01), 2)
    f1 = []
    for t in ts:
        tp = fp = fn = 0
        for s in gval:
            a, b, c = count(gval[s], [bb for bb, sc in vcand[name].get(s, []) if sc >= t]); tp += a; fp += b; fn += c
        f1.append(2 * tp / (2 * tp + fp + fn))
    return float(ts[int(np.argmax(f1))])


def pipe_sel(s):
    return [b for b, sc in cand["rtdetrx"].get(s, []) if sc >= ACCEPT] + \
           [b for b, rid in FAR[s] if PG.get(rid, 0.0) >= PT]


def metrics(A):
    tp, fp, fn = A.sum(0)
    return tp / (tp + fn), fp / len(A), 2 * tp / (2 * tp + fp + fn), int(tp), int(fp), int(fn)


V = np.array([vid[s] for s in stems]); UV = np.unique(V); vidx = {u: np.nonzero(V == u)[0] for u in UV}
rng = np.random.default_rng(0)
BS = [np.concatenate([vidx[u] for u in rng.choice(UV, len(UV))]) for _ in range(1000)]


def diff_ci(A, B):
    d = np.array([[a - b for a, b in zip(metrics(A[k])[:3], metrics(B[k])[:3])] for k in BS])
    return np.percentile(d, [2.5, 97.5], axis=0)


rows = {}
for nm, key in (("RT-DETR-x", "rtdetrx"), ("YOLOv11x", "yolo11x"), ("Cascade R-CNN", "cascade")):
    t = ACCEPT if key == "rtdetrx" else best_thr(key)
    rows[f"{nm} alone (t={t:.2f}, val F1-opt)"] = per_image(thr_sel(key, t))
rows["RT-DETR-x alone (t=0.10, all proposals)"] = per_image(thr_sel("rtdetrx", 0.10))
PIPE = per_image(pipe_sel)
fp_pipe = PIPE[:, 1].sum()
tm = max(t for t in np.round(np.arange(0.10, ACCEPT + 1e-9, 0.01), 2)
         if per_image(thr_sel("rtdetrx", t))[:, 1].sum() >= fp_pipe)
rows[f"RT-DETR-x alone (t={tm:.2f}, FA matched on test)"] = per_image(thr_sel("rtdetrx", tm))
rows[f"RT-DETR-x + verifier (cv gated, p>={PT})"] = PIPE

L = [f"Pipeline on YU-IR1K test: {len(stems)} images, {sum(len(v) for v in gt.values())} GT vessels, {len(UV)} videos.",
     f"far-band candidates: {sum(len(v) for v in FAR.values())} ({len(miss)} 'ignore' = overlap a GT box, irrelevant under the "
     f"protocol; {len(nolab)} without verifier score -> rejected).",
     "Pd = detected/GT; FA = false alarms per image; diff = pipeline - row, video-bootstrap 95% CI.", "",
     f"{'system':48s} {'Pd':>6s} {'FA/img':>7s} {'F1':>6s}  {'TP':>4s} {'FP':>4s} {'FN':>4s}   dPd [CI]           dFA [CI]            dF1 [CI]"]
for nm, A in rows.items():
    pd_, fa_, f1, tp, fp, fn = metrics(A)
    row = f"{nm:48s} {pd_:6.3f} {fa_:7.3f} {f1:6.3f}  {tp:4d} {fp:4d} {fn:4d}"
    if A is not PIPE:
        lo, hi = diff_ci(PIPE, A); m = [a - b for a, b in zip(metrics(PIPE)[:3], metrics(A)[:3])]
        row += "   " + "  ".join("%+.3f [%+.3f,%+.3f]" % (m[j], lo[j], hi[j]) for j in range(3))
    L.append(row)

# ---------------- YU-IRX operating point
md = [r for r in R if r["data"] == "moredb"]
y = np.array([r["label"] for r in md], bool)
pg = np.array([PG[r["id"]] for r in md]); sd = np.array([r["score"] for r in md], float)
acc = pg >= PT; fa_v, tp_v = int((acc & ~y).sum()), int((acc & y).sum())
order = np.argsort(-sd, kind="stable"); cum_fp = np.cumsum(~y[order]); cum_tp = np.cumsum(y[order])
k = int(np.searchsorted(cum_fp, fa_v, side="right"))           # detector-score ranking with <= fa_v false alarms
L += ["", f"YU-IRX (912 labelled candidates: {int(y.sum())} vessels, {int((~y).sum())} false alarms), no complete GT:",
      f"  verifier cv gated p>={PT}: accepts {tp_v} vessels ({tp_v / y.sum():.3f}) and {fa_v} false alarms ({fa_v / (~y).sum():.3f})",
      f"  detector score, same false alarms ({int(cum_fp[k - 1]) if k else 0}): {int(cum_tp[k - 1]) if k else 0} vessels"]
cl = np.array([f"{r['group']}_{int(r['t'] // 60)}" for r in md]); UC = np.unique(cl); cidx = {u: np.nonzero(cl == u)[0] for u in UC}


def gain(ix):
    yy, aa, ss = y[ix], acc[ix], sd[ix]
    f = int((aa & ~yy).sum()); o = np.argsort(-ss, kind="stable")
    kk = int(np.searchsorted(np.cumsum(~yy[o]), f, side="right"))
    return int((aa & yy).sum()) - (int(np.cumsum(yy[o])[kk - 1]) if kk else 0)


G = [gain(np.concatenate([cidx[u] for u in rng.choice(UC, len(UC))])) for _ in range(1000)]
L.append(f"  extra vessels at matched false alarms: {gain(np.arange(len(md)))} [{np.percentile(G, 2.5):.0f}, {np.percentile(G, 97.5):.0f}] "
         f"(cluster bootstrap, group x 60 s)")
m12 = np.array([r["npix_eval"] <= 12 for r in md])
L.append(f"  n_sig <=12, detector score at the verifier's false alarms there: {gain(np.nonzero(m12)[0])} extra vessels for the verifier")
for nm, m in (("<=12", np.array([r["npix_eval"] <= 12 for r in md])),):
    L.append(f"  n_sig {nm}: verifier {int((acc & y & m).sum())}/{int((y & m).sum())} vessels, "
             f"{int((acc & ~y & m).sum())}/{int((~y & m).sum())} false alarms")
os.makedirs("results/paper2", exist_ok=True)
open("results/paper2/pipeline.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))
