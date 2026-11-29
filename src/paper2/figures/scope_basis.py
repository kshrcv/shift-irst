"""Basis for the candidate-scope constants, from YU-IR1K only (2026-11-13).

Population: YU-IR1K ground-truth vessels that the detector does NOT accept (no accepted box contains the vessel centre)
= the vessels the verifier exists for. Detector scores: out-of-fold (train/val) and test candidate files, as far_pool.py.
  * tau_l (lowest detector score sent to the verifier): coverage of missed vessels vs candidates per image
  * z_min (residual peak threshold): coverage vs residual candidates per image
  * geometry gate (base >= -1.5 px, dy <= 30 px, area < 600 px^2, 2 <= L <= 150 m): share of missed vessels kept
  * horizon tolerance 1.5 px: percentile of the cross-validated horizon error (pointwise, 33 columns per image)
  python paper2/figures/scope_basis.py -> results/paper2/scope_basis.txt
"""
import glob
import json
import sys
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, ".")
from analyze_1248_pipeline_all import load_candidates, load_gt  # noqa: E402
from render_context_inputs import IMG_DIR  # noqa: E402
from render_tierb_inputs import ACCEPT, IFOV, range_m  # noqa: E402
from render_tierb_inputs_v2 import load_horizons  # noqa: E402
from video_far_recall import residual_cands  # noqa: E402

HZ = load_horizons()
gva = load_gt("val"); GT = {**load_gt("train"), **gva}; GTT = load_gt("test")
CT = load_candidates("results/trainval_candidates_rtdetrx_oof.jsonl")
CS = load_candidates("ir_detector/results/test_candidates_rtdetrx_raw.jsonl")


def inside(b, g, pad=2):
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return g[0] - pad <= cx <= g[2] + pad and g[1] - pad <= cy <= g[3] + pad


def job(args):
    stem, gts, dets = args
    if stem not in HZ:
        return None
    g = cv2.imread(f"{IMG_DIR}/{stem}.png", cv2.IMREAD_GRAYSCALE)
    hz = HZ[stem]; a, c = hz
    acc = [b for b, s in dets if s >= ACCEPT]
    res = residual_cands(g, hz, 3.0)
    out = {"n_det": [s for b, s in dets if s < ACCEPT], "n_res": [z for rb, z in res
                                                              if not any(inside(rb, b, 2) for b, s in dets if s >= 0.1)],
           "missed": []}
    for gt in gts:
        if any(inside(gt, b, 0) for b in acc):
            continue
        best_s = max([s for b, s in dets if s < ACCEPT and inside(b, gt)], default=0.0)
        best_z = max([z for rb, z in res if inside(rb, gt)], default=0.0)
        dy = gt[3] - (a * (gt[0] + gt[2]) / 2 + c)
        area = (gt[2] - gt[0]) * (gt[3] - gt[1])
        L = (gt[2] - gt[0]) * IFOV * range_m(dy) if dy > 1.5 else np.nan
        out["missed"].append({"s": best_s, "z": best_z, "dy": dy, "area": area, "L": L})
    return out


jobs = [(s, GT[s], CT.get(s, [])) for s in GT] + [(s, GTT[s], CS.get(s, [])) for s in GTT]
with Pool(16) as p:
    R = [r for r in p.map(job, jobs, chunksize=8) if r is not None]
NI = len(R)
M = [m for r in R for m in r["missed"]]
s = np.array([m["s"] for m in M]); z = np.array([m["z"] for m in M])
dy = np.array([m["dy"] for m in M]); area = np.array([m["area"] for m in M]); L = np.array([m["L"] for m in M])
dets = np.array([v for r in R for v in r["n_det"]]); rz = np.array([v for r in R for v in r["n_res"]])
O = [f"YU-IR1K: {NI} images, {len(M)} ground-truth vessels not accepted by the detector (score < {ACCEPT})", ""]
O.append("== tau_l: share of missed vessels with a detector proposal >= t, and proposals in [t, accept) per image")
for t in (0.02, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3):
    O.append(f"  t={t:.2f}  coverage {(s >= t).mean():.3f}  proposals/img {(dets >= t).sum() / NI:6.2f}")
O.append("== z_min: share of missed vessels with a residual peak >= z (any), and residual-only peaks per image")
for zz in (3, 4, 5, 6, 7, 8):
    O.append(f"  z={zz}  coverage {(z >= zz).mean():.3f}   residual-only peaks/img {(rz >= zz).sum() / NI:6.2f}")
O.append(f"== combined (det >= 0.1 or z >= 5): {((s >= 0.1) | (z >= 5)).mean():.3f}")
O.append("== geometry gate on the missed vessels' own boxes")
crit = {"base not above horizon (dy >= -1.5)": dy >= -1.5, "dy <= 30": dy <= 30, "area < 600": area < 600,
        "2 <= L <= 150 m (if dy > 1.5)": np.isnan(L) | ((L >= 2) & (L <= 150))}
for k, v in crit.items():
    O.append(f"  {k:36s} kept {v.mean():.3f}")
allk = np.all(np.vstack(list(crit.values())), 0)
O.append(f"  all criteria                         kept {allk.mean():.3f}")
O.append(f"  percentiles of missed vessels: dy p1/p99 {np.percentile(dy, 1):.1f}/{np.percentile(dy, 99):.1f} px; "
         f"area p99 {np.percentile(area, 99):.0f}; L p0.5/p99.5 {np.nanpercentile(L, 0.5):.1f}/{np.nanpercentile(L, 99.5):.1f} m")
# horizon error
lab = {json.loads(l)["stem"]: json.loads(l)["fit"] for l in open("gt/horizon_lines.jsonl") if json.loads(l).get("status") == "ok"}
err = []
for f in glob.glob("results/horizon/pred_fold*_seed0.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if r.get("labelled") and r["stem"] in lab:
            xs = np.linspace(0, 639, 33); a1, c1 = r["hz"]; a2, c2 = lab[r["stem"]]
            err.extend(np.abs((a1 * xs + c1) - (a2 * xs + c2)))
err = np.array(err)
O.append(f"== horizon error (cross-validated, pointwise over {len(err) // 33} labelled images): median {np.median(err):.2f}, "
         f"p90 {np.percentile(err, 90):.2f}, p95 {np.percentile(err, 95):.2f} px; share <= 1.5 px {(err <= 1.5).mean():.3f}")
open("results/paper2/scope_basis.txt", "w").write("\n".join(O) + "\n"); print("\n".join(O))
