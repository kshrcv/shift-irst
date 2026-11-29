"""
Table C (2026-11-09): our verifier as a plug-in false-alarm filter behind SOTA IRSTD nets,
IR1000 test (249 images, 731 GT boxes), frame-level Pd / false-alarm components.

  IRSTD output   8-connected components of prob > 0.5 (prob maps from /hdd10TB/irstd_sota/out/<m>/prob,
                 uint8 = round(255 p)); Pd / FA exactly as in metrics_irstd.py (centroid in a GT box)
  matching       a component gets the candidate (cv_manifest IR1000 test row of that image) whose box,
                 expanded by 2 px, contains its centroid (largest overlap with the component bbox if several)
  scores         IRSTD alone   component max prob (raising its own threshold)
                 + verifier    v2 P(vessel), out-of-fold (video-grouped 5-fold cross-fitting)
                 + detector    the candidate's detector score (ablation: is the VLM needed?)
                 unmatched components are never rejected (score +inf) -> conservative for the filters
  report         baseline Pd / FA per image; FA per image at Pd >= baseline Pd - {0, 0.01, 0.02} per score

  python plugin_irstd.py -> results/sota_plugin/table_c.txt
"""
import json, os
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from eval_far_cv import preds

SOTA = "/hdd10TB/irstd_sota/out"
METHODS = ["ACM", "ALCNet", "RDIAN", "DNANet", "UIUNet", "MSHNet", "NS-FPN", "SCTransNet", "SeRankDet"]
ann = json.load(open("ir_detector/annotations/ir1000_test.json"))
GT = {im["file_name"]: [] for im in ann["images"]}
fn_of = {im["id"]: im["file_name"] for im in ann["images"]}
for a in ann["annotations"]:
    GT[fn_of[a["image_id"]]].append(a["bbox"])
rows = [json.loads(l) for l in open("results/far_inputs/cv_manifest.jsonl")]
C = {}
for r in rows:
    if r["data"] == "ir1000" and r["split"] == "test":
        C.setdefault(r["file"], []).append(r)
V2 = preds("results/far_vlm_cv", "full", range(5))
NG = sum(len(v) for v in GT.values())


def components(m):
    out = []
    for f in GT:
        p = np.asarray(Image.open(f"{SOTA}/{m}/prob/ir1000_test/{f[:-4]}.png"), np.float32) / 255
        lab, n = ndi.label(p > 0.5, structure=np.ones((3, 3)))
        for j, sl in enumerate(ndi.find_objects(lab), 1):
            msk = lab[sl] == j
            ys, xs = np.nonzero(msk)
            cy, cx = ys.mean() + sl[0].start, xs.mean() + sl[1].start
            hits = [k for k, (x, y, w, h) in enumerate(GT[f]) if x <= cx <= x + w and y <= cy <= y + h]
            bb = (sl[1].start, sl[0].start, sl[1].stop, sl[0].stop)
            best, ov = None, -1
            for r in C.get(f, []):
                b = r["box"]
                if b[0] - 2 <= cx <= b[2] + 2 and b[1] - 2 <= cy <= b[3] + 2:
                    o = max(0, min(b[2], bb[2]) - max(b[0], bb[0])) * max(0, min(b[3], bb[3]) - max(b[1], bb[1]))
                    if o > ov:
                        best, ov = r, o
            out.append({"f": f, "hits": hits, "pmax": float(p[sl][msk].max()),
                        "v2": V2.get(best["id"]) if best else None, "det": best["score"] if best else None})
    return out


def curve(comps, key):
    s = np.array([np.inf if c[key] is None else c[key] for c in comps])
    res = []
    for t in np.unique(np.concatenate([[-np.inf], s[np.isfinite(s)]])):
        keep = s >= t
        det = {(c["f"], k) for c, kp in zip(comps, keep) if kp for k in c["hits"]}
        fa = sum(1 for c, kp in zip(comps, keep) if kp and not c["hits"])
        res.append((len(det) / NG, fa / len(GT)))
    return res


def fa_at(res, pd):
    v = [fa for p, fa in res if p >= pd - 1e-9]
    return min(v) if v else float("nan")


L = ["Table C: verifier as a false-alarm filter behind IRSTD nets, IR1000 test (249 images, %d GT boxes)" % NG,
     "FA = false-alarm components per image; filters keep unmatched components; Pd as metrics_irstd.py", "",
     f"{'method':11s} {'Pd':>6s} {'FA/img':>7s} {'match TP/FA':>12s} | FA/img at Pd >= base-0 / -0.01 / -0.02:"
     f"{'IRSTD thr':>22s} {'+detector':>22s} {'+verifier (VLM)':>22s}"]
J = {}
for m in METHODS:
    comps = components(m)
    R = {k: curve(comps, k) for k in ("pmax", "det", "v2")}
    pd0, fa0 = R["pmax"][0]
    tp = [c for c in comps if c["hits"]]; fp = [c for c in comps if not c["hits"]]
    mt = f"{np.mean([c['v2'] is not None for c in tp]):.2f}/{np.mean([c['v2'] is not None for c in fp]):.2f}"
    cells = []
    for k in ("pmax", "det", "v2"):
        cells.append(" / ".join(f"{fa_at(R[k], pd0 - d):.2f}" for d in (0, 0.01, 0.02)))
    L.append(f"{m:11s} {pd0:6.3f} {fa0:7.2f} {mt:>12s} | {'':38s}" + "".join(f"{c:>22s}" for c in cells))
    J[m] = {"pd": pd0, "fa": fa0, "curves": R}
    print(L[-1], flush=True)
L += ["", "match TP/FA = share of true-detection / false-alarm components that fall in a verifier candidate",
      "verifier = VLM v2 out-of-fold; IR1000 train rows of other folds are in its training (as for the IRSTD nets: IR1000 train)"]
os.makedirs("results/sota_plugin", exist_ok=True)
open("results/sota_plugin/table_c.txt", "w").write("\n".join(L) + "\n")
json.dump(J, open("results/sota_plugin/curves.json", "w"))
print("\n".join(L))
