"""Label reliability from the existing records (2026-11-19, reviewer item: single annotator). No new labels.

(1) YU-IR1K: blind re-labelling by the same annotator (gt_blind_relabel.py, 2026-08-22) of a fixed random sample
    (gt/blind_relabel_sample_1248.txt), every image started empty. Compared with the final GT (after the Nov audits)
    and with the GT before the audits (backup 2026-11-02). Box matching IoU >= 0.3 (match_and_count).
(2) YU-IRX: the visible-band (EO) review of 2026-11-08. First vs final label per candidate from the append-only
    record gt/moredb_candidate_labels.jsonl; whether the final label of a changed candidate agrees with the earlier
    verifier (results/far_vlm/full_seed{0,1}_moredb.jsonl, mean p >= 0.5) that the review page used to flag suspects.
  conda activate vlm_gpu; cd IRfoundation; python paper2/figures/label_reliability.py -> results/paper2/label_reliability.txt
"""
import glob
import json
import sys

import numpy as np

sys.path.insert(0, ".")
from analyze_pipeline_results import match_and_count  # noqa: E402

D = "/hdd10TB/datasets/IR1000"
S = [l.strip() for l in open("gt/blind_relabel_sample_1248.txt") if l.strip()]
sec = {json.loads(l)["stem"]: json.loads(l)["boxes_px"] for l in open(f"{D}/gt_second_pass_1248.jsonl")}


def gt(p):
    return {json.loads(l)["file"].rsplit(".", 1)[0]: [b["bbox_px"] for b in json.loads(l)["boxes"]] for l in open(p)}


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0])); h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / u if u > 0 else 0


out = [f"(1) YU-IR1K blind re-labelling, same annotator: {sum(s in sec for s in S)} of {len(S)} sampled images"]
for name, p in (("final GT", f"{D}/gt.jsonl"), ("GT before Nov audits", f"{D}/gt.jsonl.bak_before_test_audit_20261102")):
    G = gt(p); t = f = n = ex = 0; missed_w = []; all_w = []
    for s in S:
        if s in sec and s in G:
            a, b, c = match_and_count(G[s], sec[s], iou_thr=0.3); t += a; f += b; n += c; ex += (b == 0 and c == 0)
            for g in G[s]:
                all_w.append(g[2] - g[0])
                if not any(iou(g, q) >= 0.3 for q in sec[s]):
                    missed_w.append(g[2] - g[0])
    P, R = t / (t + f), t / (t + n)
    out.append(f"  vs {name}: GT boxes {t + n}, re-label boxes {t + f}, P {P:.3f} R {R:.3f} F1 {2 * P * R / (P + R):.3f}, "
               f"identical images {ex}; GT boxes not re-found: median width {np.median(missed_w):.1f} px "
               f"(all GT boxes {np.median(all_w):.1f}), <=16 px wide {np.mean(np.array(missed_w) <= 16):.2f}")

man = {json.loads(l)["id"][:-4]: json.loads(l) for l in open("results/far_inputs/moredb_manifest.jsonl")}
first, last = {}, {}
for l in open("gt/moredb_candidate_labels.jsonl"):
    r = json.loads(l); first.setdefault(r["id"], r["cls"]); last[r["id"]] = r["cls"]
P = {}
for f in glob.glob("results/far_vlm/full_seed[01]_moredb.jsonl"):
    for l in open(f):
        q = json.loads(l); P.setdefault(q["id"][:-4], []).append(q["p_vessel"])
isv = lambda c: c == "vessel"  # noqa: E731
fl = [i for i in man if isv(first[i]) != isv(last[i])]
cls = [i for i in man if first[i] != last[i]]
withp = [i for i in fl if i in P]
agree = sum((np.mean(P[i]) >= 0.5) == isv(last[i]) for i in withp)
out += [f"(2) YU-IRX EO review: {len(man)} candidates; class changed {len(cls)}; vessel/non-vessel changed {len(fl)} "
        f"({sum(isv(last[i]) for i in fl)} to vessel, {sum(not isv(last[i]) for i in fl)} to non-vessel); "
        f"final class among the changed non-vessels: " + ", ".join(
            f"{c} {sum(last[i] == c for i in fl if not isv(last[i]))}" for c in ("land_clutter", "other_object", "sea_clutter", "sky_clutter")),
        f"  final label agrees with the earlier verifier for {agree} of {len(withp)} changed candidates"]
open("results/paper2/label_reliability.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out))
