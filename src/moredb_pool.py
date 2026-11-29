"""
External test pool from IR_moreDB (2026-11-07): the user-labelled detector-uncertain
candidates (moredb_label_ui.py -> gt/moredb_candidate_labels.jsonl), with the same
measurements and renders as far_pool.py so every verifier runs unchanged.

Labels: vessel -> pos; sea/sky/land clutter, other object -> neg (cls kept);
vessel_part / unknown -> dropped (fragment policy). Every labelled candidate is
kept; 'geo_ok' records whether it passes the far_pool geometry prefilter.
Caveat: range / metric size use the IR1000 camera model (5 m, 0.68 mrad); the
IR_moreDB cameras are unknown, so those numbers are nominal there.

  python moredb_pool.py     -> results/far_inputs/moredb/*.png + moredb_manifest.jsonl
"""
import json
import os
from multiprocessing import Pool

import cv2

from far_pool import OUT, geometry_ok, inside, render
from render_tierb_inputs import ACCEPT
from render_tierb_inputs_v2 import measure
from video_far_recall import residual_cands

NEG = {"sea_clutter", "sky_clutter", "land_clutter", "other_object"}


def job(args):
    frame, hz, dets, items = args
    gray = cv2.imread(frame, cv2.IMREAD_GRAYSCALE)
    acc = [b for b, s in dets if s >= ACCEPT]
    res = residual_cands(gray, hz, 5.0)
    out = []
    for it in items:
        b, s = it["box"], it["score"]
        z = max([zz for rb, zz in res if inside(rb, b, 0)], default=0.0)
        r = {"id": it["id"] + "_det", "key": it["id"].rsplit("_", 4)[0], "src": "det", "box": [round(v, 1) for v in b],
             "score": round(s, 4), "z": round(z, 2), "label": it["cls"] == "vessel", "cls": it["cls"],
             "hz": [round(v, 4) for v in hz], "others": acc, "file": frame, "video": it["video"], "t": it["t"],
             "split": "moredb", "geo_ok": geometry_ok(b, hz)}
        r["meas"] = measure(gray, b, hz, acc, s) | {"res_z": round(z, 1), "source": "det"}
        render(gray, r, f"{OUT}/moredb")
        r.pop("others")
        out.append(r)
    return out


def main():
    os.makedirs(f"{OUT}/moredb", exist_ok=True)
    L = {}
    for l in open("gt/moredb_candidate_labels.jsonl"):
        r = json.loads(l)
        L[r["id"]] = r
    L = {k: r for k, r in L.items() if r["cls"] == "vessel" or r["cls"] in NEG}
    H = {json.loads(l)["frame"]: json.loads(l)["hz"] for l in open("results/moredb/horizon.jsonl")}
    D = {json.loads(l)["frame"]: json.loads(l) for l in open("results/moredb/dets.jsonl")}
    by = {}
    for r in L.values():
        by.setdefault(r["frame"], []).append(r)
    jobs = [(f, H[f], list(zip(D[f]["boxes"], D[f]["scores"])), its) for f, its in by.items()]
    with Pool(16) as p:
        res = sorted((r for rs in p.imap_unordered(job, jobs, chunksize=2) for r in rs), key=lambda r: r["id"])
    with open(f"{OUT}/moredb_manifest.jsonl", "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    print(f"moredb: {len(res)} candidates, {sum(r['label'] for r in res)} vessels; geometry prefilter passes "
          f"{sum(r['geo_ok'] for r in res)} ({sum(r['geo_ok'] and r['label'] for r in res)} vessels)")


if __name__ == "__main__":
    main()
