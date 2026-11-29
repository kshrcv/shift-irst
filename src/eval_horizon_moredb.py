"""
Horizon error on YU-IRX against the labels of horizon_label_moredb_ui.py (2026-11-19).
Prediction = the horizon used for every YU-IRX measurement (moredb_manifest "hz", from the U-Net trained on
YU-IR1K only, i.e. external). Same metrics as eval_horizon.py: per-image mean |dy| over 33 columns, and |dy|
at the labelled candidates' columns; the latter also as the share within the 1.5 px contact tolerance.

  python eval_horizon_moredb.py  -> results/paper2/horizon_moredb.txt
"""
import json

import numpy as np

from eval_horizon import err_at
from horizon_label_moredb_ui import MANIFEST, stem_of

W = 640
lab = {json.loads(l)["stem"]: json.loads(l) for l in open("gt/horizon_lines_moredb.jsonl")}
man = [json.loads(l) for l in open(MANIFEST)]
pred = {stem_of(m["file"]): m["hz"] for m in man}
ok = [s for s, r in lab.items() if r["status"] == "ok"]
img = np.array([err_at(lab[s]["fit"], pred[s], np.linspace(0, W - 1, 33)).mean() for s in ok])
cand = np.array([err_at(lab[stem_of(m["file"])]["fit"], m["hz"], [(m["box"][0] + m["box"][2]) / 2])[0]
                 for m in man if stem_of(m["file"]) in ok])
vid = {}
for s in ok:
    vid.setdefault(lab[s]["split"], []).append(err_at(lab[s]["fit"], pred[s], np.linspace(0, W - 1, 33)).mean())
L = [f"YU-IRX horizon error: {len(lab)} labelled frames, {len(ok)} with a sea boundary, {len(cand)} candidates on them",
     f"per image mean |dy| (px): median {np.median(img):.2f}  mean {img.mean():.2f}  <=1 {np.mean(img <= 1):.2f}  "
     f"<=2 {np.mean(img <= 2):.2f}  >5 {np.mean(img > 5):.2f}",
     f"candidate columns |dy| (px): median {np.median(cand):.2f}  <=1.5 {np.mean(cand <= 1.5):.2f}  >5 {np.mean(cand > 5):.2f}",
     "per video median: " + "  ".join(f"{v[:14]} {np.median(e):.2f} (n={len(e)})" for v, e in sorted(vid.items()))]
open("results/paper2/horizon_moredb.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))
