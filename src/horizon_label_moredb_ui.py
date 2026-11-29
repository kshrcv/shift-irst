"""
Sea-horizon labels on YU-IRX (IR_moreDB) (2026-11-19, reviewer item: horizon error on the external set).

Same page, keys and fitting as horizon_label_ui.py (no automatic line shown, >= 2 clicks, N = no sea boundary),
but on YU-IRX frames and into a SEPARATE record, so gt/horizon_lines.jsonl (YU-IR1K) is never touched.
Frames: PER_VIDEO frames per video, evenly spaced in time over the frames that hold labelled candidates
(seed-free, reproducible); fewer if a video has fewer frames.

  python horizon_label_moredb_ui.py        -> http://localhost:8861, record gt/horizon_lines_moredb.jsonl
  python eval_horizon_moredb.py            -> results/paper2/horizon_moredb.txt
"""
import json
import os
import urllib.parse

import cv2
import numpy as np

import horizon_label_ui as H
from scene_context import stretch_rgb

H.RECORD = "gt/horizon_lines_moredb.jsonl"
PORT = 8861
PER_VIDEO = 10
MANIFEST = "results/far_inputs/moredb_manifest.jsonl"


def stem_of(f):                       # results/moredb/frames/<video>/<frame>.png -> <video>__<frame>
    v, fr = f.split("/")[-2:]
    return f"{v}__{fr[:-4]}"


def items():
    by_video = {}
    for l in open(MANIFEST):
        m = json.loads(l)
        by_video.setdefault(m["video"], {})[m["file"]] = m["t"]
    out = []
    for v in sorted(by_video):
        fr = sorted(by_video[v], key=by_video[v].get)
        idx = np.unique(np.linspace(0, len(fr) - 1, min(PER_VIDEO, len(fr))).round().astype(int))
        out += [{"stem": stem_of(fr[i]), "split": v, "file": fr[i]} for i in idx]
    return out


H.ITEMS = items()
FILES = {it["stem"]: it["file"] for it in H.ITEMS}


class Handler(H.Handler):
    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        if u.path.startswith("/img/"):
            stem = os.path.basename(u.path)
            if stem not in FILES:
                return self._send(b"not found", "text/plain", 404)
            gray = cv2.imread(FILES[stem], cv2.IMREAD_GRAYSCALE)
            ok, buf = cv2.imencode(".png", cv2.cvtColor(np.array(stretch_rgb(gray)), cv2.COLOR_RGB2BGR))
            return self._send(buf.tobytes(), "image/png")
        return super().do_GET()


if __name__ == "__main__":
    print(f"{len(H.ITEMS)} YU-IRX frames; serving on http://0.0.0.0:{PORT} -> {H.RECORD}", flush=True)
    H.Server(("0.0.0.0", PORT), Handler).serve_forever()
