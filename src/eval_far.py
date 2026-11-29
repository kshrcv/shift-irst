"""
Far-range verifier evaluation on the receding-vessel videos (2026-11-06).

Pipeline per frame: accepted detections (>= 0.42) + verified candidates
(far_pool.py) with verifier score >= t. Target recall = fraction of frames in
which the user-verified vessel is hit (accepted detection or a positive
candidate above t); clutter = negative candidates above t per frame.
FROC: recall at clutter 0.1 / 0.3 / 1 per frame (threshold set on the video
frames themselves -- an oracle operating point for comparing scorers -- and,
separately, at the threshold that gives clutter 0.3 / frame on IR1000 test
(transferred operating point).
Scorers: det score; residual z; ET / HGB on the evidence (fit on IR1000
irtrain); VLM runs if results/far_vlm/<tag>_seed*_<pool>.jsonl exist.

  python eval_far.py      -> results/far_inputs/eval_far.txt
"""
import glob
import json

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier

from far_pool import FAR_KM

KEYS = ["dy", "w", "h", "strip_contrast", "strip_z", "ring_contrast", "hz_band_step", "hz_band_rough", "containment",
        "n_detections_near", "res_z"]


def feats(r):
    m = r["meas"]
    x = [r["score"], r["z"], r["src"] == "res"]
    for k in KEYS:
        v = m.get(k)
        x.append(-999.0 if v is None else float(v))
    x += [m["position"] == "below", m["position"] == "on",
          np.log(m.get("range_m") or m.get("range_min_m") or 8000.0), m.get("height_m") or m.get("height_min_m") or -1]
    return x


def load(pool):
    return [json.loads(l) for l in open(f"results/far_inputs/{pool}_manifest.jsonl")]


def video_frames():
    """frame key -> (case, far, accepted-hit) for the frames sampled by far_pool (incl. frames without candidates)."""
    D = {json.loads(l)["frame"]: json.loads(l) for l in open("results/videos/dets.jsonl")}
    out = {}
    for case, far in FAR_KM.items():
        G = {json.loads(l)["idx"]: json.loads(l) for l in open(f"gt/video_gt_{case}.jsonl")}
        RF = {json.loads(l)["idx"]: json.loads(l)["R_fit"] for l in open(f"results/videos/range_{case}.jsonl")}
        ks = sorted(k for k in G if k % 15 == 0 and not G[k]["low_conf"])
        for n, k in enumerate(ks):
            isfar = RF.get(k, 0) / 1000 >= far
            if not isfar and n % 4:
                continue
            f = f"results/videos/frames/{case}/f{k:06d}.png"
            g = G[k]["box"]
            acc = any(s >= 0.42 and g[0] - 2 <= (b[0] + b[2]) / 2 <= g[2] + 2 and g[1] - 2 <= (b[1] + b[3]) / 2 <= g[3] + 2
                      for b, s in zip(D[f]["boxes"], D[f]["scores"]))
            out[f"{case}_f{k:06d}"] = (case, isfar, acc)
    return out


def froc(rows, score, frames):
    """recall and clutter per frame as a function of the threshold."""
    keys = list(frames)
    n = len(keys)
    acc_hit = {k for k in keys if frames[k][2]}
    pos = {}
    neg = []
    for r, s in zip(rows, score):
        if r["key"] not in frames:
            continue
        if r["label"]:
            pos[r["key"]] = max(pos.get(r["key"], -np.inf), s)
        else:
            neg.append(s)
    neg = np.sort(np.array(neg))[::-1]
    def at(t):
        hit = len(acc_hit | {k for k, s in pos.items() if s >= t})
        return hit / n, (neg >= t).sum() / n
    ths = np.unique(np.r_[np.array(list(pos.values())), neg, np.inf])
    curve = [at(t) for t in ths]
    def recall_at(c):
        return max([r for r, cl in curve if cl <= c] + [len(acc_hit) / n])
    return recall_at, at


def main():
    tr, te, vd = load("irtrain"), load("irtest"), load("video")
    Xtr = np.array([feats(r) for r in tr], float)
    ytr = np.array([r["label"] for r in tr])
    scorers = {"det score": (lambda rows: np.array([r["score"] for r in rows])),
               "residual z": (lambda rows: np.array([r["z"] for r in rows]))}
    et = ExtraTreesClassifier(500, min_samples_leaf=5, random_state=0, n_jobs=-1).fit(Xtr, ytr)
    hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, min_samples_leaf=20, random_state=0).fit(Xtr, ytr)
    scorers["ET evidence"] = lambda rows: et.predict_proba(np.array([feats(r) for r in rows], float))[:, 1]
    scorers["HGB evidence"] = lambda rows: hgb.predict_proba(np.array([feats(r) for r in rows], float))[:, 1]
    for f in sorted(glob.glob("results/far_vlm/*_seed0_video.jsonl")):
        tag = f.split("/")[-1].rsplit("_seed", 1)[0]
        def vlm(rows, tag=tag):
            acc = {}
            for g in glob.glob(f"results/far_vlm/{tag}_seed*_*.jsonl"):
                for l in open(g):
                    q = json.loads(l)
                    acc.setdefault(q["id"], []).append(q["p_vessel"])
            return np.array([np.mean(acc[r["id"]]) if r["id"] in acc else np.nan for r in rows])
        scorers[f"VLM {tag}"] = vlm
    frames = video_frames()
    # IR1000 test frames (all have candidates or not -- use every test image)
    from analyze_1248_pipeline_all import load_gt
    L = []
    for name, fn in scorers.items():
        sv = fn(vd)
        st = fn(te)
        # transferred operating point: clutter 0.3 / image on IR1000 test (candidates only, no accepted-hit notion)
        negs = np.sort(st[~np.array([r["label"] for r in te])])[::-1]
        nimg = len(load_gt("test"))
        t03 = negs[min(len(negs) - 1, int(0.3 * nimg))] if len(negs) else np.inf
        L.append(f"\n== {name}   (IR1000-test threshold for 0.3 clutter/image: {t03:.3f})")
        L.append(f"  {'subset':16s} {'frames':>6s} {'accepted only':>13s} {'R@0.1':>6s} {'R@0.3':>6s} {'R@1':>6s}   "
                 f"{'transferred t: recall / clutter':>32s}")
        for sub, sel in (("Case1 far", lambda v: v[0] == "Case1_IR" and v[1]), ("Case5 far", lambda v: v[0] == "Case5_IR" and v[1]),
                         ("far pooled", lambda v: v[1]), ("near (sampled)", lambda v: not v[1])):
            fr = {k: v for k, v in frames.items() if sel(v)}
            ok = ~np.isnan(sv)
            rows = [r for r, o in zip(vd, ok) if o]
            ra, at = froc(rows, sv[ok], fr)
            base = sum(v[2] for v in fr.values()) / len(fr)
            rt, ct = at(t03)
            L.append(f"  {sub:16s} {len(fr):6d} {base:13.2f} {ra(0.1):6.2f} {ra(0.3):6.2f} {ra(1.0):6.2f}   "
                     f"{rt:15.2f} / {ct:6.2f}")
    txt = "\n".join(L)
    print(txt)
    open("results/far_inputs/eval_far.txt", "w").write(txt + "\n")


if __name__ == "__main__":
    main()
