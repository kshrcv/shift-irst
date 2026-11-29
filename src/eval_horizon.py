"""
Horizon accuracy against the user's line labels (gt/horizon_lines.jsonl, 399
images), out-of-fold for the learned detector (train_horizon.py, video-grouped
5-fold): learned U-Net vs the gradient horizon (extract_physical_features)
vs Grounded-SAM (scene_context.py).

Metrics: per image mean |dy| over 33 columns; |dy| at the tier-B candidate
columns; and what that error does to the horizon-geometry range of a target
1-3 px below the horizon (camera 5 m, 0.68 mrad/px).

  python eval_horizon.py [--seed 0]
"""
import argparse
import glob
import json

import numpy as np

from render_tierb_inputs import range_m

W = 640


def err_at(f, g, xs):
    xs = np.asarray(xs, float)
    return np.abs((f[0] * xs + f[1]) - (g[0] * xs + g[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    G = {json.loads(l)["stem"]: json.loads(l) for l in open("gt/horizon_lines.jsonl")}
    G = {s: g for s, g in G.items() if g["status"] == "ok"}
    learned = {}
    for f in glob.glob(f"results/horizon/pred_fold*_seed{args.seed}.jsonl"):
        for l in open(f):
            r = json.loads(l)
            learned[r["stem"]] = r["hz"]
    sc = {}
    for p in ("test", "oof"):
        for l in open(f"results/scene_context/{p}.jsonl"):
            r = json.loads(l)
            sc[r["stem"]] = r
    methods = {"learned U-Net (OOF)": learned, "gradient (old)": {s: r["old_hz"] for s, r in sc.items()},
               "Grounded-SAM": {s: r["hz"] for s, r in sc.items()}}
    stems = sorted(s for s in G if all(s in m for m in methods.values()))
    print(f"{len(stems)} labelled images (missing predictions: {len(G) - len(stems)})")
    xs = np.linspace(0, W - 1, 33)
    print(f"\n{'per image mean |dy| (px)':28s} {'median':>7s} {'mean':>6s} {'<=1':>5s} {'<=2':>5s} {'<=5':>5s} {'>10':>5s}")
    for name, m in methods.items():
        e = np.array([err_at(m[s], G[s]["fit"], xs).mean() for s in stems])
        print(f"{name:28s} {np.median(e):7.2f} {e.mean():6.2f} {np.mean(e <= 1):5.2f} {np.mean(e <= 2):5.2f} "
              f"{np.mean(e <= 5):5.2f} {np.mean(e > 10):5.2f}")
    for pool in ("test", "oof"):
        man = [json.loads(l) for l in open(f"results/tierb_inputs/{pool}_manifest.jsonl")]
        man = [r for r in man if r["file"][:-4] in stems]
        print(f"\n{pool} tier-B candidate columns (n={len(man)})  |dy| px: median, <=1, <=2, >5")
        for name, m in methods.items():
            e = np.array([err_at(m[r["file"][:-4]], G[r["file"][:-4]]["fit"], [(r["box"][0] + r["box"][2]) / 2])[0]
                          for r in man])
            print(f"  {name:28s} {np.median(e):6.2f} {np.mean(e <= 1):5.2f} {np.mean(e <= 2):5.2f} {np.mean(e > 5):5.2f}")
    print("\nrange of a target whose bottom is dy px below the horizon (geometry; error e shifts dy):")
    for dy in (1, 2, 3, 5, 10):
        print(f"  dy {dy:2d} px -> {range_m(dy) / 1000:5.2f} km;  dy+1 -> {range_m(dy + 1) / 1000:5.2f} km,  "
              f"dy-1 -> {range_m(dy - 1) / 1000 if dy > 1 else float('inf'):5.2f} km")


if __name__ == "__main__":
    main()
