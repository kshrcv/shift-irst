"""Public generalisation test on MassMIND (2026-11-14; Nirgudkar et al., IJRR 2023, CC BY-NC-SA 4.0).

2,916 LWIR frames (640x512, FLIR ADK, 75 deg HFOV from 2020 on; camera height on R/V Philos not published),
semantic + instance masks: 0 sky, 1 water, 2 bridge, 3 obstacle, 4 living obstacle, 5 background, 6 self.
Everything runs with the models trained on YU-IR1K only (no MassMIND data in any training):
  detect   (yolo env)    production RT-DETR-x, conf 0.05                -> results/massmind/dets.jsonl
  horizon  (vlm_gpu env) 5-fold learned horizon U-Net ensemble + RANSAC -> results/massmind/horizon.jsonl
  maskhz   sea-horizon line from the masks (sky directly above water), for the horizon error only
  build    candidates (far_pool rules: detector 0.1 <= s < 0.42, residual peaks z >= 5), signal pixels, measurements,
           renders, mask labels                                           -> results/far_inputs/massmind/ + manifest
Masks are used ONLY for labels and for the horizon error, never as inputs.
"""
import glob
import json
import os
import sys

import cv2
import numpy as np

SRC = "~/hdd10TB/datasets/MassMIND"
OUT = "results/massmind"
FR = sorted(glob.glob(f"{SRC}/Images/*.png"))


def detect(device="0"):
    from ultralytics import RTDETR
    model = RTDETR("runs/detect/yolo_runs/ir1000_rtdetrx/weights/best.pt")
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/dets.jsonl", "w") as fo:
        for n, p in enumerate(FR):
            r = model.predict(cv2.cvtColor(cv2.imread(p, cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2BGR), conf=0.05,
                              imgsz=1280, device=device, verbose=False)[0]
            fo.write(json.dumps({"frame": p, "boxes": r.boxes.xyxy.cpu().numpy().round(2).tolist(),
                                 "scores": r.boxes.conf.cpu().numpy().round(4).tolist()}) + "\n")
            if n % 500 == 0:
                print(n, flush=True)


def horizon(device="0"):
    import torch
    from train_horizon import UNet, boundary_line, stretch
    dev = f"cuda:{device}"
    models = []
    for k in range(5):
        m = UNet().to(dev).eval()
        m.load_state_dict(torch.load(f"checkpoints/horizon/fold{k}_seed0.pt", map_location=dev))
        models.append(m)
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/horizon.jsonl", "w") as fo, torch.no_grad():
        for n, p in enumerate(FR):
            g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            x = torch.from_numpy(stretch(g))[None, None].to(dev)
            pr = sum(torch.sigmoid(m(x)) + torch.sigmoid(m(x.flip(-1))).flip(-1) for m in models) / 10
            a, c, _ = boundary_line(pr[0, 0].float().cpu().numpy())
            fo.write(json.dumps({"frame": p, "hz": [a, c]}) + "\n")
            if n % 500 == 0:
                print(n, flush=True)


def maskhz():
    """per column: sky (0) pixel directly above a water (1) pixel = sea horizon; line fit if >= 25% of the columns."""
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/maskhz.jsonl", "w") as fo:
        for p in FR:
            s = cv2.imread(p.replace("/Images/", "/Segmentation_Masks/"), cv2.IMREAD_UNCHANGED)
            xs, ys = [], []
            for x in range(0, s.shape[1], 4):
                col = s[:, x]
                t = np.nonzero((col[:-1] == 0) & (col[1:] == 1))[0]
                if len(t):
                    xs.append(x); ys.append(t[-1] + 0.5)
            frac = len(xs) / (s.shape[1] / 4)
            line = None
            if frac >= 0.25:
                a, c = np.polyfit(xs, ys, 1); line = [float(a), float(c)]
            fo.write(json.dumps({"frame": p, "sea_frac": round(frac, 3), "hz": line}) + "\n")


SEA_FRAC = 0.25   # scope: frames whose sea horizon (sky directly above water) spans >= 25% of the width


def _job(args):
    from eval_far_pixels import npix
    from far_pool import RES_Z, inside, render
    from render_tierb_inputs import ACCEPT
    from render_tierb_inputs_v2 import measure
    from video_far_recall import residual_cands
    p, hz_u, hz_m, dets = args
    g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    sm = cv2.imread(p.replace("/Images/", "/Segmentation_Masks/"), cv2.IMREAD_UNCHANGED)
    im = cv2.imread(p.replace("/Images/", "/InstanceSegmentation_Masks/"), cv2.IMREAD_UNCHANGED)
    acc = [b for b, s in dets if s >= ACCEPT]
    allb = [b for b, s in dets if s >= 0.1]
    res = residual_cands(g, hz_u, RES_Z)
    cands = [(b, s, max([z for rb, z in res if inside(rb, b, 0)], default=0.0), "det") for b, s in dets if 0.1 <= s < ACCEPT]
    cands += [(rb, 0.0, z, "res") for rb, z in res if not any(inside(rb, b, 2) for b in allb)]
    obj = np.isin(sm, [3, 4])
    out, stem = [], os.path.basename(p)[:-4]
    for b, s, z, src in cands:
        a, c = hz_u
        dy = b[3] - (a * (b[0] + b[2]) / 2 + c)
        if dy < -1.5 or dy > 30 or (b[2] - b[0]) * (b[3] - b[1]) >= 600:   # pixel part of the scope gate
            continue
        x1, y1 = max(0, int(np.floor(b[0]))), max(0, int(np.floor(b[1])))
        x2, y2 = min(g.shape[1], int(np.ceil(b[2]))), min(g.shape[0], int(np.ceil(b[3])))
        if x2 <= x1 or y2 <= y1:
            continue
        sub_s, sub_i = sm[y1:y2, x1:x2], im[y1:y2, x1:x2]
        if (sub_s == 6).any():
            continue                                  # own boat
        lab, cls = None, None
        for v in np.unique(sub_i[np.isin(sub_s, [3, 4])]):
            inst = (im == v) & obj
            ys, xs = np.nonzero(inst)
            share = ((sub_i == v) & np.isin(sub_s, [3, 4])).sum() / inst.sum()
            if share >= 0.5 and x1 <= xs.mean() <= x2 and y1 <= ys.mean() <= y2:
                lab, cls = True, "living_obstacle" if np.median(sm[ys, xs]) == 4 else "obstacle"
                break
        if lab is None:
            k = 2
            near = obj[max(0, y1 - k):y2 + k, max(0, x1 - k):x2 + k].any()
            if near:
                continue                              # fragment of an obstacle -> dropped (fragment policy)
            vals, cnt = np.unique(sub_s, return_counts=True)
            cls = {0: "sky_clutter", 1: "sea_clutter", 2: "bridge", 5: "land_clutter"}.get(int(vals[np.argmax(cnt)]), "other")
            lab = False
        bid = f"{stem}_{int(b[0])}_{int(b[1])}_{int(b[2])}_{int(b[3])}_{src}"
        base = {"id": bid, "key": stem, "src": src, "box": [round(float(v), 1) for v in b], "score": round(float(s), 4),
                "z": round(float(z), 2), "label": bool(lab), "cls": cls, "file": p, "data": "massmind",
                "npix": int(npix(g.astype(np.float32), b)), "others": acc}
        rows = {}
        for tag, hz in (("unet", hz_u), ("mask", hz_m)):
            r = dict(base, hz=[round(v, 4) for v in hz], pool=f"massmind_{tag}")
            r["meas"] = measure(g, b, hz, acc, s) | {"res_z": round(float(z), 1), "source": src}
            render(g, r, f"results/far_inputs/massmind_{tag}")
            r.pop("others")
            rows[tag] = r
        out.append(rows)
    return out


def build():
    from multiprocessing import Pool
    M = {json.loads(l)["frame"]: json.loads(l) for l in open(f"{OUT}/maskhz.jsonl")}
    H = {json.loads(l)["frame"]: json.loads(l)["hz"] for l in open(f"{OUT}/horizon.jsonl")}
    D = {json.loads(l)["frame"]: json.loads(l) for l in open(f"{OUT}/dets.jsonl")}
    fr = [p for p in FR if M[p]["hz"] is not None and M[p]["sea_frac"] >= SEA_FRAC]
    for t in ("unet", "mask"):
        os.makedirs(f"results/far_inputs/massmind_{t}", exist_ok=True)
    jobs = [(p, H[p], M[p]["hz"], list(zip(D[p]["boxes"], D[p]["scores"]))) for p in fr]
    with Pool(16) as pool:
        R = [r for o in pool.map(_job, jobs, chunksize=4) for r in o]
    for t in ("unet", "mask"):
        with open(f"results/far_inputs/massmind_{t}_manifest.jsonl", "w") as f:
            for r in R:
                f.write(json.dumps(r[t]) + "\n")
    import collections
    print(f"{len(fr)} frames, {len(R)} candidates, {sum(r['unet']['label'] for r in R)} positives;",
          collections.Counter(r["unet"]["cls"] for r in R))


if __name__ == "__main__":
    cmd = sys.argv[1]
    dev = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "0"
    {"detect": lambda: detect(dev), "horizon": lambda: horizon(dev), "maskhz": maskhz, "build": build}[cmd]()
