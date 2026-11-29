"""Learned crop-classifier baselines for the verifier (2026-11-14).

Same candidates, same two input images (context crop, x8 detail crop), same splits (external: train on all YU-IR1K
rows, test on YU-IRX; cross-fitted: 5 folds of cv_manifest) and same per-epoch sampling (all vessels + all YU-IRX
negatives in the training split + 3000 random YU-IR1K negatives) as the VLM verifier (finetune_far_vlm_cv.py).
Backbones (timm, ImageNet / WebLI pretrained): resnet50, convnext_tiny, vit_base (augreg in21k), siglip2 vit_base.
Variants: img  = two views through a shared backbone, pooled features concatenated -> MLP head
          fus  = img + the measurement vector of the GBM baseline (eval_far.feats + npix) through an MLP (late fusion)
Recipe (common defaults, NOT tuned on any evaluation data): AdamW lr 1e-4, wd 0.05, batch 32, 8 epochs, 200-step
linear warm-up then cosine, bf16, horizontal flip of both views; last epoch is used (no model selection).
  python crop_baselines.py cache
  python crop_baselines.py run --model resnet50 --variant img --fold -1
  -> results/crop_baselines/{model}_{variant}_fold{k}.jsonl (refuses to overwrite)
"""
import argparse
import json
import math
import os
import random
import sys

import numpy as np

MAN = "results/far_inputs/cv_manifest.jsonl"
IN_DIR = "results/far_inputs"
OUT = "results/crop_baselines"
CTX, DET = (192, 384), (128, 512)  # (H, W)
MODELS = {"resnet50": "resnet50.tv2_in1k", "convnext_t": "convnext_tiny.fb_in22k_ft_in1k",
          "vit_b": "vit_base_patch16_224.augreg2_in21k_ft_in1k", "siglip2_b": "vit_base_patch16_siglip_224.v2_webli"}
NEG_PER_EPOCH, EPOCHS, BS, LR = 3000, 8, 32, 1e-4


def _load(args):
    from PIL import Image
    pool, i = args
    a = np.asarray(Image.open(f"{IN_DIR}/{pool}/{i}_context.png").convert("RGB").resize(CTX[::-1], Image.BILINEAR))
    b = np.asarray(Image.open(f"{IN_DIR}/{pool}/{i}_detail.png").convert("RGB").resize(DET[::-1], Image.BILINEAR))
    return a, b


def cache():
    from multiprocessing import Pool
    R = [json.loads(l) for l in open(MAN)]
    os.makedirs(OUT, exist_ok=True)
    with Pool(16) as p:
        res = p.map(_load, [(r["pool"], r["id"]) for r in R], chunksize=32)
    np.save(f"{OUT}/cache_ctx.npy", np.stack([a for a, _ in res]))
    np.save(f"{OUT}/cache_det.npy", np.stack([b for _, b in res]))
    json.dump([r["id"] for r in R], open(f"{OUT}/cache_ids.json", "w"))
    print("cached", len(R))


def meas_matrix(R):
    sys.path.insert(0, ".")
    from eval_far import feats
    X = np.array([feats(r) + [r["npix"]] for r in R], float)
    X[X == -999.0] = np.nan
    X[:, -1] = np.log1p(X[:, -1])
    miss = np.isnan(X).astype(float)
    keep = miss.std(0) > 0
    return X, miss[:, keep]


def run(model_key, variant, fold):
    import timm
    import torch
    import torch.nn as nn
    SEED = int(os.environ.get("SEED", 0))  # 0 = original runs; >0 = extra seeds (file suffix _s{SEED})
    MM = os.environ.get("MM") == "1"  # retrain the external model and score the MassMIND candidates instead
    out_p = f"{OUT}/{model_key}_{variant}_fold{fold}" + (f"_s{SEED}" if SEED else "") + ("_mm" if MM else "") + ".jsonl"
    assert not os.path.exists(out_p), out_p
    assert not MM or fold == -1
    seed = 100 + fold + 1000 * SEED
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    R = [json.loads(l) for l in open(MAN)]
    ids = json.load(open(f"{OUT}/cache_ids.json"))
    assert ids == [r["id"] for r in R]
    C = np.load(f"{OUT}/cache_ctx.npy", mmap_mode="r"); Dt = np.load(f"{OUT}/cache_det.npy", mmap_mode="r")
    if fold < 0:
        tr = [i for i, r in enumerate(R) if r["data"] == "ir1000"]; te = [i for i, r in enumerate(R) if r["data"] == "moredb"]
    else:
        tr = [i for i, r in enumerate(R) if r["fold"] != fold]; te = [i for i, r in enumerate(R) if r["fold"] == fold]
    y = np.array([r["label"] for r in R], np.float32)
    X, M = meas_matrix(R)
    mu, sd = np.nanmean(X[tr], 0), np.nanstd(X[tr], 0) + 1e-6
    Xs = np.nan_to_num((X - mu) / sd, nan=0.0).clip(-6, 6)
    Xf = np.concatenate([Xs, M], 1).astype(np.float32)
    pos = [i for i in tr if R[i]["label"]]
    neg_md = [i for i in tr if not R[i]["label"] and R[i]["data"] == "moredb"]
    neg_ir = [i for i in tr if not R[i]["label"] and R[i]["data"] == "ir1000"]
    dev = torch.device("cuda")
    name = MODELS[model_key]
    bb = timm.create_model(name, pretrained=True, num_classes=0, **({"dynamic_img_size": True} if "vit" in name else {}))
    mean = torch.tensor(bb.pretrained_cfg["mean"], device=dev).view(1, 3, 1, 1)
    std = torch.tensor(bb.pretrained_cfg["std"], device=dev).view(1, 3, 1, 1)
    F = bb.num_features
    nm = Xf.shape[1] if variant == "fus" else 0

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.bb = bb
            self.mm = nn.Sequential(nn.Linear(nm, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU()) if nm else None
            self.head = nn.Sequential(nn.Linear(2 * F + (128 if nm else 0), 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 1))

        def forward(self, a, b, m):
            f = [self.bb(a), self.bb(b)]
            if self.mm is not None:
                f.append(self.mm(m))
            return self.head(torch.cat(f, 1)).squeeze(1)

    net = Net().to(dev)
    per_epoch = len(pos) + len(neg_md) + min(NEG_PER_EPOCH, len(neg_ir))
    steps = math.ceil(per_epoch / BS) * EPOCHS
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))

    def batch(idx, train):
        a = torch.from_numpy(np.stack([C[i] for i in idx])).to(dev).permute(0, 3, 1, 2).float() / 255
        b = torch.from_numpy(np.stack([Dt[i] for i in idx])).to(dev).permute(0, 3, 1, 2).float() / 255
        if train:
            fl = torch.rand(len(idx), device=dev) < 0.5
            a[fl] = a[fl].flip(3); b[fl] = b[fl].flip(3)
        return (a - mean) / std, (b - mean) / std, torch.from_numpy(Xf[idx]).to(dev)

    lossf = nn.BCEWithLogitsLoss()
    print(f"{model_key} {variant} fold{fold}: train {len(tr)} (pos {len(pos)}), test {len(te)}, steps {steps}", flush=True)
    for ep in range(EPOCHS):
        net.train()
        order = pos + neg_md + random.sample(neg_ir, min(NEG_PER_EPOCH, len(neg_ir)))
        random.shuffle(order); tot = 0.0
        for s in range(0, len(order), BS):
            idx = order[s:s + BS]
            a, b, m = batch(idx, True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = net(a, b, m)
            loss = lossf(lg.float(), torch.from_numpy(y[idx]).to(dev))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
            tot += loss.item() * len(idx)
        print(f"  ep{ep + 1} loss {tot / len(order):.4f}", flush=True)
    net.eval(); P = []
    if MM:
        import calib_robust as CR
        from sklearn.metrics import roc_auc_score
        CR.COND.update({"mm_h2.5": (2.5, 75.0, 0.0)})
        keep = np.isnan(X).std(0) > 0          # same missing-indicator columns as in training
        with open(out_p + ".part", "w") as f:
            for hz in ("unet", "mask"):
                Q = [CR.recal(json.loads(l), "mm_h2.5") for l in open(f"{IN_DIR}/massmind_{hz}_manifest.jsonl")]
                Xq, _ = meas_matrix(Q)
                Xqf = np.concatenate([np.nan_to_num((Xq - mu) / sd, nan=0.0).clip(-6, 6), np.isnan(Xq)[:, keep]], 1).astype(np.float32)
                PP = []
                with torch.no_grad():
                    for s in range(0, len(Q), 64):
                        ims = [_load((q["pool"], q["id"])) for q in Q[s:s + 64]]
                        a = torch.from_numpy(np.stack([u for u, _ in ims])).to(dev).permute(0, 3, 1, 2).float() / 255
                        b = torch.from_numpy(np.stack([v for _, v in ims])).to(dev).permute(0, 3, 1, 2).float() / 255
                        m = torch.from_numpy(Xqf[s:s + 64]).to(dev)
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            PP += torch.sigmoid(net((a - mean) / std, (b - mean) / std, m).float()).tolist()
                for q, pv in zip(Q, PP):
                    f.write(json.dumps({"id": q["id"], "hz": hz, "p_vessel": pv}) + "\n")
                print(f"MM {model_key} {variant} {hz}: AUC {roc_auc_score([q['label'] for q in Q], PP):.3f}", flush=True)
        os.rename(out_p + ".part", out_p)
        return
    with torch.no_grad():
        for s in range(0, len(te), 64):
            idx = te[s:s + 64]
            a, b, m = batch(idx, False)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                P += torch.sigmoid(net(a, b, m).float()).tolist()
    from sklearn.metrics import roc_auc_score
    with open(out_p + ".part", "w") as f:
        for i, p in zip(te, P):
            f.write(json.dumps({"id": R[i]["id"], "p_vessel": p}) + "\n")
    os.rename(out_p + ".part", out_p)
    md = [k for k, i in enumerate(te) if R[i]["data"] == "moredb"]
    print(f"DONE {model_key} {variant} fold{fold}: AUC held-out {roc_auc_score(y[te], P):.3f}"
          f"  YU-IRX {roc_auc_score(y[[te[k] for k in md]], [P[k] for k in md]):.3f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cache", "run"])
    ap.add_argument("--model", default="resnet50", choices=list(MODELS))
    ap.add_argument("--variant", default="img", choices=["img", "fus"])
    ap.add_argument("--fold", type=int, default=-1)
    a = ap.parse_args()
    cache() if a.cmd == "cache" else run(a.model, a.variant, a.fold)
