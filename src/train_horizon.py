"""
Learned sea-horizon detector (2026-11-05), trained on the user's line labels
(gt/horizon_lines.jsonl: 300 train/val + 99 test images, line y = a*x + c).

Model: U-Net with an ImageNet ResNet-34 encoder (torchvision) predicting, per
pixel, P(below the sea horizon) -- a half-plane mask. The label mask is soft
at the line (pixel coverage), so the per-column boundary is sub-pixel:
    y_boundary(x) = H - sum_y P(y, x)
followed by a trimmed least-squares line fit over columns.
Augmentation warps image and mask together (rotation +-6 deg, vertical shift
+-80 px, scale 0.9-1.1, horizontal flip, gamma / contrast / noise), so the
line stays exact.

  python train_horizon.py --fold K [--nfold 5 --seed 0]     # video-grouped K-fold over all 399 labels
      -> checkpoints/horizon/fold{K}_seed{S}.pt, results/horizon/pred_fold{K}_seed{S}.jsonl
         (every train/val/test image predicted by the fold model that did not see its video)
"""
import argparse
import json
import math
import os
import random

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from render_context_inputs import IMG_DIR

LABELS = "gt/horizon_lines.jsonl"
H, W = 480, 640


def soft_mask(a, c, h=H, w=W, ss=4):
    """fraction of each pixel lying below y = a*x + c (supersampled ss x ss)."""
    ys = (np.arange(h * ss) + 0.5) / ss
    xs = (np.arange(w * ss) + 0.5) / ss
    m = (ys[:, None] > a * xs[None, :] + c).astype(np.float32)
    return m.reshape(h, ss, w, ss).mean((1, 3))


def stretch(gray):
    lo, hi = np.percentile(gray, 0.5), np.percentile(gray, 99.5)
    return np.clip((gray.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1).astype(np.float32)


def augment(img, mask, rng):
    ang = rng.uniform(-6, 6)
    sc = rng.uniform(0.9, 1.1)
    M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, sc)
    M[1, 2] += rng.uniform(-80, 80)
    M[0, 2] += rng.uniform(-30, 30)
    img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    mask = cv2.warpAffine(mask, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.5:
        img, mask = img[:, ::-1].copy(), mask[:, ::-1].copy()
    img = np.clip(img ** rng.uniform(0.7, 1.4), 0, 1)
    img = np.clip((img - 0.5) * rng.uniform(0.7, 1.3) + 0.5 + rng.uniform(-0.1, 0.1), 0, 1)
    img = np.clip(img + rng.normal(0, rng.uniform(0, 0.03), img.shape).astype(np.float32), 0, 1)
    return img, mask


class Data(torch.utils.data.Dataset):
    def __init__(self, recs, train, seed=0):
        self.recs, self.train, self.rng = recs, train, np.random.default_rng(seed)
        self.imgs = [stretch(cv2.imread(f"{IMG_DIR}/{r['stem']}.png", cv2.IMREAD_GRAYSCALE)) for r in recs]
        self.masks = [soft_mask(*r["fit"]) for r in recs]

    def __len__(self):
        return len(self.recs) * (4 if self.train else 1)

    def __getitem__(self, i):
        i %= len(self.recs)
        img, m = self.imgs[i], self.masks[i]
        if self.train:
            img, m = augment(img, m, self.rng)
        return torch.from_numpy(np.ascontiguousarray(img))[None], torch.from_numpy(np.ascontiguousarray(m))[None]


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        r = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)            # /2, 64
        self.pool, self.l1, self.l2, self.l3, self.l4 = r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4
        def up(cin, cskip, cout):
            return nn.Sequential(nn.Conv2d(cin + cskip, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(True),
                                 nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(True))
        self.d4, self.d3, self.d2, self.d1 = up(512, 256, 256), up(256, 128, 128), up(128, 64, 64), up(64, 64, 32)
        self.d0 = up(32, 1, 16)
        self.head = nn.Conv2d(16, 1, 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        z = (x.repeat(1, 3, 1, 1) - self.mean) / self.std
        s0 = self.stem(z)
        s1 = self.l1(self.pool(s0))
        s2 = self.l2(s1)
        s3 = self.l3(s2)
        s4 = self.l4(s3)
        cat = lambda a, b: torch.cat([F.interpolate(a, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1)
        y = self.d4(cat(s4, s3))
        y = self.d3(cat(y, s2))
        y = self.d2(cat(y, s1))
        y = self.d1(cat(y, s0))
        y = self.d0(cat(y, x))
        return self.head(y)


def boundary_line(prob, tol=1.0, iters=300):
    """prob [H, W] of 'below horizon' -> (a, c, per-column boundary). Per column: the 0.5 crossing at the top
    of the sea run connected to the bottom (sub-pixel, linear interpolation); line: RANSAC (inliers within
    tol px) + least squares on the inliers. (The earlier sum-of-probabilities boundary was pulled by
    uncertain probabilities in a saturated sky.)"""
    Hh, Ww = prob.shape
    yb = np.full(Ww, np.nan)
    for x in range(Ww):
        col = prob[:, x]
        below = col > 0.5
        if not below[-1]:
            continue
        idx = np.flatnonzero(~below)
        if not idx.size:
            yb[x] = 0.0
            continue
        y0 = idx[-1]
        yb[x] = y0 + 0.5 + (0.5 - col[y0]) / (col[y0 + 1] - col[y0] + 1e-6)
    X = np.arange(Ww) + 0.5            # column centres, continuous image coordinates (the labels' convention)
    ok = ~np.isnan(yb)
    if ok.sum() < 20:
        return 0.0, float(Hh / 2), yb
    Xo, Yo = X[ok], yb[ok]
    rng = np.random.default_rng(0)
    best = None
    for _ in range(iters):
        i, j = rng.choice(len(Xo), 2, replace=False)
        a = (Yo[j] - Yo[i]) / (Xo[j] - Xo[i])
        inl = np.abs(Yo - (a * Xo + Yo[i] - a * Xo[i])) <= tol
        if best is None or inl.sum() > best.sum():
            best = inl
    a, c = np.polyfit(Xo[best], Yo[best], 1)
    return float(a), float(c), yb


@torch.no_grad()
def predict(model, gray, device):
    x = torch.from_numpy(stretch(gray))[None, None].to(device)
    p = torch.sigmoid(model(x))
    p = (p + torch.sigmoid(model(x.flip(-1))).flip(-1)) / 2           # flip TTA
    return boundary_line(p[0, 0].float().cpu().numpy())


def line_err(f, g, xs=np.linspace(0, W - 1, 33)):
    return float(np.mean([abs((f[0] * x + f[1]) - (g[0] * x + g[1])) for x in xs]))


def hash_fold(v, n):
    return int.from_bytes(v.encode(), "little") % n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--nfold", type=int, default=5)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--predict_only", action="store_true", help="load the saved fold model, rewrite predictions")
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda"
    recs = [json.loads(l) for l in open(LABELS)]
    recs = [r for r in recs if r["status"] == "ok"]
    queue = {json.loads(l)["file"].rsplit(".", 1)[0]: json.loads(l) for l in open("gt/ir1000_queue.jsonl")}
    # video-grouped K-fold over ALL labelled images (58 of the 65 test videos also occur in train/val, so the
    # fixed test split is not video-independent); every image is predicted by the fold model that never saw
    # its video
    vid = lambda st: queue[st]["video"]
    vids = sorted({vid(r["stem"]) for r in recs})
    rng = random.Random(0)                                       # fold assignment independent of the seed
    order = vids[:]
    rng.shuffle(order)
    fold_of = {v: k % args.nfold for k, v in enumerate(order)}
    tr = [r for r in recs if fold_of[vid(r["stem"])] != args.fold]
    ev = [r for r in recs if fold_of[vid(r["stem"])] == args.fold]
    print(f"fold {args.fold}/{args.nfold}: train {len(tr)} images, eval {len(ev)} images "
          f"({sum(fold_of[v] == args.fold for v in vids)} videos)", flush=True)
    model = UNet().to(device)
    if args.predict_only:
        model.load_state_dict(torch.load(f"checkpoints/horizon/fold{args.fold}_seed{args.seed}.pt"))
        args.epochs = 0
    dl = torch.utils.data.DataLoader(Data(tr, True, args.seed), batch_size=8, shuffle=True, num_workers=4,
                                     drop_last=True, persistent_workers=True)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=max(1, args.epochs * len(dl)), pct_start=0.1)
    for ep in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        for x, m in dl:
            x, m = x.to(device), m.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = model(x)
            logit = logit.float()
            # BCE + column-boundary L1 (sum of probabilities = boundary row)
            loss = F.binary_cross_entropy_with_logits(logit, m) + \
                0.01 * (torch.sigmoid(logit).sum(2) - m.sum(2)).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        if ep % 5 == 0 or ep == args.epochs:
            model.eval()
            e = [line_err(predict(model, cv2.imread(f"{IMG_DIR}/{r['stem']}.png", 0), device)[:2], r["fit"]) for r in ev]
            print(f"epoch {ep} loss {tot / len(dl):.4f}  held-out fold mean|dy|: "
                  f"median {np.median(e):.2f}  mean {np.mean(e):.2f}  <=1px {np.mean(np.array(e) <= 1):.2f}  "
                  f"<=2px {np.mean(np.array(e) <= 2):.2f}  >5px {np.mean(np.array(e) > 5):.2f}", flush=True)
    os.makedirs("checkpoints/horizon", exist_ok=True)
    os.makedirs("results/horizon", exist_ok=True)
    if not args.predict_only:
        torch.save(model.state_dict(), f"checkpoints/horizon/fold{args.fold}_seed{args.seed}.pt")
    model.eval()
    # predict every image whose video is in this fold (videos without labels -> fold by hash)
    # every train / val / test image (the tier-B population is defined relative to this horizon)
    stems = sorted({im["file_name"].rsplit(".", 1)[0] for sp in ("train", "val", "test")
                    for im in json.load(open(f"ir_detector/annotations/ir1000_{sp}.json"))["images"]})
    mine = [st for st in stems if fold_of.get(vid(st), hash_fold(vid(st), args.nfold)) == args.fold]
    labelled = {r["stem"] for r in recs}
    with open(f"results/horizon/pred_fold{args.fold}_seed{args.seed}.jsonl", "w") as f:
        for st in mine:
            a, c, _ = predict(model, cv2.imread(f"{IMG_DIR}/{st}.png", 0), device)
            f.write(json.dumps({"stem": st, "hz": [round(a, 5), round(c, 3)], "labelled": st in labelled}) + "\n")
    print(f"-> results/horizon/pred_fold{args.fold}_seed{args.seed}.jsonl ({len(mine)} images)")

if __name__ == "__main__":
    main()
