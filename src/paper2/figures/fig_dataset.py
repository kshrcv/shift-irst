"""Fig. dataset (2026-11-29): composition of YU-IR1K and YU-IRX and how they differ from public IRSTD benchmarks.

(a) YU-IR1K full frames with all vessel boxes and the hand-labelled horizon.
(b) YU-IRX full frames with every labelled detector-uncertain candidate, coloured by class.
(c) YU-IRX candidate gallery: class x n_sig regime (crop 96x48 px around the candidate, contrast-stretched).
(d) YU-IRX class composition per n_sig regime (counts as in Section 4).
(e) Properties compared with public benchmarks (as stated in Section 4 "Public benchmarks" and Section 5 MassMIND).

Inputs: /hdd10TB/datasets/IR1000/{gt.jsonl,img/}, gt/horizon_lines.jsonl, results/far_inputs/cv_manifest.jsonl.
Run from the repo root: python paper2/figures/fig_dataset.py
"""
import collections
import json
import os
import random
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
import pstyle as S  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
IRK = "/hdd10TB/datasets/IR1000"
OUT = os.path.join(ROOT, "paper2", "figures", "fig_dataset")

IRK_FRAMES = ["037777", "034297", "004117", "072012"]
IRX_FRAMES = [("V1", "f027900"), ("V3", "f003300"), ("V5", "f005400"), ("V6", "f000300")]
CLS = ["vessel", "land_clutter", "sea_clutter", "sky_clutter", "other_object"]
CLS_NAME = {"vessel": "vessel", "land_clutter": "land clutter", "sea_clutter": "sea clutter",
            "sky_clutter": "sky clutter", "other_object": "other object"}
CCOL = {"vessel": S.GREEN, "land_clutter": S.RED, "sea_clutter": S.DET, "sky_clutter": S.MAG,
        "other_object": S.ORANGE}
HZC = S.CYAN
REG = ["$n_\\mathrm{sig}\\leq12$", "13–30", "$>30$"]


def reg(n):
    return 0 if n <= 12 else (1 if n <= 30 else 2)


# ------------------------------------------------------------------ data
man = [json.loads(l) for l in open(f"{ROOT}/results/far_inputs/cv_manifest.jsonl")]
M = [r for r in man if r["data"] == "moredb"]
vorder = [v for v, _ in collections.Counter(r["video"] for r in M).most_common()]   # V1..V7 as in Table per-video
vname = {v: f"V{i + 1}" for i, v in enumerate(vorder)}
byframe = collections.defaultdict(list)
for r in M:
    byframe[(vname[r["video"]], os.path.splitext(os.path.basename(r["file"]))[0])].append(r)

gt = {os.path.splitext(json.loads(l)["file"])[0]: json.loads(l) for l in open(f"{IRK}/gt.jsonl")}
hz = {}
for l in open(f"{ROOT}/gt/horizon_lines.jsonl"):
    d = json.loads(l)
    if d.get("status") == "ok":
        hz[d["stem"]] = d["fit"]

S.setup(7)
W, H = 7.0, 6.55
P = S.Fig(W, H)
fig = P.fig


def fx(v):  # inches -> figure fraction
    return v / W


def fy(v):
    return v / H


def show_frame(ax, path, boxes, line, kind="irk"):
    im = np.asarray(Image.open(path).convert("L"))
    ax.imshow(im, cmap="gray", vmin=0, vmax=255, interpolation="bilinear")
    a, c = line
    ax.plot([0, 639], [c, a * 639 + c], color=HZC, lw=0.6, ls=(0, (4, 2)))
    for b, col in boxes:
        x0, y0, x1, y1 = b
        ax.add_patch(S.plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=col, lw=0.6))
    ax.set_xlim(0, 640); ax.set_ylim(480, 0); ax.axis("off")


# ------------------------------------------------------------------ (a) and (b): full frames
top_h, gap = 1.70, 0.08
ya = H - top_h - 0.02
yb = ya - top_h - gap
P.card(0.01 / W, ya / H, 1 - 0.02 / W, top_h / H, "a", "YU-IR1K: 1,248 full frames, 160 videos",
       "all 3,640 vessels boxed (green); hand-labelled horizon (dashed); 6,752 candidates, 253 vessels",
       kind=1, novel=True)
P.card(0.01 / W, yb / H, 1 - 0.02 / W, top_h / H, "b", "YU-IRX: 7 unseen videos, 912 detector-uncertain candidates",
       "all candidates class-labelled, checked against visible-band video",
       kind=4, novel=True)
fw = (W - 0.02 - 5 * 0.1) / 4
fh = fw * 0.75
for i, stem in enumerate(IRK_FRAMES):
    g = gt[stem]
    ax = fig.add_axes([fx(0.11 + i * (fw + 0.1)), fy(ya + 0.06), fx(fw), fy(fh)])
    show_frame(ax, f"{IRK}/img/{stem}.png", [(b["bbox_px"], S.GREEN) for b in g["boxes"]], hz[stem])
for i, key in enumerate(IRX_FRAMES):
    rs = byframe[key]
    ax = fig.add_axes([fx(0.11 + i * (fw + 0.1)), fy(yb + 0.06), fx(fw), fy(fh)])
    show_frame(ax, f"{ROOT}/{rs[0]['file']}", [(r["box"], CCOL[r["cls"]]) for r in rs], rs[0]["hz"])
    ax.text(8, 10, key[0], color="white", fontsize=6, weight="bold", va="top")
# class legend in (b) title row
lx = 3.55
for k in CLS:
    fig.patches.append(S.plt.Rectangle((fx(lx), fy(yb + top_h - 0.365)), fx(0.1), fy(0.07), transform=P.F,
                                       fill=False, ec=CCOL[k], lw=1.0))
    P.text(fx(lx + 0.13), fy(yb + top_h - 0.33), CLS_NAME[k], fontsize=5.8)
    lx += 0.13 + 0.043 * len(CLS_NAME[k]) + 0.1

# ------------------------------------------------------------------ (c) gallery
bot_h = yb - gap - 0.01
gw = 3.35
P.card(0.01 / W, 0.01 / H, gw / W, bot_h / H, "c", "YU-IRX candidates by class and signal pixels",
       "96×48-px window, contrast-stretched; brackets mark the candidate", kind=4)
rng = random.Random(3)


def ok(r):
    x0, y0, x1, y1 = r["box"]
    return x0 > 30 and x1 < 610 and y0 > 20 and y1 < 460


def crop(r):
    im = np.asarray(Image.open(f"{ROOT}/{r['file']}").convert("L")).astype(float)
    x0, y0, x1, y1 = r["box"]
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w = max(96.0, 1.5 * (x1 - x0), 3.0 * (y1 - y0)); h = w / 2
    X0 = int(np.clip(round(cx - w / 2), 0, 640 - w)); Y0 = int(np.clip(round(cy - h / 2), 0, 480 - h))
    c = im[Y0:Y0 + int(h), X0:X0 + int(w)]
    lo, hi = np.percentile(c, [1, 99.5])
    return np.clip((c - lo) / (hi - lo + 1e-6), 0, 1), (x0 - X0, y0 - Y0, x1 - X0, y1 - Y0), int(w), int(h)


lab_w, cw = 0.72, (gw - 0.72 - 0.1) / 3
ch = cw / 2
cnt = collections.Counter((r["cls"], reg(r["npix"])) for r in M)
y_top = bot_h - 0.5
for j in range(3):
    P.text(fx(0.01 + lab_w + j * cw + cw / 2), fy(y_top + 0.06), REG[j], ha="center", fontsize=6.2)
for i, k in enumerate(CLS):
    yy = y_top - (i + 1) * (ch + 0.035)
    P.text(fx(0.09), fy(yy + ch / 2), CLS_NAME[k], color=CCOL[k], weight="bold", fontsize=6.2)
    for j in range(3):
        allp = [r for r in M if r["cls"] == k and reg(r["npix"]) == j]
        pool = [r for r in allp if ok(r)] or [r for r in allp if not (r["box"][1] > 430 and r["box"][0] < 90)]
        pool.sort(key=lambda r: r["id"]); rng.shuffle(pool)
        ax = fig.add_axes([fx(0.01 + lab_w + j * cw + 0.015), fy(yy), fx(cw - 0.03), fy(ch)])
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color(CCOL[k]); s.set_lw(0.8)
        ax.text(1.0, 1.0, f"n={cnt[(k, j)]}", transform=ax.transAxes, ha="right", va="top", fontsize=5.2,
                color="white", bbox=dict(boxstyle="square,pad=0.15", fc="black", ec="none", alpha=0.55))
        if not pool:
            continue
        c, (bx0, by0, bx1, by1), w, h = crop(pool[0])
        ax.imshow(c, cmap="gray", interpolation="nearest", extent=(0, w, h, 0))
        m = 3; L = max(3, 0.3 * min(bx1 - bx0, by1 - by0) + 3)
        for (px, py, dx, dy) in [(bx0 - m, by0 - m, 1, 1), (bx1 + m, by0 - m, -1, 1),
                                 (bx0 - m, by1 + m, 1, -1), (bx1 + m, by1 + m, -1, -1)]:
            ax.plot([px, px + dx * L], [py, py], color=S.ORANGE if k != "other_object" else S.CYAN, lw=0.7)
            ax.plot([px, px], [py, py + dy * L], color=S.ORANGE if k != "other_object" else S.CYAN, lw=0.7)
        ax.set_xlim(0, w); ax.set_ylim(h, 0)

# ------------------------------------------------------------------ (d) composition
rx = 0.01 + gw + 0.08
rw = W - rx - 0.01
dh = 1.35
P.card(rx / W, (bot_h - dh + 0.01) / H, rw / W, dh / H, "d", "YU-IRX composition per regime",
       "clutter outnumbers vessels only among resolved candidates", kind=4)
ax = P.ax_in(rx / W, (bot_h - dh + 0.01) / H, rw / W, dh / H, ml=0.62, mb=0.3, mr=0.12, mt=0.42)
left = np.zeros(3)
for k in CLS:
    v = np.array([cnt[(k, j)] for j in range(3)])
    ax.barh(range(3), v, left=left, color=CCOL[k], height=0.62, ec="white", lw=0.4)
    left += v
for j in range(3):
    nv = cnt[("vessel", j)]
    ax.text(left[j] + 8, j, f"{left[j]:.0f} ({100 * nv / left[j]:.0f}% vessel)", va="center", fontsize=5.6,
            color=S.INK)
ax.set_yticks(range(3)); ax.set_yticklabels(REG); ax.invert_yaxis()
ax.set_xlim(0, 860); ax.set_xlabel("candidates", fontsize=6.2, labelpad=1)
S.style_ax(ax, grid="x")

# ------------------------------------------------------------------ (e) comparison matrix
eh = bot_h - dh - 0.06
P.card(rx / W, 0.01 / H, rw / W, eh / H, "e", "What the task needs, by dataset", "", kind="n")
cols = ["NUAA-\nSIRST", "NUDT-\nSIRST", "IRSTD-\n1K", "Mass-\nMIND", "YU-\nIR1K", "YU-\nIRX"]
rows = ["sea horizon in frame", "native frames, known FoV", "known camera height",
        "candidate labels (vessel/clutter)", "video sequences", "horizon labels"]
Y, N, Pp = "✓", "✗", "◐"
tab = [[Pp, N, N, Pp, Y, Y],      # NUAA <=3/48; NUDT synthetic; IRSTD-1K 0/48; MassMIND 7% of frames
       [N, N, N, Y, Y, Y],        # SIRST cropped/resized; MassMIND 75 deg published
       [N, N, N, N, Y, Y],        # MassMIND height not published
       [N, N, N, N, Y, Y],        # SIRST target masks only; MassMIND object masks only
       [N, N, N, N, Y, Y],        # single frames; MassMIND frames carry no sequence information
       [N, N, N, Pp, Y, Y]]       # MassMIND horizon derivable from sky/water masks
x0e, cwid = rx + 1.5, (rw - 1.5 - 0.08) / 6
ytop = eh - 0.36
for j, c in enumerate(cols):
    P.text(fx(x0e + (j + 0.5) * cwid), fy(ytop), c, ha="center", fontsize=5.4, linespacing=1.0,
           weight="bold" if j >= 4 else "normal", color=S.ST[4][2] if j >= 4 else S.INK)
rh = (ytop - 0.22 - 0.08) / len(rows)
for i, rname in enumerate(rows):
    yy = ytop - 0.24 - i * rh
    P.text(fx(rx + 0.08), fy(yy), rname, fontsize=5.7)
    for j in range(6):
        s = tab[i][j]
        col = S.GREEN if s == Y else (S.ORANGE if s == Pp else "#b8bfc9")
        P.text(fx(x0e + (j + 0.5) * cwid), fy(yy), s, ha="center", fontsize=7, color=col, weight="bold")
fig.patches.append(S.plt.Rectangle((fx(x0e + 4 * cwid), fy(0.06)), fx(2 * cwid), fy(ytop + 0.17 - 0.06),
                                   transform=P.F, fill=True, fc=S.ST[4][0], ec="none", zorder=-4))

P.save(OUT)
print("saved", OUT)
