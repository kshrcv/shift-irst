"""Overview figure with real data (2026-11-11): one YU-IRX frame (V1 f006900) through every stage.

Candidate 1 (vessel, 8 signal px) takes the physical branch; candidate 2 (land clutter, 99 px) the visual branch.
Sources: detections results/moredb/dets.jsonl; horizon probability = 5-fold U-Net ensemble (overview_horizon_f006900.npz,
same procedure as video_scan.horizon); signal pixels = eval_far_pixels.npix; measurements cv_manifest.jsonl;
p from results/far_vlm_cv/fold*_{full,notext}.jsonl; explanation and support from results/far_hybrid/answers.jsonl;
SCTransNet /hdd10TB/irstd_sota/out/SCTransNet/cand_scores.jsonl.
  conda activate vlm_gpu; cd IRfoundation; python paper2/figures/fig_overview.py
"""
import glob
import json
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from scipy.ndimage import median_filter

sys.path.insert(0, ".")
from video_far_recall import clipped_std  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42, "mathtext.fontset": "dejavusans"})
BLUE, ORANGE, AQUA, RED, INK, MUTED, GREEN = "#2a78d6", "#eb6834", "#1baf7a", "#c8312b", "#0b0b0b", "#52514e", "#008300"
CYAN, MAG = "#00c8e6", "#d633b8"
GREYBOX, BLUEBOX = "#f1f0ec", "#e8f0fb"

FR = "results/moredb/frames/V1/f006900.png"
C1 = "V1_f006900_233_245_243_253_det"   # vessel, 8 px
C2 = "V1_f006900_249_244_269_254_det"   # land clutter, 99 px
ROWS = {json.loads(l)["id"]: json.loads(l) for l in open("results/far_inputs/cv_manifest.jsonl")}
r1, r2 = ROWS[C1], ROWS[C2]
img = cv2.imread(FR, 0).astype(float)
DET = {json.loads(l)["frame"]: json.loads(l) for l in open("results/moredb/dets.jsonl")}[FR]
HZ = np.load("paper2/figures/overview_horizon_f006900.npz")
a_h, c_h = float(HZ["a"]), float(HZ["c"])


def load(c):
    P = {}
    for f in glob.glob(f"results/far_vlm_cv/fold[0-4]_{c}.jsonl"):
        for l in open(f):
            o = json.loads(l); P[o["id"]] = o["p_vessel"]
    return P


PF, PI = load("full"), load("notext")
ANS = {json.loads(l)["id"]: json.loads(l) for l in open("results/far_hybrid/answers.jsonl")}
SCT = {json.loads(l)["id"]: json.loads(l)["score_max"] for l in open("/hdd10TB/irstd_sota/out/SCTransNet/cand_scores.jsonl")}
cands = [r for r in ROWS.values() if r["key"] == "V1_f006900"]

fig = plt.figure(figsize=(7.2, 6.3))
F = fig.transFigure


def block(x, y, w, h, title, novel=False):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.01", transform=F,
                                      fc=BLUEBOX if novel else GREYBOX, ec=BLUE if novel else "#c9c8c2",
                                      lw=1.1 if novel else 0.6, zorder=-5))
    fig.text(x + 0.01, y + h - 0.02, title, fontsize=7.6, weight="bold", color=INK, va="center")
    if novel:
        fig.text(x + w - 0.008, y + h - 0.02, "this work", fontsize=5.6, color="white", va="center", ha="right",
                 bbox=dict(boxstyle="round,pad=0.25", fc=BLUE, ec="none"))


def txt(x, y, s, **k):
    k.setdefault("fontsize", 6.4); k.setdefault("color", INK); k.setdefault("va", "top")
    fig.text(x, y, s, **k)


def arrow(p0, p1, c=MUTED, lw=1.2, cs="arc3"):
    fig.patches.append(FancyArrowPatch(p0, p1, transform=F, arrowstyle="-|>", mutation_scale=9, lw=lw, color=c,
                                       connectionstyle=cs))


def imax(rect, im, extent=None, cmap="gray", vmin=None, vmax=None):
    ax = fig.add_axes(rect)
    ax.imshow(im, cmap=cmap, extent=extent, vmin=vmin, vmax=vmax, interpolation="nearest", aspect="auto")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(MUTED); s.set_linewidth(0.5)
    return ax


def boxp(ax, b, c, lw=0.9, ls="-"):
    ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=c, lw=lw, ls=ls))


def tag(ax, b, s, c, dy=-3):
    ax.text(b[0], b[1] + dy, s, color=c, fontsize=6.5, weight="bold", va="bottom", ha="left")


# =============================== row 1 =====================================================
Y1, H1 = 0.575, 0.415
# ---- 1 detection
block(0.008, Y1, 0.236, H1, "1  Detection")
X0, X1_, Ya, Yb = 150, 470, 190, 300
ax = imax([0.018, Y1 + 0.185, 0.216, 0.19], img[Ya:Yb, X0:X1_], extent=(X0, X1_, Yb, Ya))
for b, s in zip(DET["boxes"], DET["scores"]):
    if s >= 0.42:
        boxp(ax, b, CYAN)
for r in cands:
    boxp(ax, r["box"], ORANGE, lw=0.6, ls=(0, (2, 1)))
boxp(ax, r1["box"], ORANGE, lw=1.2); tag(ax, r1["box"], "1", ORANGE)
boxp(ax, r2["box"], MAG, lw=1.2); tag(ax, [r2["box"][2] - 2, r2["box"][1]], "2", MAG)
ax.set_xlim(X0, X1_); ax.set_ylim(Yb, Ya)
txt(0.018, Y1 + 0.175, "RT-DETR; cyan: accepted (≥ 0.42);\norange: uncertain (0.1–0.42),\nsent to the verifier", color=MUTED, fontsize=6)
txt(0.018, Y1 + 0.115,
    f"detector score  1: {r1['score']:.2f}  2: {r2['score']:.2f}\n"
    f"SCTransNet      1: {SCT[C1]:.2f}  2: {SCT[C2]:.2f}\n"
    "saliency ranks clutter 2\nabove vessel 1", color=RED, fontsize=6)

# ---- 2 horizon network
block(0.252, Y1, 0.236, H1, "2  Sea horizon")
prob = HZ["prob"]
ax = imax([0.262, Y1 + 0.185, 0.216, 0.19], img[Ya:Yb, X0:X1_], extent=(X0, X1_, Yb, Ya))
ax.imshow(np.ma.masked_less(prob[Ya:Yb, X0:X1_], 0.5), cmap="Blues", alpha=0.35, extent=(X0, X1_, Yb, Ya),
          vmin=0, vmax=1.4, aspect="auto")
xs = np.arange(X0, X1_)
yb = HZ["yb"][X0:X1_]
ax.plot(xs[::6] + 0.5, yb[::6], ".", ms=1.6, color="#ffd34d")
ax.plot([X0, X1_], [a_h * X0 + c_h, a_h * X1_ + c_h], color=AQUA, lw=1.0)
ax.set_xlim(X0, X1_); ax.set_ylim(Yb, Ya)
txt(0.262, Y1 + 0.175, "U-Net: P(below horizon) (blue);\ncolumn boundaries (yellow)\n→ RANSAC line (green)", color=MUTED, fontsize=6)
txt(0.262, Y1 + 0.095, "median error 1.07 px\n(gradient baseline 2.43 px)", color=INK, fontsize=6)

# ---- 3 target information
block(0.496, Y1, 0.236, H1, "3  Target information $n_\\mathrm{sig}$")


def residual(r):
    x1, y1, x2, y2 = [int(round(v)) for v in r["box"]]
    w = x2 - x1
    Y1_, Y2_ = y1 - 12, y2 + 12
    X1r, X2r = max(0, x1 - 4 * w - 20), min(640, x2 + 4 * w + 20)
    sub = img[Y1_:Y2_, X1r:X2r]
    res = sub - median_filter(sub, size=(1, max(41, 4 * w) | 1), mode="reflect")
    s = clipped_std(res)
    inner = res[y1 - Y1_:y2 - Y1_, x1 - X1r:x2 - X1r]
    pol = 1.0 if inner.max() >= -inner.min() else -1.0
    m = np.zeros_like(res, bool)
    m[y1 - Y1_:y2 - Y1_, x1 - X1r:x2 - X1r] = pol * inner > 3 * s
    return res, m, (X1r, Y1_), s


for k, (r, c, lab) in enumerate(((r1, ORANGE, "1"), (r2, MAG, "2"))):
    res, m, (ox, oy), s = residual(r)
    cx = int((r["box"][0] + r["box"][2]) / 2) - ox
    cy = int((r["box"][1] + r["box"][3]) / 2) - oy
    sl = res[max(0, cy - 14):cy + 14, max(0, cx - 24):cx + 24]
    ms = m[max(0, cy - 14):cy + 14, max(0, cx - 24):cx + 24]
    axr = imax([0.506 + k * 0.112, Y1 + 0.215, 0.102, 0.14], sl, cmap="gray", vmin=-3 * s, vmax=8 * s)
    rgba = np.zeros(ms.shape + (4,)); rgba[ms] = matplotlib.colors.to_rgba(RED, 0.9)
    axr.imshow(rgba, interpolation="nearest", aspect="auto")
    axr.set_title(f"{lab}: $n_\\mathrm{{sig}}$ = {r['npix']}", fontsize=6.8, pad=2, color=c, weight="bold")
txt(0.506, Y1 + 0.175, "row-detrended residual;\nred: pixels above 3σ in the box", color=MUTED, fontsize=6)
txt(0.506, Y1 + 0.115,
    "1: 8 px, low information:\n   the target alone cannot decide\n2: 99 px, resolved target",
    color=INK, fontsize=6)

# ---- 4 physical relations
block(0.740, Y1, 0.252, H1, "4  Physical relations", novel=True)
bx = r1["box"]; cx = (bx[0] + bx[2]) / 2
xa, xb, ya, yb_ = int(cx - 30), int(cx + 30), 232, 262
ax = imax([0.750, Y1 + 0.235, 0.232, 0.125], img[ya:yb_, xa:xb], extent=(xa, xb, yb_, ya))
ax.plot([xa, xb], [a_h * xa + c_h, a_h * xb + c_h], color=AQUA, lw=0.9, ls=(0, (4, 2)))
boxp(ax, bx, ORANGE, lw=1.1)
yh = a_h * cx + c_h
ax.annotate("", xy=(bx[2] + 3, bx[3]), xytext=(bx[2] + 3, yh),
            arrowprops=dict(arrowstyle="<->", color="#ffd34d", lw=0.9, shrinkA=0, shrinkB=0))
ax.text(bx[2] + 5, (bx[3] + yh) / 2, "Δy 3.9 px", color="#ffd34d", fontsize=6.3, va="center")
ax.set_xlim(xa, xb); ax.set_ylim(yb_, ya)
m1 = r1["meas"]
L1 = m1["w"] * 25 / 640 * np.pi / 180 * m1["range_m"]
txt(0.750, Y1 + 0.225,
    "candidate 1, camera geometry:\n"
    f"• base {m1['dy']:.1f} px below horizon:\n   on the sea surface\n"
    f"• range R ≈ {m1['range_m'] / 1000:.2f} km (h = 5 m)\n"
    f"• L ≈ {L1:.0f} m, H ≈ {m1['height_m']:.0f} m: vessel-sized\n"
    f"• coast band +{m1['hz_band_step']:.0f} grey levels\n"
    f"• {m1['n_detections_near']} confident detection nearby",
    color=INK, linespacing=1.3, fontsize=6)
txt(0.750, Y1 + 0.06, "metric, sub-token resolution,\nsame law in every sea scene", color=BLUE, fontsize=6)

# =============================== row 2 =====================================================
Y2, H2 = 0.01, 0.55
# ---- 5 information gate
block(0.008, Y2, 0.33, H2, "5  Information gate", novel=True)
fig.text(0.173, Y2 + H2 - 0.065, "$n_\\mathrm{sig} \\leq \\tau_n = 65$ ?", ha="center", va="center", fontsize=8.5, weight="bold",
         bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=BLUE, lw=1))
for k, (r, c, lab, br, text_on) in enumerate(((r1, ORANGE, "1", "yes → physical", True),
                                               (r2, MAG, "2", "no → visual", False))):
    x0 = 0.018 + k * 0.163
    txt(x0, Y2 + H2 - 0.10, f"{lab}: {br}", color=c, weight="bold", fontsize=6.6)
    ctx = cv2.cvtColor(cv2.imread(f"results/far_inputs/moredb/{r['id']}_context.png"), cv2.COLOR_BGR2RGB)
    det = cv2.cvtColor(cv2.imread(f"results/far_inputs/moredb/{r['id']}_detail.png"), cv2.COLOR_BGR2RGB)
    imax([x0, Y2 + 0.33, 0.148, 0.075], ctx)
    imax([x0, Y2 + 0.25, 0.148, 0.07], det)
    txt(x0, Y2 + 0.245, "wide + magnified crop", color=MUTED, fontsize=5.8)
    if text_on:
        txt(x0, Y2 + 0.215,
            "+ evidence text:\nT: 8 signal px (low info.)\nG: Δy 3.9 px, R 1.3 km,\n    L 9 m, H 7 m\nB: coast band +32\nR: 1 detection nearby\nD: score 0.25",
            fontsize=5.9, color=INK, linespacing=1.3,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=ORANGE, lw=0.7))
    else:
        txt(x0, Y2 + 0.215, "images only:\nthe evidence text is\ndropped; a resolved\ntarget is judged by\nits appearance",
            fontsize=5.9, color=INK, linespacing=1.3,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=MAG, lw=0.7))
txt(0.018, Y2 + 0.045, "one set of LoRA weights serves both branches\n(text dropout during training)",
    color=BLUE, fontsize=6.2)

# ---- 6 verifier output
block(0.346, Y2, 0.27, H2, "6  VLM verifier", novel=True)
axb = fig.add_axes([0.40, Y2 + 0.225, 0.19, 0.22])
vals = [(PF[C1], PI[C1]), (PI[C2], PF[C2])]
lab_y = [1, 0]
for yy, (used, other), c in zip(lab_y, vals, (ORANGE, MAG)):
    axb.barh(yy + 0.18, used, 0.32, color=BLUE)
    axb.barh(yy - 0.18, other, 0.32, color="white", ec=MUTED, hatch="////", lw=0.6)
    axb.text(used + 0.03, yy + 0.18, f"{used:.2f}", va="center", fontsize=6.6, color=BLUE, weight="bold")
    axb.text(other + 0.03, yy - 0.18, f"{other:.2f}", va="center", fontsize=6.3, color=MUTED)
axb.axvline(0.5, color=MUTED, lw=0.6, ls=":")
axb.set_yticks(lab_y); axb.set_yticklabels(["1 vessel", "2 land\nclutter"], fontsize=6.6)
axb.get_yticklabels()[0].set_color(ORANGE); axb.get_yticklabels()[1].set_color(MAG)
axb.set_xlim(0, 1.15); axb.set_xticks([0, 0.5, 1]); axb.tick_params(labelsize=6, length=2)
for s in ("top", "right"):
    axb.spines[s].set_visible(False)
from matplotlib.patches import Patch  # noqa: E402
axb.legend(handles=[Patch(fc=BLUE, label="branch chosen by the gate"),
                    Patch(fc="white", ec=MUTED, hatch="////", label="other branch (not used)")],
           fontsize=5.8, frameon=False, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=1)
txt(0.356, Y2 + 0.19,
    "1 accepted (0.78) only with the physical\n   relations; images alone: 0.35 (missed)\n"
    "2 rejected (0.04) only with images alone;\n   with relations: 0.62 (false alarm)",
    color=INK, linespacing=1.35)
txt(0.356, Y2 + 0.085, "both calls are right only because the\ngate picks the branch by $n_\\mathrm{sig}$",
    color=BLUE, weight="bold", fontsize=6.4)

# ---- 7 analyst output
block(0.624, Y2, 0.368, H2, "7  Analyst output, candidate 1", novel=True)
txt(0.634, Y2 + H2 - 0.045,
    "rendered from the measurements:\n"
    "Answer: vessel\n"
    "1 Target: 8 signal px (low info.)\n"
    "2 Geometry: 3.9 px below horizon,\n  on the water at 1.3 km;\n  length 9 m, height 7.4 m\n"
    "3 Plausibility: vessel-sized\n"
    "4 Context: coast band +32 (land is\n  an alternative); 1 detection near\n"
    "5 Motion: 0.25 px/s, not fixed",
    fontsize=5.7, linespacing=1.28, family="DejaVu Sans Mono",
    bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#c9c8c2", lw=0.6))
sup = ANS[C1]["support"]
SH = {"horizon geometry": "geometry G", "target measurements": "target meas. T", "relations": "relations R",
      "horizon background": "background B", "detector confidence": "detector D", "scene image": "scene image",
      "target appearance": "target image"}
items = sorted(sup.items(), key=lambda kv: -kv[1])
axs = fig.add_axes([0.715, Y2 + 0.07, 0.10, 0.23])
for i, (k, v) in enumerate(items):
    axs.barh(-i, v, 0.7, color=BLUE if v >= 0.15 else ("#b9cff0" if v >= 0 else "#f2b8b5"))
axs.set_yticks([-i for i in range(len(items))]); axs.set_yticklabels([SH[k] for k, _ in items], fontsize=5.6)
axs.axvline(0.15, color=BLUE, lw=0.6, ls=":"); axs.axvline(0, color=MUTED, lw=0.5)
axs.set_xlim(-0.2, 0.5); axs.set_xticks([0, 0.4]); axs.tick_params(labelsize=5.4, length=2)
for s_ in ("top", "right"):
    axs.spines[s_].set_visible(False)
axs.set_title("counterfactual basis $s_k$", fontsize=6.2, pad=2)
txt(0.83, Y2 + 0.29, "decisive\n(support ≥ 0.15,\nby removal):\ngeometry +0.43,\ntarget meas. +0.22",
    color=BLUE, fontsize=6.0, linespacing=1.3)
txt(0.83, Y2 + 0.18, "fixed-object flag:\nnot raised (moves)", color=GREEN, fontsize=6.0, linespacing=1.3)
txt(0.83, Y2 + 0.115, "basis computed,\nnot generated", color=INK, fontsize=6.0, linespacing=1.3)

# ---- arrows
for x0, x1 in ((0.244, 0.252), (0.488, 0.496), (0.732, 0.740)):
    arrow((x0 - 0.004, Y1 + 0.30), (x1 + 0.004, Y1 + 0.30))
arrow((0.866, Y1 + 0.002), (0.173, Y2 + H2 - 0.002), c=BLUE, lw=1.3, cs="arc3,rad=0.0")
arrow((0.338 - 0.004, Y2 + 0.30), (0.346 + 0.004, Y2 + 0.30), c=BLUE)
arrow((0.616 - 0.004, Y2 + 0.30), (0.624 + 0.004, Y2 + 0.30), c=BLUE)

fig.savefig("paper2/figures/fig_overview.pdf")
fig.savefig("paper2/figures/fig_overview.png", dpi=200)
print("ok", PF[C1], PI[C1], PF[C2], PI[C2])
