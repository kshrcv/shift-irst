"""Method block diagram (2026-11-18): one YU-IRX frame (V1 f006900) through the five stages.
Real data: frame, detections (results/moredb/dets.jsonl), horizon (overview_horizon_f006900.npz), crops
(results/far_inputs/moredb/*_{context,detail}.png), measurements (cv_manifest), P(vessel) (results/far_vlm_cv),
counterfactual support (results/far_hybrid/answers.jsonl). Islet example = Fig. examples (d).
  conda activate vlm_gpu; cd IRfoundation; python paper2/figures/fig_method.py -> paper2/figures/fig_method.{pdf,png}
"""
import glob
import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42, "mathtext.fontset": "dejavusans"})
MONO = "DejaVu Sans Mono"
INK, MUTED = "#1d2733", "#5b6470"
# stage palette: (fill, edge, title)
ST = {1: ("#eaf3fc", "#4a90d0", "#1f5f99"), 2: ("#f2edfb", "#8a63d2", "#5b35a8"), 3: ("#e7f6f1", "#3aa489", "#16705a"),
      4: ("#fdf1e7", "#e08a3c", "#a2520f"), 5: ("#eaf3fc", "#4a90d0", "#1f5f99")}
CYAN, ORANGE, MAG, RED, GREEN = "#13b5d1", "#ef7d22", "#d1399e", "#d23a32", "#1d9a5b"
GCOL = {"T": "#d1399e", "G": "#2a78d6", "B": "#8d6e3f", "R": "#6b7a8a", "D": "#9aa3ad"}

FR = "results/moredb/frames/V1/f006900.png"
C1 = "V1_f006900_233_245_243_253_det"     # vessel, 8 signal px
C2 = "V1_f006900_249_244_269_254_det"     # land clutter, 99 px
C3 = "V1_f000000_243_242_275_257_det"     # islet, flagged (Fig. examples d)
IN = "results/far_inputs/moredb"
ROWS = {json.loads(l)["id"]: json.loads(l) for l in open("results/far_inputs/cv_manifest.jsonl")}
r1, r2 = ROWS[C1], ROWS[C2]
m1 = r1["meas"]
img = cv2.imread(FR, 0)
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
SUP = ANS[C1]["support"]
p1, p2 = PF[C1], PI[C2]

W, H = 7.2, 3.3
fig = plt.figure(figsize=(W, H))
F = fig.transFigure
AR = W / H


def panel(n, x, w, y=0.10, h=0.80, title="", sub="", novel=False):
    fc, ec, tc = ST[n]
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", transform=F,
                                      fc=fc, ec=ec, lw=1.1, zorder=-5))
    fig.patches.append(Ellipse((x + 0.016, y + h - 0.045), 0.022, 0.022 * AR, transform=F, fc=tc, ec="none"))
    fig.text(x + 0.016, y + h - 0.046, str(n), color="white", fontsize=6.8, weight="bold", ha="center", va="center")
    fig.text(x + 0.032, y + h - 0.045, title, color=tc, fontsize=7.6, weight="bold", va="center")
    if novel:
        fig.text(x + w - 0.012, y + h, "this work", fontsize=5.3, color="white", weight="bold", ha="right",
                 va="center", bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.5", fc=ec, ec="none"))
    if sub:
        fig.text(x + 0.010, y + h - 0.09, sub, color=INK, fontsize=5.8, va="center")


def rbox(x, y, w, h, fc="white", ec="#c9ced6", lw=0.6, r=0.008, z=-3):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", transform=F,
                                      fc=fc, ec=ec, lw=lw, zorder=z))


def arrow(p0, p1, c=MUTED, lw=1.0, ls="-", cs="arc3", ms=7):
    fig.patches.append(FancyArrowPatch(p0, p1, transform=F, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=c,
                                       linestyle=ls, connectionstyle=cs, shrinkA=0, shrinkB=0))


def line(xs, ys, c=MUTED, lw=1.0, ls="-"):
    fig.add_artist(plt.Line2D(xs, ys, transform=F, color=c, lw=lw, ls=ls))


def imax(rect, im, ec="#7d8794", lw=0.6):
    ax = fig.add_axes(rect)
    ax.imshow(im, cmap="gray", interpolation="nearest", aspect="auto")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(ec); s.set_linewidth(lw)
    return ax


def snow(x, y, c="#3d4b5c", s=7.5):
    fig.text(x, y, "❄", color=c, fontsize=s, ha="center", va="center")


def flame(x, y, c="#e0531f", s=0.011):
    v = np.array([(0, 0), (-0.75, 0.05), (-0.7, 0.85), (0.05, 1.5), (0.7, 0.85), (0.75, 0.05), (0, 0), (0, 0)])
    v = np.c_[x + v[:, 0] * s, y - 0.7 * s * AR + v[:, 1] * s * AR]
    codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY]
    fig.patches.append(PathPatch(Path(v, codes), transform=F, fc=c, ec="none"))


def crop(id_, v):
    return cv2.cvtColor(cv2.imread(f"{IN}/{id_}_{v}.png"), cv2.COLOR_BGR2RGB)



def hfrac(wf, aspect):
    return wf * AR / aspect


# ============================================================ 1 detect
X1, W1 = 0.006, 0.148
panel(1, X1, W1, title="Detect", sub="RT-DETR-x \u2744")
x0, x1, ya, yb = 172, 332, 205, 295
iw = W1 - 0.016; ih = hfrac(iw, (x1 - x0) / (yb - ya))
ax = imax([X1 + 0.008, 0.755 - ih, iw, ih], img[ya:yb, x0:x1])
for b, s_ in zip(DET["boxes"], DET["scores"]):
    if s_ >= 0.42:
        ax.add_patch(Rectangle((b[0] - x0, b[1] - ya), b[2] - b[0], b[3] - b[1], fill=False, ec=CYAN, lw=0.9))
for r, c in ((r1, ORANGE), (r2, MAG)):
    b = r["box"]
    ax.add_patch(Rectangle((b[0] - x0 - 1, b[1] - ya - 1), b[2] - b[0] + 2, b[3] - b[1] + 2, fill=False, ec=c, lw=1.1))
ax.text(r1["box"][0] - x0 - 2, r1["box"][1] - ya - 2, "1", color=ORANGE, fontsize=6.5, weight="bold", ha="right")
ax.text(r2["box"][2] - x0 + 1, r2["box"][1] - ya - 2, "2", color=MAG, fontsize=6.5, weight="bold")
ax.set_xlim(0, x1 - x0); ax.set_ylim(yb - ya, 0)
ty = 0.545
for c, s_ in ((CYAN, r"accepted  $s\geq\tau_a$"), (ORANGE, r"uncertain  $\tau_l\leq s<\tau_a$"),
              (MUTED, r"+ residual peaks $z\geq5$")):
    fig.patches.append(Rectangle((X1 + 0.010, ty - 0.012), 0.010, 0.024, transform=F, fill=False, ec=c, lw=1.0,
                                 ls="-" if c != MUTED else (0, (1.5, 1))))
    fig.text(X1 + 0.026, ty, s_, fontsize=5.8, va="center", color=INK)
    ty -= 0.052
rbox(X1 + 0.008, 0.13, W1 - 0.016, 0.24)
fig.text(X1 + W1 / 2, 0.335, r"candidates $c$", fontsize=6.4, ha="center", va="center", weight="bold", color=INK)
fig.text(X1 + W1 / 2, 0.24, "uncertain detections\nand missed peaks;\nclutter here is more\nsalient than vessels",
         fontsize=5.5, ha="center", va="center", color=RED, linespacing=1.2)

# ============================================================ 2 measure
X2, W2 = 0.162, 0.205
panel(2, X2, W2, title="Measure", sub="scene relations, one frame", novel=True)
xa, xb, yc, yd = 200, 280, 222, 267
iw = 0.088; ih = hfrac(iw, (xb - xa) / (yd - yc))
ax = imax([X2 + 0.008, 0.755 - ih, iw, ih], img[yc:yd, xa:xb])
xs = np.array([0, xb - xa]); ax.plot(xs, a_h * (xs + xa) + c_h - yc, color=GREEN, lw=1.0, ls=(0, (3, 1.5)))
b = r1["box"]; ax.add_patch(Rectangle((b[0] - xa, b[1] - yc), b[2] - b[0], b[3] - b[1], fill=False, ec=ORANGE, lw=1.0))
xm = (b[0] + b[2]) / 2 - xa; yh = a_h * (xm + xa) + c_h - yc
ax.annotate("", (xm, b[3] - yc), (xm, yh), arrowprops=dict(arrowstyle="<->", color="#ffd23f", lw=0.8, shrinkA=0, shrinkB=0))
ax.set_xlim(0, xb - xa); ax.set_ylim(yd - yc, 0)
tx = X2 + 0.103
fig.text(tx, 0.755, "horizon U-Net ❄\n+ RANSAC line", fontsize=5.8, va="top", color=INK, linespacing=1.2)
fig.text(tx, 0.685, r"$\Delta y$, $h$, $\delta$ $\to$" + "\n" + r"range $R$, $L$, $H$", fontsize=5.6, va="top",
         color=MUTED, linespacing=1.25)
fig.text(tx, 0.615, r"$n_\mathrm{sig}$: pixels" + "\n" + r"above $3\hat\sigma$", fontsize=5.6, va="top",
         color=MUTED, linespacing=1.25)
EX, EY, EW, EH = X2 + 0.008, 0.13, W2 - 0.016, 0.405
rbox(EX, EY, EW, EH, ec="#c3b6e6")
fig.text(EX + 0.007, EY + EH - 0.03, r"evidence $e(c)$, candidate 1", fontsize=5.8, color=ST[2][2], weight="bold",
         va="center")
L = [("T", f"n_sig = {r1['npix']} -> low info"),
     ("G", f"base {m1['dy']:.1f} px below horizon"),
     ("G", f"R {m1['range_m'] / 1e3:.1f} km, L {m1['w'] * 0.68e-3 * m1['range_m']:.0f} m, H {m1['height_m']:.0f} m"),
     ("B", f"coast band +{m1['hz_band_step']:.0f} grey levels"),
     ("R", f"{m1['n_detections_near']} confident det. nearby"),
     ("D", f"detector score {r1['score']:.2f}")]
yy = EY + EH - 0.078
for g, s_ in L:
    fig.text(EX + 0.013, yy, g, fontsize=5.6, color="white", weight="bold", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.18", fc=GCOL[g], ec="none"))
    fig.text(EX + 0.025, yy, s_, fontsize=5.4, family=MONO, color=INK, va="center")
    yy -= 0.052

# ============================================================ 3 verify
X3, W3 = 0.375, 0.340
panel(3, X3, W3, title="Verify", sub="information-gated VLM verifier", novel=True)
cx, cw = X3 + 0.010, 0.095
wc = crop(C1, "context")[60:260, 120:520]; hc = hfrac(cw, 2.0)
imax([cx, 0.745 - hc, cw, hc], wc)
fig.text(cx + cw / 2, 0.745 - hc - 0.008, r"wide crop $I_\mathrm{ctx}$", fontsize=5.5, ha="center", va="top", color=MUTED)
dc = crop(C1, "detail"); hd = hfrac(cw, dc.shape[1] / dc.shape[0])
yd0 = 0.585 - hd
imax([cx, yd0, cw, hd], dc)
fig.text(cx + cw / 2, yd0 - 0.008, r"magnified $I_\mathrm{det}$ ($\times8$)", fontsize=5.5, ha="center", va="top",
         color=MUTED)
ey0, eh = 0.30, 0.12
rbox(cx, ey0, cw, eh, ec="#c3b6e6")
fig.text(cx + cw / 2, ey0 + eh / 2, r"evidence $e$", fontsize=6.0, ha="center", va="center", color=ST[2][2])
# VLM block
vx, vy, vw, vh = X3 + 0.205, 0.29, 0.058, 0.46
for k, fc_ in ((2, "#bfe3d6"), (1, "#d6efe6")):
    rbox(vx + 0.004 * k, vy - 0.009 * k, vw, vh, fc=fc_, ec=ST[3][1], lw=0.6, z=-4)
rbox(vx, vy, vw, vh, fc="#2f8f75", ec="#1f6b57", lw=0.8, z=-3)
fig.text(vx + vw / 2, vy + vh * 0.62, "Qwen3-VL-8B  ❄", fontsize=6.6, color="white", weight="bold", ha="center",
         va="center", rotation=90)
rbox(vx + 0.006, vy + 0.025, vw - 0.012, 0.075, fc="#fff4e6", ec="#e08a3c", lw=0.7, z=-2)
flame(vx + 0.015, vy + 0.0625, s=0.0065)
fig.text(vx + 0.036, vy + 0.0625, "LoRA", fontsize=5.8, color="#a2520f", weight="bold", ha="center", va="center")
# gate
gx, gy, gs = X3 + 0.158, ey0 + eh / 2, 0.026
fig.patches.append(Polygon([(gx, gy + gs * AR), (gx + gs, gy), (gx, gy - gs * AR), (gx - gs, gy)], closed=True,
                           transform=F, fc="white", ec=INK, lw=1.0))
fig.text(gx, gy, "?", fontsize=9, weight="bold", ha="center", va="center", color=INK)
fig.text(gx, gy + gs * AR + 0.012, r"$n_\mathrm{sig}\leq\tau_n=65$", fontsize=6.0, ha="center", va="bottom", color=INK)
arrow((cx + cw, gy), (gx - gs, gy), c=ST[2][1], lw=1.0)
arrow((gx + gs, gy), (vx, gy), c=ST[3][2], lw=1.1)
fig.text(gx + gs * 0.55, gy + gs * AR * 0.55, "yes", fontsize=5.6, color=ST[3][2], ha="left", va="bottom", weight="bold")
line([gx, gx], [gy - gs * AR, 0.25], c=MUTED)
fig.text(gx - 0.006, 0.262, "no: images\nonly", fontsize=5.4, color=MUTED, ha="right", va="center",
         linespacing=1.15)
for yv in (0.745 - hc / 2, yd0 + hd / 2):
    arrow((cx + cw, yv), (vx, yv), c=MUTED, lw=1.0)
# output
ox = vx + vw + 0.012
arrow((vx + vw + 0.002, vy + vh / 2), (ox + 0.010, vy + vh / 2), c=ST[3][2], lw=1.1)
fig.text(ox + 0.013, vy + vh / 2 + 0.06, "P(vessel)", fontsize=5.8, color=INK, va="center")
fig.text(ox + 0.013, vy + vh / 2 + 0.005, f"1: {p1:.2f}", fontsize=6.2, color=ORANGE, weight="bold", va="center")
fig.text(ox + 0.013, vy + vh / 2 - 0.045, f"2: {p2:.2f}", fontsize=6.2, color=MAG, weight="bold", va="center")
# training strip
rbox(X3 + 0.010, 0.11, W3 - 0.020, 0.12, ec="#a9d9c9")
flame(X3 + 0.021, 0.198, s=0.0065)
fig.text(X3 + 0.030, 0.198, "training: modality dropout", fontsize=5.8, color=ST[3][2], weight="bold", va="center")
fig.text(X3 + 0.030, 0.148, r"one of $I_\mathrm{ctx}$, $I_\mathrm{det}$, $e$ dropped with $\rho=0.15$ each," + "\n"
         "so one set of weights serves both gate branches", fontsize=5.4, color=INK, va="center", linespacing=1.3)

# ============================================================ 4 explain
X4, W4 = 0.725, 0.160
panel(4, X4, W4, title="Explain", sub="auditable answer", novel=True)
fig.text(X4 + 0.010, 0.755, r"basis $s_k$ by input removal", fontsize=5.5, color=INK, va="center")
bax = fig.add_axes([X4 + 0.032, 0.505, W4 - 0.045, 0.22])
keys = [("horizon geometry", "G"), ("target measurements", "T"), ("target appearance", "img"),
        ("horizon background", "B"), ("relations", "R"), ("detector confidence", "D")]
vals = [SUP[k] for k, _ in keys]
bax.barh(range(len(keys))[::-1], vals, height=0.7,
         color=[GCOL.get(g, "#9aa3ad") if v >= 0.15 else "#d5d9de" for (_, g), v in zip(keys, vals)])
bax.axvline(0, color=INK, lw=0.5); bax.axvline(0.15, color=MUTED, lw=0.5, ls=":")
bax.set_yticks(range(len(keys))[::-1]); bax.set_yticklabels([g for _, g in keys], fontsize=5.4)
bax.set_xticks([0, 0.4]); bax.tick_params(axis="x", labelsize=5, length=1.5, pad=1)
bax.tick_params(axis="y", length=0, pad=1)
for s_ in ("top", "right"):
    bax.spines[s_].set_visible(False)
for s_ in ("left", "bottom"):
    bax.spines[s_].set_linewidth(0.5)
bax.set_facecolor("none")
fig.text(X4 + 0.010, 0.445, "steps rendered from $e$;\na generated conclusion\nis kept only if it passes\nthe rule audit",
         fontsize=5.5, color=INK, va="top", linespacing=1.25)
rbox(X4 + 0.008, 0.13, W4 - 0.016, 0.155, ec="#efc39b")
fig.text(X4 + W4 / 2, 0.245, "fixed-object flag", fontsize=5.9, color=ST[4][2], weight="bold", ha="center", va="center")
fig.text(X4 + W4 / 2, 0.185, r"speed $v(c)<v_0$ over $\pm60$ s" + "\nand base on the sea", fontsize=5.4,
         ha="center", va="center", color=INK, linespacing=1.2)

# ============================================================ 5 output
X5, W5 = 0.893, 0.101
panel(5, X5, W5, title="Output", sub="per candidate")
outs = [(C1, "✓ vessel", f"{p1:.2f}", GREEN), (C2, "✗ clutter", f"{p2:.2f}", RED),
        (C3, "? unconfirmed", "", ORANGE)]
iw = W5 - 0.016; ih = hfrac(iw, 2.0); yo = 0.755 - ih
for cid, lab, sc, c in outs:
    imax([X5 + 0.008, yo, iw, ih], crop(cid, "context")[100:220, 200:440], ec=c, lw=1.3)
    fig.text(X5 + 0.009, yo - 0.01, lab, fontsize=5.6, color=c, weight="bold", va="top")
    fig.text(X5 + W5 - 0.009, yo - 0.01, sc, fontsize=5.4, color=MUTED, va="top", ha="right")
    yo -= ih + 0.07

# ============================================================ connections
for xa_, xb_ in ((X1 + W1, X2), (X2 + W2, X3), (X3 + W3, X4), (X4 + W4, X5)):
    arrow((xa_ + 0.0005, 0.49), (xb_ - 0.0005, 0.49), c=ST[1][1], lw=1.3, ms=8)
DASH = (0, (3, 2))
line([X1 + 0.04] * 2, [0.89, 0.955], c=ORANGE, ls=DASH)
line([X1 + 0.04, X4 + 0.045], [0.955, 0.955], c=ORANGE, ls=DASH)
arrow((X4 + 0.045, 0.955), (X4 + 0.045, 0.892), c=ORANGE, ls=DASH)
fig.text(0.42, 0.955, r"video around the frame ($\pm60$ s): motion relative to fixed landmarks", fontsize=6.0,
         color=ST[4][2], ha="center", va="center", bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none"))
line([X1 + 0.07] * 2, [0.09, 0.04], c=ST[1][1])
line([X1 + 0.07, X3 + 0.0575], [0.04, 0.04], c=ST[1][1])
arrow((X3 + 0.0575, 0.04), (X3 + 0.0575, 0.09), c=ST[1][1])
fig.text(0.205, 0.04, r"crops from the frame: $320\times160$ px ($\times2$), $64\times32$ px ($\times8$)", fontsize=5.9,
         color=ST[1][2], ha="center", va="center", bbox=dict(boxstyle="square,pad=0.2", fc="white", ec="none"))
# legend
lx = 0.50
fig.text(lx, 0.04, "❄", fontsize=7, ha="center", va="center", color="#3d4b5c")
fig.text(lx + 0.01, 0.04, "frozen", fontsize=5.8, va="center", color=INK)
flame(lx + 0.06, 0.04, s=0.0065)
fig.text(lx + 0.069, 0.04, "trained", fontsize=5.8, va="center", color=INK)
for g, nm, xx in (("T", "target", 0.65), ("G", "geometry", 0.71), ("B", "background", 0.785), ("R", "relations", 0.87),
                  ("D", "detector", 0.94)):
    fig.text(xx, 0.04, g, fontsize=5.4, color="white", weight="bold", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.15", fc=GCOL[g], ec="none"))
    fig.text(xx + 0.008, 0.04, nm, fontsize=5.6, va="center", color=INK)
fig.savefig("paper2/figures/fig_method.pdf")
fig.savefig("paper2/figures/fig_method.png", dpi=250)
print("ok", p1, p2)
