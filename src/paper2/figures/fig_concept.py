"""Concept figure: existing target-intrinsic decision vs. physically grounded verification (2026-11-11).

Same video (V4, YU-IRX), two candidates of 10 and 12 signal pixels.
Numbers: SCTransNet score_max  /hdd10TB/irstd_sota/out/SCTransNet/cand_scores.jsonl
         verifier cross-fitted  results/far_vlm_cv/fold4_full.jsonl (and results/far_hybrid/answers.jsonl, support)
         measurements           results/far_inputs/moredb_manifest.jsonl
  python fig_concept.py
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
import numpy as np
from PIL import Image

ROOT = "."
import pstyle as S

S.setup(7.5)
BLUE, ORANGE, AQUA, RED, INK, MUTED = S.OURS_CV, S.ORANGE, S.HZ, S.RED, S.INK, S.MUTED

A = "V4_f009120_166_287_177_295_det"  # vessel
B = "V4_f008640_341_294_352_303_det"  # non-vessel floating object
M = {json.loads(l)["id"]: json.loads(l) for l in open(f"{ROOT}/results/far_inputs/moredb_manifest.jsonl")}
SCT = {json.loads(l)["id"]: json.loads(l)["score_max"] for l in open("/hdd10TB/irstd_sota/out/SCTransNet/cand_scores.jsonl")}
VER = {}
for k in range(5):
    for l in open(f"{ROOT}/results/far_vlm_cv/fold{k}_full.jsonl"):
        o = json.loads(l)
        VER[o["id"]] = o["p_vessel"]
SUP = {}
for l in open(f"{ROOT}/results/far_hybrid/answers.jsonl"):
    o = json.loads(l)
    if o["id"] in (A, B):
        SUP[o["id"]] = o["support"]["horizon geometry"]
NSIG = {A: 10, B: 12}  # results/far_inputs/cv_manifest.jsonl npix
DELTA = 25.0 / 640 * np.pi / 180 * 1000  # mrad per pixel


def frame(cid):
    return np.asarray(Image.open(f"{ROOT}/{M[cid]['file']}").convert("L"), float)


def box(cid):
    return M[cid]["box"]


P = S.Fig(7.2, 4.6)
fig = P.fig


def node(x, y, w, h, text, fc="white", ec="#c9ced6", fs=7, color=INK, weight="normal"):
    P.node(x, y, w, h, text, fc=fc, ec=ec, fs=fs, color=color, weight=weight)


def arrow(x0, y0, x1, y1, color=MUTED):
    P.arrow((x0, y0), (x1, y1), c=color, lw=1.1, ms=8)


def patch_ax(rect, cid, half_w=14, half_h=9, label=None):
    ax = fig.add_axes(rect)
    x0, y0, x1, y1 = box(cid)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    im = frame(cid)
    sub = im[int(cy - half_h):int(cy + half_h), int(cx - half_w):int(cx + half_w)]
    ax.imshow(sub, cmap="gray", vmin=np.percentile(sub, 2), vmax=sub.max(), interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#9aa3ad"); s.set_linewidth(0.6)
    if label:
        ax.set_title(label, fontsize=7, pad=2, color=INK)
    return ax


def context_ax(rect, cid, label):
    ax = fig.add_axes(rect)
    x0, y0, x1, y1 = box(cid)
    cx = (x0 + x1) / 2
    xa, xb, ya, yb = int(cx - 48), int(cx + 48), 276, 312
    im = frame(cid)
    ax.imshow(im[ya:yb, xa:xb], cmap="gray", extent=(xa, xb, yb, ya), interpolation="nearest",
              vmin=np.percentile(im, 1), vmax=np.percentile(im, 99.7))
    a, c = M[cid]["hz"]
    xs = np.array([xa, xb])
    ax.plot(xs, a * xs + c, color=AQUA, lw=1.0, ls=(0, (4, 2)))
    ax.add_patch(Rectangle((x0 - 1, y0 - 1), x1 - x0 + 2, y1 - y0 + 2, fill=False, ec=ORANGE, lw=0.9))
    yh = a * cx + c
    xt = x1 + 6
    ax.annotate("", xy=(xt, y1), xytext=(xt, yh), arrowprops=dict(arrowstyle="<->", color="#ffd34d", lw=0.8,
                                                                    shrinkA=0, shrinkB=0))
    ax.text(xt + 2, (y1 + yh) / 2, f"Δy {M[cid]['meas']['dy']:.0f} px", color="#ffd34d", fontsize=6.3,
            va="center")
    ax.text(xa + 2, ya + 3, "horizon", color=AQUA, fontsize=5.8, va="top")
    ax.set_xlim(xa, xb); ax.set_ylim(yb, ya)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("#9aa3ad"); s.set_linewidth(0.6)
    ax.set_title(label, fontsize=7, pad=2, loc="left", color=INK)


def bars(rect, vals, title, colors, note=None):
    ax = fig.add_axes(rect)
    ax.barh([1, 0], vals, color=colors, height=0.55)
    for yy, v in zip([1, 0], vals):
        ax.text(v + 0.03, yy, f"{v:.2f}", va="center", fontsize=7, color=INK)
    ax.set_yticks([1, 0]); ax.set_yticklabels(["A vessel", "B object"], fontsize=6.8)
    ax.set_xlim(0, 1.25); ax.set_xticks([0, 0.5, 1]); ax.tick_params(labelsize=6, length=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(title, fontsize=7, pad=3, color=INK)
    return ax


# ------------------------------------------------------------------ (a) existing
P.card(0.006, 0.583, 0.988, 0.411, "a", "Existing methods (families ①–⑤)", "the decision rests on the target's own pixels", kind="n")
patch_ax([0.03, 0.70, 0.085, 0.11], A, label=f"A  ({NSIG[A]} px)")
patch_ax([0.13, 0.70, 0.085, 0.11], B, label=f"B  ({NSIG[B]} px)")
fig.text(0.122, 0.645, "magnified target crops\n(contrast-stretched)", ha="center", va="top", fontsize=6.5, color=MUTED)
arrow(0.225, 0.755, 0.265, 0.755)
node(0.27, 0.645, 0.19, 0.22, "IRSTD network /\nlocal contrast\n\nevidence: contrast, shape,\nsaliency of the target\n(context: region rules,\nfixed priors)", fs=6.6)
arrow(0.465, 0.755, 0.505, 0.755)
bars([0.585, 0.665, 0.13, 0.17], [SCT[A], SCT[B]], "saliency score (SCTransNet)", [S.IRSTD, S.IRSTD])
node(0.755, 0.605, 0.225, 0.285,
     "✗  B outranks A\n\nwith ≤12 signal px, target\ninformation is gone (∝ R⁻²);\nsalient clutter outranks\nvessels: 9 IRSTD networks\nare below chance on\nunseen scenes",
     fc=S.ST["bad"][0], ec=RED, fs=6.6, color=S.ST["bad"][2])

# ------------------------------------------------------------------ (b) ours
P.card(0.006, 0.006, 0.988, 0.565, "b", "SHIFT (this work, ⑥c)", "a VLM reasons over measured physical relations as the target pixels run out", kind=3, novel=True)
context_ax([0.02, 0.245, 0.2, 0.15], A, "A in its scene")
context_ax([0.02, 0.035, 0.2, 0.15], B, "B in its scene")
arrow(0.225, 0.32, 0.248, 0.32); arrow(0.225, 0.11, 0.248, 0.11)


def rel(cid):
    m = M[cid]["meas"]
    L = m["w"] * DELTA / 1000 * m["range_m"]
    return m["dy"], m["range_m"], L, m["height_m"]


dy, R, L, H = rel(A)
node(0.25, 0.245, 0.225, 0.15,
     f"base {dy:.1f} px below horizon\n→ on the sea, R ≈ {R/1000:.1f} km\n→ L ≈ {L:.0f} m, H ≈ {H:.0f} m\n✓ vessel-sized", fs=6.6)
dy, R, L, H = rel(B)
node(0.25, 0.035, 0.225, 0.15,
     f"base {dy:.1f} px below horizon\n→ on the sea, R ≈ {R/1000:.2f} km\n→ L ≈ {L:.0f} m, H ≈ {H:.0f} m\n✗ too small for a vessel", fs=6.6)
fig.text(0.3625, 0.425, "measured relations (Eqs. 8–10)\n+ coast/sky band, nearby detections", ha="center",
         va="center", fontsize=6.4, color=MUTED)
arrow(0.478, 0.32, 0.512, 0.27); arrow(0.478, 0.11, 0.512, 0.18)
node(0.515, 0.11, 0.195, 0.23,
     "VLM verifier\n\nimages + relations as text\n+ target information $n_\\mathrm{sig}$\n\nfew pixels → rely on\ngeometry, not target (Eq. 2)",
     fc="white", ec=BLUE, fs=6.6, weight="normal")
arrow(0.713, 0.225, 0.745, 0.225, color=BLUE)
bars([0.81, 0.255, 0.12, 0.15], [VER[A], VER[B]], "P(vessel), SHIFT", [BLUE, BLUE])
node(0.745, 0.04, 0.235, 0.165,
     f"✓  A accepted, B rejected\ndecisive evidence (counterfactual):\nhorizon geometry, +{SUP[A]:.2f} / +{SUP[B]:.2f}\nexplanation rendered from\nthe measurements",
     fc="white", ec=BLUE, fs=6.4, color=BLUE)

P.save("fig_concept")
print("A", SCT[A], VER[A], SUP[A], rel(A)); print("B", SCT[B], VER[B], SUP[B], rel(B))
