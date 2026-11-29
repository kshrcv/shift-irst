"""Figures for paper2 (2026-11-10; restyled 2026-11-19 to the card style of Fig. 5, pstyle.py).
Numbers are copied from the result files named next to each block. Old version: backup_20261119_restyle/.

  conda activate vlm_gpu; cd paper2/figures; python make_figures.py
"""
import json
import math

import numpy as np
from PIL import Image

import pstyle as S
from pstyle import INK, MUTED

S.setup(7)
plt = S.plt
ROOT = "."

# ---------------------------------------------------------------- Fig. reliance
# results/far_vlm_cv/eval_evidence_groups.txt (moreDB rows; <=12 px row = <=4 and 5-12 px pooled)
BINS = ["≤12 px\n143 cand., 86 vessels", "13–30 px\n161; 117", ">30 px\n608; 276"]
REL = {
    ("cross-fitted", "out-of-video folds"): {
        "C": [(0.063, 0.019, 0.117), (0.080, 0.028, 0.143), (-0.025, -0.062, 0.009)],
        "G": [(0.057, 0.022, 0.102), (0.059, 0.016, 0.118), (-0.034, -0.068, -0.004)],
        "T": [(0.005, -0.007, 0.020), (0.013, -0.006, 0.037), (-0.027, -0.050, -0.004)],
    },
    ("external", "trained on YU-IR1K only"): {
        "C": [(0.115, 0.043, 0.186), (0.062, -0.007, 0.136), (-0.057, -0.085, -0.031)],
        "G": [(0.093, 0.038, 0.156), (0.119, 0.051, 0.185), (0.028, 0.005, 0.050)],
        "T": [(0.023, -0.010, 0.062), (0.076, 0.032, 0.137), (0.078, 0.054, 0.102)],
    },
}
NAME = {"C": "scene context removed (C = G + B + R)", "G": "horizon geometry removed (G)", "T": "target measurements removed (T)"}
COL = {"C": "#3b4654", "G": S.GCOL["G"], "T": S.GCOL["T"]}
MK = {"C": "o", "G": "s", "T": "^"}

P = S.Fig(7.0, 3.05)
cw = 0.488
for k, ((title, sub), d) in enumerate(REL.items()):
    x0 = 0.008 + k * (cw + 0.008)
    P.card(x0, 0.13, cw, 0.86, "ab"[k], title, sub)
    ax = P.ax_in(x0, 0.13, cw, 0.86, ml=0.66 if k == 0 else 0.30, mb=0.42, mr=0.10, mt=0.42)
    ax.axhspan(-0.1, 0, color="#f6f7f9", lw=0, zorder=0)
    ax.axhline(0, color=MUTED, lw=0.7)
    for j, (g, vals) in enumerate(d.items()):
        x = [i + (j - 1) * 0.22 for i in range(3)]
        yv = [v[0] for v in vals]
        ax.errorbar(x, yv, yerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]], fmt=MK[g], ms=5,
                    color=COL[g], ecolor=COL[g], elinewidth=1.2, capsize=2.2, lw=0, markeredgecolor="white",
                    markeredgewidth=0.7)
    ax.set_xticks(range(3)); ax.set_xticklabels(BINS, fontsize=6.0, linespacing=1.25)
    ax.set_xlim(-0.5, 2.5); ax.set_ylim(-0.1, 0.2)
    S.style_ax(ax)
    if k == 0:
        ax.set_ylabel("AUC drop when removed\n(> 0: evidence was used)", fontsize=6.6)
    else:
        ax.set_yticklabels([])
P.fig.legend(handles=[plt.Line2D([], [], color=COL[g], marker=MK[g], lw=0, ms=5, markeredgecolor="white",
                                 label=NAME[g]) for g in "CGT"],
             loc="lower center", ncol=3, fontsize=6.4, bbox_to_anchor=(0.5, 0.0), handletextpad=0.3, columnspacing=1.6)
P.save("fig_reliance")

# ---------------------------------------------------------------- Fig. baselines on moreDB
# /hdd10TB/irstd_sota/SUMMARY.md (score_max, bootstrap CI), results/far_zeroshot/eval.txt (first-token readout),
# results/far_vlm_cv/eval.txt, results/paper2/gate_eval_tau65.txt
ROWS = [
    ("IRSTD networks, trained on YU-IR1K", S.IRSTD, [
        ("ALCNet", 0.279), ("RDIAN", 0.294), ("NS-FPN", 0.297), ("DNANet", 0.311), ("UIU-Net", 0.331),
        ("ACM", 0.339), ("MSHNet", 0.357), ("SCTransNet", 0.464), ("SeRankDet", 0.468)]),
    ("Zero-shot VLMs, images + evidence text", S.ZS, [
        ("Qwen3-VL-8B", 0.387), ("Qwen2.5-VL-72B", 0.396), ("Qwen3.5-27B", 0.409), ("Qwen3-VL-32B-Thinking", 0.457)]),
    ("Zero-shot VLMs, images only", S.ZS_L, [
        ("Qwen3.5-27B", 0.443), ("Qwen3-VL-8B", 0.466), ("Qwen2.5-VL-72B", 0.485), ("Qwen3-VL-32B-Thinking", 0.550)]),
    ("Detector and feature baselines", S.DET, [
        ("local contrast (no training)", 0.255), ("RT-DETR-x score", 0.560), ("GBM on measurements, external", 0.636),
        ("GBM on measurements, cross-fitted", 0.658)]),
    ("SHIFT (ours): information-gated VLM verifier", S.OURS_CV, [("external (YU-IR1K only)", 0.801), ("cross-fitted", 0.860)]),
]
P = S.Fig(5.6, 5.9)
x0, y0, w0, h0 = 0.01, 0.008, 0.98, 0.984
P.card(x0, y0, w0, h0, "", "Vessel vs clutter on YU-IRX", "912 candidates, 479 vessels; ROC-AUC, 0.5 = chance")
ax = P.ax_in(x0, y0, w0, h0, ml=1.75, mb=0.40, mr=0.18, mt=0.52)
labels, vals, cols, ys, y = [], [], [], [], 0
heads = []
for gi, (g, c, items) in enumerate(ROWS[::-1]):
    for n, v in items[::-1]:
        labels.append(n); vals.append(v); cols.append(c); ys.append(y); y += 1
    heads.append((y, g, c)); y += 1.6
ax.axvspan(0.15, 0.5, color="#fbf1f0", lw=0, zorder=0)
for yy, v, c in zip(ys, vals, cols):
    ax.plot([0.5, v], [yy, yy], color=c, lw=1.8, solid_capstyle="round", zorder=2)
    ax.plot(v, yy, "o", color=c, ms=5.8, markeredgecolor="white", markeredgewidth=0.8, zorder=3)
    ax.text(v + (0.013 if v >= 0.5 else -0.013), yy, f"{v:.3f}", va="center", ha="left" if v >= 0.5 else "right",
            fontsize=6.3, color=INK, weight="bold" if c == S.OURS_CV else "normal")
for yy, g, c in heads:
    ax.text(0.155, yy - 0.15, g, fontsize=6.6, color=c if c != S.ZS_L else "#7656c4", weight="bold", va="center")
ax.axvline(0.5, color=MUTED, lw=0.9, ls="--", zorder=1)
ax.text(0.495, -1.25, "below chance", ha="right", fontsize=6.2, color=S.IRSTD, style="italic")
ax.set_yticks(ys); ax.set_yticklabels(labels, fontsize=6.6)
ax.set_xlim(0.15, 0.92); ax.set_ylim(-1.8, y - 0.7)
ax.set_xlabel("ROC-AUC", fontsize=7)
S.style_ax(ax, "x"); ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
P.save("fig_baselines")

# ---------------------------------------------------------------- Fig. qualitative examples
# results/far_hybrid/answers.jsonl (cross-fitted hybrid answers), results/far_inputs/moredb/*_{context,detail}.png
EX = [
    ("V1_f007800_549_250_566_261_det", "vessel", 3),
    ("V2_f024600_51_289_71_302_det", "land clutter", "bad"),
    ("V6_f004200_476_306_492_316_det", "sea clutter", "bad"),
    ("V1_f000000_243_242_275_257_det", "islet (land), fixed-object flag", 4),
]
NPIX = {json.loads(l)["id"]: json.loads(l)["npix"] for l in open(f"{ROOT}/results/far_inputs/cv_manifest.jsonl")}
PV = {}
for c in ("notext", "notext_nocontext", "notext_nodetail"):
    PV[c] = {}
    for k in range(5):
        for l in open(f"{ROOT}/results/far_vlm_cv/fold{k}_{c}.jsonl"):
            o = json.loads(l); PV[c][o["id"]] = o["p_vessel"]
ans = {}
for l in open(f"{ROOT}/results/far_hybrid/answers.jsonl"):
    o = json.loads(l)
    ans[o["id"]] = o
SH = {"target appearance": ("target image", "#e98ac4"), "scene image": ("scene image", S.CYAN),
      "target measurements": ("target meas. T", S.GCOL["T"]), "horizon geometry": ("geometry G", S.GCOL["G"]),
      "horizon background": ("background B", S.GCOL["B"]), "relations": ("relations R", S.GCOL["R"]),
      "detector confidence": ("detector D", S.GCOL["D"])}
RH = 1.5
P = S.Fig(7.2, RH * len(EX) + 0.1)
rh = RH / P.H
for i, (cid, cls, kind) in enumerate(EX):
    a = ans[cid]
    yb = 1 - (i + 1) * rh + 0.004
    if NPIX[cid] <= 65:  # physical branch (tau_n = 65): support from evidence removal (hybrid answers)
        p = a["probs"][0]
        sup = sorted(a["support"].items(), key=lambda kv: -kv[1])
        branch = "images + evidence"
    else:  # visual branch of the information gate: images only, support from blanking one image
        p = PV["notext"][cid]
        sg = 1 if p >= 0.5 else -1
        sup = sorted({"scene image": sg * (p - PV["notext_nocontext"][cid]),
                      "target appearance": sg * (p - PV["notext_nodetail"][cid])}.items(), key=lambda kv: -kv[1])
        branch = "images only"
    call = "vessel" if p >= 0.5 else "clutter"
    P.card(0.006, yb, 0.988, rh - 0.012, "abcd"[i], cls, f"{NPIX[cid]} signal px  ·  gate branch: {branch}", kind=kind)
    # images: wide crop (2:1) and magnified crops (raw | stretched)
    ih = 0.86 / P.H
    yi = yb + 0.10 / P.H
    ctx = Image.open(f"{ROOT}/results/far_inputs/moredb/{cid}_context.png").convert("RGB")
    det = Image.open(f"{ROOT}/results/far_inputs/moredb/{cid}_detail.png").convert("RGB")
    for xi, im, lab in ((0.02, ctx, "wide crop $I_\\mathrm{ctx}$"), (0.02 + (2 * 0.86 + 0.08) / P.W, det,
                                                                     "magnified $I_\\mathrm{det}$ (raw | stretched)")):
        wi = ih * P.H * im.width / im.height / P.W
        ax = P.fig.add_axes([xi, yi, wi, ih]); ax.imshow(im, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color("#9aa3ad"); s.set_linewidth(0.6)
    # decision and counterfactual support
    xr = 0.768
    tc = S.ST[kind][2]
    P.text(xr, yb + (RH - 0.20) / P.H, f"P(vessel) {p:.2f}", fontsize=7.4, weight="bold", color=tc)
    mark = "✓" if call == "vessel" else "✗"
    P.text(xr + 0.135, yb + (RH - 0.20) / P.H, f"{mark} {call}", fontsize=7.0, weight="bold",
           color=S.OURS_CV if call == "vessel" else S.RED)
    if kind == 4:
        P.text(xr, yb + (RH - 0.38) / P.H, "flag → ? unconfirmed", fontsize=6.4, weight="bold", color=S.ST[4][2])
    P.text(xr, yb + (RH - 0.54 if kind == 4 else RH - 0.40) / P.H, "basis $s_k$ (input removal)", fontsize=5.9, color=MUTED)
    ax = P.fig.add_axes([0.872, yb + 0.12 / P.H, 0.095, (0.48 if kind == 4 else 0.62) / P.H])
    top = sup[:3][::-1]
    ax.barh(range(len(top)), [v for _, v in top], color=[SH[k][1] for k, _ in top], height=0.62)
    ax.set_yticks(range(len(top))); ax.set_yticklabels([SH[k][0] for k, _ in top], fontsize=5.6)
    ax.axvline(0, color=MUTED, lw=0.6); ax.set_xlim(min(0, min(v for _, v in top)) - 0.02, 0.8)
    ax.set_xticks([0, 0.3, 0.6]); ax.tick_params(labelsize=5.4, length=2, pad=1)
    for (k, v), yy in zip(top, range(len(top))):
        ax.text(max(v, 0) + 0.02, yy, f"{v:+.2f}", va="center", fontsize=5.4, color=INK)
    ax.set_facecolor("white")
P.save("fig_examples")
print("ok")

# ---------------------------------------------------------------- Fig. motivation: pixels on target vs range (Eqs. 3-5)
h, d, RE = 5.0, math.radians(25.0) / 640, 6.371e6
R = np.linspace(300, 10000, 400)
P = S.Fig(7.0, 2.75)
cw = 0.488
P.card(0.008, 0.02, cw, 0.96, "a", "Target information falls as 1/R²", "pixels on a vessel, 25° × 640 px camera, Eq. (1)",
       kind=1)
P.card(0.504, 0.02, cw, 0.96, "b", "Horizon geometry still encodes range", "waterline depression below the horizon, h = 5 m",
       kind=2)
axs = [P.ax_in(0.008, 0.02, cw, 0.96, ml=0.52, mb=0.36, mr=0.12, mt=0.50),
       P.ax_in(0.504, 0.02, cw, 0.96, ml=0.52, mb=0.36, mr=0.12, mt=0.50)]
SEQ = ("#9cc4ea", "#4a90d0", "#1f4f80")
for (Lm, Hm), c in zip(((10, 4), (20, 8), (50, 15)), SEQ):
    npx = (Lm / (d * R)) * (Hm / (d * R))
    axs[0].plot(R / 1000, npx, color=c, lw=1.8, label=f"{Lm} m × {Hm} m")
axs[0].axhspan(0.5, 12, color="#fbeeee", lw=0)
axs[0].axhline(12, color=S.RED, lw=0.7, ls="--")
axs[0].text(0.6, 0.72, "≤ 12 px: target pixels run out", ha="left", va="center", fontsize=6.2, color=S.ST["bad"][2])
axs[0].set_yscale("log"); axs[0].set_ylim(0.5, 3e4)
axs[0].set_xlabel("range (km)"); axs[0].set_ylabel("pixels covered by the vessel")
axs[0].legend(fontsize=6.2, title="length × height", title_fontsize=6.2, loc="upper right")
Rh = math.sqrt(2 * h * RE)  # distance to the sea horizon (~8 km for h = 5 m)
R2 = np.linspace(300, 0.97 * Rh, 400)
th = h / R2 + R2 / (2 * RE)
dy = (th - math.sqrt(2 * h / RE)) / d
axs[1].plot(R2 / 1000, dy, color=S.MEAS, lw=1.9)
axs[1].axhline(1.0, color=MUTED, lw=0.8, ls="--")
axs[1].text(0.25, 1.25, "1 px", ha="left", fontsize=6.4, color=MUTED)
axs[1].axvline(Rh / 1000, color=MUTED, lw=0.8, ls=":")
axs[1].text(Rh / 1000 - 0.12, 12, "sea horizon\n(8 km)", ha="right", fontsize=6.2, color=MUTED)
axs[1].set_yscale("log"); axs[1].set_ylim(0.03, 40); axs[1].set_xlim(0, 10)
axs[1].set_xlabel("range (km)"); axs[1].set_ylabel("waterline below horizon (px)")
for ax in axs:
    S.style_ax(ax)
P.save("fig_motivation")
print("motivation ok")
