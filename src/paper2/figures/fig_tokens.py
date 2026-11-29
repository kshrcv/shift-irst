"""Token-level VLM reasoning vs physically grounded reasoning (2026-11-11).

Left column: what a VLM that reasons over target and context *visual tokens* has. Right column: ours.
Token grid: Qwen3-VL patch 16 px, spatial merge 2 -> one LLM token = 32x32 rendered px; context view is a
320x160 sensor crop upsampled x2 (far_pool.py), so one context token = 16x16 sensor px.
Bars (c): results/paper2/token_vs_physical.txt (images-only = evidence text removed, same fine-tuned model).
  python fig_tokens.py
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image

ROOT = "."
import pstyle as S

S.setup(7.2)
BLUE, ORANGE, AQUA, RED, INK, MUTED = S.OURS_CV, S.ORANGE, S.HZ, S.RED, S.INK, S.MUTED
GREY = S.VIS
TOK = 16  # sensor px per context token

A = "V4_f009120_166_287_177_295_det"  # vessel, 10 signal px
B = "V4_f008640_341_294_352_303_det"  # floating object, 12 signal px
M = {json.loads(l)["id"]: json.loads(l) for l in open(f"{ROOT}/results/far_inputs/moredb_manifest.jsonl")}

# results/paper2/token_vs_physical.txt  (AUC, FA at 90% recall)
BINS = ["≤12 px", "13–30 px", ">30 px"]
AUC = {"cv": {"img": [0.907, 0.880, 0.761], "phy": [0.961, 0.964, 0.765]},
       "ext": {"img": [0.874, 0.794, 0.759], "phy": [0.914, 0.882, 0.687]}}
FA12 = {"cv": (15, 4), "ext": (31, 13)}
DIFF = {"cv": [0.054, 0.084, 0.003], "ext": [0.040, 0.089, -0.072]}  # from unrounded AUCs

P = S.Fig(7.2, 5.4)
fig = P.fig
F = P.F


def txt(x, y, s, **k):
    k.setdefault("fontsize", 6.8); k.setdefault("color", INK); k.setdefault("va", "center")
    fig.text(x, y, s, **k)


def tokens(x, y, items, w=0.026, h=0.03, gap=0.004):
    """items: list of (label, facecolor, edgecolor, width_multiplier)."""
    for lab, fc, ec, k in items:
        ww = w * k
        fig.patches.append(FancyBboxPatch((x, y), ww, h, boxstyle="round,pad=0,rounding_size=0.004", transform=F,
                                          fc=fc, ec=ec, lw=0.7))
        fig.text(x + ww / 2, y + h / 2, lab, ha="center", va="center", fontsize=5.6, color=INK)
        x += ww + gap
    return x


def crop_ax(rect, cid, mode):
    ax = fig.add_axes(rect)
    im = np.asarray(Image.open(f"{ROOT}/{M[cid]['file']}").convert("L"), float)
    x0b, y0b, x1b, y1b = M[cid]["box"]
    cx, cy = int((x0b + x1b) / 2), int((y0b + y1b) / 2)
    gx0 = int(np.clip(cx - 160, 0, im.shape[1] - 320)); gy0 = int(np.clip(cy - 80, 0, im.shape[0] - 160))
    xa = gx0 + ((cx - 40 - gx0) // TOK) * TOK; xb = xa + 6 * TOK
    ya = gy0 + ((cy - 24 - gy0) // TOK) * TOK; yb = ya + 3 * TOK
    sub = im[ya:yb, xa:xb]
    ax.imshow(sub, cmap="gray", extent=(xa, xb, yb, ya), interpolation="nearest",
              vmin=np.percentile(sub, 1), vmax=np.percentile(sub, 99.8))
    a, c = M[cid]["hz"]
    if mode == "token":
        for gx in range(xa, xb + 1, TOK):
            ax.axvline(gx, color="#ffd34d", lw=0.5, alpha=0.9)
        for gy in range(ya, yb + 1, TOK):
            ax.axhline(gy, color="#ffd34d", lw=0.5, alpha=0.9)
        tx, ty = gx0 + ((cx - gx0) // TOK) * TOK, gy0 + ((int(y1b) - gy0) // TOK) * TOK
        ax.add_patch(Rectangle((tx, ty), TOK, TOK, fill=True, fc=ORANGE, alpha=0.35, ec=ORANGE, lw=0.9))
    else:
        xs = np.array([xa, xb]); ax.plot(xs, a * xs + c, color=AQUA, lw=0.9, ls=(0, (4, 2)))
        ax.add_patch(Rectangle((x0b - 0.5, y0b - 0.5), x1b - x0b + 1, y1b - y0b + 1, fill=False, ec=ORANGE, lw=0.8))
        yh = a * cx + c; xt = x1b + 4
        ax.annotate("", xy=(xt, y1b), xytext=(xt, yh), arrowprops=dict(arrowstyle="<->", color="#ffd34d", lw=0.8,
                                                                         shrinkA=0, shrinkB=0))
        ax.text(xt + 2, (y1b + yh) / 2, f"{M[cid]['meas']['dy']:.1f} px", color="#ffd34d", fontsize=5.8, va="center")
    ax.set_xlim(xa, xb); ax.set_ylim(yb, ya); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(MUTED); s.set_linewidth(0.6)
    return ax


L0, R0, CW = 0.015, 0.508, 0.477  # column x, width
P.card(L0, 0.385, CW, 0.608, "a", "Token-level VLM reasoning", "target and context enter as visual tokens", kind="n")
P.card(R0, 0.385, CW, 0.608, "b", "Physically grounded reasoning", "relations enter as measured, metric tokens", kind=3, novel=True)
P.card(L0, 0.006, R0 + CW - L0, 0.366, "c", "Same fine-tuned VLM on YU-IRX (912 candidates)",
       "which tokens help, and the proposed information gate", kind="n")

# row labels (centre gutter)

# ---- row 1: what the model sees of the geometry
crop_ax([L0 + 0.015, 0.80, 0.135, 0.09], A, "token"); crop_ax([L0 + 0.165, 0.80, 0.135, 0.09], B, "token")
txt(L0 + 0.0825, 0.905, "A vessel", ha="center", fontsize=6.3); txt(L0 + 0.2325, 0.905, "B object", ha="center", fontsize=6.3)
txt(L0 + 0.31, 0.845, "1 token = 16×16 px\ntarget (10–12 px) < 1 token\nΔy 3 vs 11 px:\nhalf a token apart",
    fontsize=6.2, va="center", linespacing=1.3)
crop_ax([R0 + 0.015, 0.80, 0.135, 0.09], A, "phys"); crop_ax([R0 + 0.165, 0.80, 0.135, 0.09], B, "phys")
txt(R0 + 0.0825, 0.905, "A vessel", ha="center", fontsize=6.3); txt(R0 + 0.2325, 0.905, "B object", ha="center", fontsize=6.3)
txt(R0 + 0.31, 0.845, "fitted horizon line\n(median error 1.07 px)\nΔy measured below\nthe token size",
    fontsize=6.2, va="center", linespacing=1.3)

# ---- row 2: input sequence
VT, VC, Q = ("#d9d8d3", GREY), ("#ecebe6", GREY), ("white", MUTED)
x = tokens(L0 + 0.015, 0.725, [("$V_t$", *VT, 1.2), ("$V_t$", *VT, 1.2), ("…", "white", "none", 0.6),
                              ("$V_c$", *VC, 1.2), ("$V_c$", *VC, 1.2), ("…", "white", "none", 0.6), ("$q$", *Q, 1)])
txt(L0 + 0.015, 0.698, "$x_\\mathrm{tok}=[E(I_\\mathrm{det});\\,E(I_\\mathrm{ctx});\\,q]$", fontsize=7)
G = ("#d6e6f9", S.GCOL["G"])
tokens(R0 + 0.015, 0.725, [("$V_t$", *VT, 1.2), ("$V_c$", *VC, 1.2), ("T,$n_\\mathrm{sig}$", "#f8d9ec", S.GCOL["T"], 1.9),
                          ("G: Δy R L H", *G, 3.4), ("B", "#eee5d8", S.GCOL["B"], 0.9), ("R", "#e3e7ec", S.GCOL["R"], 0.9),
                          ("D", "#ecebe6", GREY, 0.9), ("$q$", *Q, 1)])
txt(R0 + 0.015, 0.698, "$x_\\mathrm{phy}=[E(I_\\mathrm{det});\\,E(I_\\mathrm{ctx});\\,\\mathrm{txt}(e_T,n_\\mathrm{sig});\\,\\mathrm{txt}(g);\\,\\mathrm{txt}(e_B);\\,\\mathrm{txt}(e_R);\\,\\mathrm{txt}(e_D);\\,q]$",
    fontsize=6.6)

# ---- row 3: how the target-context relation is formed
txt(L0 + 0.015, 0.648, "relation = attention between appearance tokens", fontsize=6.8, weight="bold")
txt(L0 + 0.015, 0.617, "$a_{ij}=\\mathrm{softmax}_j\\,(W_q v_i)^{\\top}(W_k v_j)/\\sqrt{d},\\;\\; v_i\\in V_t,\\;v_j\\in V_c$", fontsize=7)
txt(L0 + 0.015, 0.575, "• in token units (16 px); no metric scale\n• range needs $h,\\delta$, which are not in the pixels",
    fontsize=6.4, color=RED, linespacing=1.35)
txt(R0 + 0.015, 0.648, "relation = closed-form camera geometry", fontsize=6.8, weight="bold")
txt(R0 + 0.015, 0.617, "$g=\\Phi(b,\\hat a,\\hat y_0;\\,h,\\delta,R_E)=(\\kappa,\\,\\Delta y,\\,R,\\,L,\\,H)$", fontsize=7)
txt(R0 + 0.015, 0.575, "• metric (m, km), sub-token resolution\n• same law in every sea scene: A 1.5 km, 12 m;  B 0.57 km, 4 m",
    fontsize=6.4, color=BLUE, linespacing=1.35)

# ---- row 4: reliance and audit
txt(L0 + 0.015, 0.517, "reliance is implicit", fontsize=6.8, weight="bold")
txt(L0 + 0.015, 0.465, "target and context mixed in hidden states;\nno input unit carries one physical relation,\nso no per-decision basis",
    fontsize=6.4, color=RED, linespacing=1.35)
txt(R0 + 0.015, 0.517, "reliance adapts and is measurable", fontsize=6.8, weight="bold")
txt(R0 + 0.015, 0.487, "gate: $p=P_\\phi(\\mathrm{vessel}\\mid x_\\mathrm{phy})$ if $n_\\mathrm{sig}\\leq\\tau_n\\,(=65)$, else $P_\\phi(\\mathrm{vessel}\\mid x_\\mathrm{tok})$", fontsize=6.8)
txt(R0 + 0.015, 0.455, "one relation = one text line; $p_{\\setminus k}$: line $k$ removed",
    fontsize=6.8)
txt(R0 + 0.015, 0.423, "$\\Delta_k=\\mathrm{AUC}(p)-\\mathrm{AUC}(p_{\\setminus k})$:  $\\Delta_G\\uparrow,\\;\\Delta_T\\downarrow$ as $n_\\mathrm{sig}\\downarrow$",
    fontsize=6.8, color=BLUE)

# ---- (c) controlled comparison (results/paper2/token_vs_physical.txt, results/paper2/gate_eval.txt)
LB = BINS + ["all"]
AUC4 = {"cv": {"img": AUC["cv"]["img"] + [0.817], "phy": AUC["cv"]["phy"] + [0.834]},
        "ext": {"img": AUC["ext"]["img"] + [0.782], "phy": AUC["ext"]["phy"] + [0.686]}}
GATED = {"cv": [0.961, 0.964, 0.787, 0.860], "ext": [0.914, 0.882, 0.788, 0.801]}  # gate_eval_tau65.txt
LIGHT, NAVY = S.OURS_L, S.OURS_CV
for k, (st, title) in enumerate((("cv", "cross-fitted"), ("ext", "external (trained on YU-IR1K only)"))):
    ax = fig.add_axes([0.075 + k * 0.49, 0.05, 0.40, 0.19])
    xx = np.arange(4) * 1.15
    W_ = 0.3
    series = ((-W_, AUC4[st]["img"], GREY, "visual tokens only (a)"),
              (0.0, AUC4[st]["phy"], LIGHT, "+ physical-relation tokens, always (b)"),
              (W_, GATED[st], NAVY, "SHIFT (ours): information gate (b if $n_\\mathrm{sig}\\leq 65$, else a)"))
    for off, vals, col, lab in series:
        ax.bar(xx + off, vals, W_ * 0.95, color=col, label=lab)
        for x_, v in zip(xx + off, vals):
            ax.text(x_, v + 0.008, f"{v:.2f}", ha="center", va="bottom", fontsize=5.1,
                    color=NAVY if col == NAVY else MUTED, weight="bold" if col == NAVY else "normal", rotation=90)
    ax.axvline(xx[3] - 0.575, color="#c9c8c2", lw=0.6)
    ax.set_xticks(xx); ax.set_xticklabels(LB, fontsize=6.5); ax.set_ylim(0.6, 1.07); ax.set_ylabel("AUC", fontsize=6.6)
    ax.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax.tick_params(labelsize=6, length=2)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.set_title(f"{title}", fontsize=6.8, pad=3)
    if k == 0:
        ax.legend(fontsize=6.3, frameon=False, loc="lower left", bbox_to_anchor=(-0.03, 1.10), ncol=3,
                  bbox_transform=ax.transAxes)

P.save("fig_tokens")
print("ok")
