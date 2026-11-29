"""Shared figure style for paper2 (2026-11-19), taken from the method diagram (fig_method.py, Fig. 5):
rounded tinted cards with a coloured edge, a numbered/lettered badge and a bold coloured title, the stage palette,
"this work" tags on the top border, DejaVu Sans, white plot areas inside the cards.

Semantic colours, used the same way in every figure:
  OURS_CV  verifier (gated), cross-fitted   - green of stage 3 (Verify)
  OURS_EX  verifier (gated), external       - orange of stage 4
  VIS      verifier, images / visual tokens only
  DET      RT-DETR-x detector score / feature baselines - blue of stage 1 (Detect)
  MEAS     measurements, GBM, physical relations        - purple of stage 2 (Measure)
  IRSTD    IRSTD networks, red;  ZS / ZS_L zero-shot VLMs with / without evidence text
  GCOL     evidence groups T / G / B / R / D as in the evidence box of Fig. 5
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch

INK, MUTED, GRIDC, SPINE = "#1d2733", "#5b6470", "#e4e8ee", "#8b95a3"
# stage cards (fill, edge, title) as in fig_method.py; "n" = neutral card for data panels
ST = {1: ("#eaf3fc", "#4a90d0", "#1f5f99"), 2: ("#f2edfb", "#8a63d2", "#5b35a8"), 3: ("#e7f6f1", "#3aa489", "#16705a"),
      4: ("#fdf1e7", "#e08a3c", "#a2520f"), 5: ("#eaf3fc", "#4a90d0", "#1f5f99"), "n": ("#f3f5f8", "#9aa6b5", "#2f3d4f"),
      "bad": ("#fbeeee", "#d23a32", "#a3241d")}
CYAN, ORANGE, MAG, RED, GREEN = "#13b5d1", "#ef7d22", "#d1399e", "#d23a32", "#1d9a5b"
GCOL = {"T": "#d1399e", "G": "#2a78d6", "B": "#8d6e3f", "R": "#6b7a8a", "D": "#9aa3ad"}
OURS_CV, OURS_EX = "#16705a", "#e08a3c"
OURS_L = "#8fd3bf"                    # physical-relation tokens always (lighter green)
VIS = "#8e98a5"
DET, MEAS, IRSTD = "#2a78d6", "#8a63d2", "#d23a32"
ZS, ZS_L = "#8a63d2", "#c4b0ee"
HZ = "#3aa489"                         # fitted horizon line on images
MONO = "DejaVu Sans Mono"


def setup(fs=7):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": fs, "pdf.fonttype": 42, "mathtext.fontset": "dejavusans",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": SPINE,
                         "axes.labelcolor": INK, "axes.titlecolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "xtick.labelcolor": INK, "ytick.labelcolor": INK, "axes.linewidth": 0.7,
                         "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 2.5,
                         "ytick.major.size": 2.5, "legend.frameon": False, "axes.facecolor": "white",
                         "savefig.facecolor": "white"})


class Fig:
    """Figure in inches with figure-fraction helpers that keep circles round (aspect AR)."""

    def __init__(self, w, h):
        self.W, self.H = w, h
        self.fig = plt.figure(figsize=(w, h))
        self.F = self.fig.transFigure
        self.AR = w / h

    # ---- cards
    def card(self, x, y, w, h, badge="", title="", sub="", kind="n", novel=False, tfs=7.6, sfs=6.2):
        fc, ec, tc = ST[kind]
        f = self.fig
        f.patches.append(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={0.06 / self.W}",
                                        transform=self.F, fc=fc, ec=ec, lw=1.1, zorder=-5))
        bx, by = x + 0.115 / self.W, y + h - 0.16 / self.H
        if badge:
            r = 0.075 / self.W
            f.patches.append(Ellipse((bx, by), 2 * r, 2 * r * self.AR, transform=self.F, fc=tc, ec="none"))
            f.text(bx, by - 0.004 / self.H, badge, color="white", fontsize=tfs - 0.8, weight="bold", ha="center", va="center")
            tx = bx + 0.12 / self.W
        else:
            tx = x + 0.07 / self.W
        if title:
            f.text(tx, by, title, color=tc, fontsize=tfs, weight="bold", va="center")
        if novel:
            f.text(x + w - 0.06 / self.W, y + h, "this work", fontsize=5.3, color="white", weight="bold", ha="right",
                   va="center", bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.5", fc=ec, ec="none"))
        if sub:
            f.text(tx if badge else x + 0.07 / self.W, by - 0.17 / self.H, sub, color=MUTED, fontsize=sfs, va="center")

    def rbox(self, x, y, w, h, fc="white", ec="#c9ced6", lw=0.7, z=-3, r=0.04):
        self.fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r / self.W}",
                                               transform=self.F, fc=fc, ec=ec, lw=lw, zorder=z))

    def node(self, x, y, w, h, text, fc="white", ec="#c9ced6", fs=6.4, color=INK, weight="normal", lw=0.8, **k):
        self.rbox(x, y, w, h, fc=fc, ec=ec, lw=lw)
        self.fig.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, weight=weight,
                      linespacing=1.35, **k)

    def text(self, x, y, s, **k):
        k.setdefault("fontsize", 6.4); k.setdefault("color", INK); k.setdefault("va", "center")
        return self.fig.text(x, y, s, **k)

    def arrow(self, p0, p1, c=MUTED, lw=1.0, ls="-", ms=7, cs="arc3"):
        self.fig.patches.append(FancyArrowPatch(p0, p1, transform=self.F, arrowstyle="-|>", mutation_scale=ms, lw=lw,
                                                color=c, ls=ls, connectionstyle=cs, shrinkA=0, shrinkB=0))

    def tag(self, x, y, k, fs=5.6):
        """Evidence-group tag (T/G/B/R/D) as in Fig. 5."""
        self.fig.text(x, y, k, color="white", fontsize=fs, weight="bold", ha="center", va="center", family=MONO,
                      bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.15", fc=GCOL[k], ec="none"))

    # ---- axes inside a card: margins in inches (left, bottom, right, top)
    def ax_in(self, x, y, w, h, ml=0.45, mb=0.38, mr=0.08, mt=0.34, **k):
        ax = self.fig.add_axes([x + ml / self.W, y + mb / self.H, w - (ml + mr) / self.W, h - (mb + mt) / self.H], **k)
        return ax

    def save(self, stem):
        # tight box: keeps the "this work" tags that sit on a top border inside the page
        self.fig.savefig(f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
        self.fig.savefig(f"{stem}.png", dpi=250, bbox_inches="tight", pad_inches=0.02)


def style_ax(ax, grid="y"):
    if grid:
        getattr(ax, f"{grid}axis").grid(True, color=GRIDC, lw=0.6)
        ax.set_axisbelow(True)
    ax.tick_params(labelsize=6.2)


def legend_patch_line(color, lw=1.6, marker=None, ls="-", ms=4):
    return plt.Line2D([], [], color=color, lw=lw, marker=marker, ls=ls, ms=ms, markeredgecolor="white", markeredgewidth=0.6)
