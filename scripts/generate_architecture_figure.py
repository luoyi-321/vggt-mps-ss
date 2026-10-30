#!/usr/bin/env python3
"""Generate the CoSA + VGGT architecture diagram (fig_architecture.png)."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib.lines import Line2D

ROOT = Path(__file__).parent.parent
OUTDIR = ROOT / "docs" / "paper_draft" / "figures"
OUTDIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
})

fig, ax = plt.subplots(figsize=(9.0, 5.4))
ax.set_xlim(0, 12)
ax.set_ylim(0, 7.0)
ax.axis("off")

def box(x, y, w, h, text, fc="#ffffff", ec="#2c3e50", fontsize=10, lw=1.4, zorder=2, weight="normal"):
    b = FancyBboxPatch((x, y), w, h,
                        boxstyle="round,pad=0.02,rounding_size=0.08",
                        linewidth=lw, edgecolor=ec, facecolor=fc, zorder=zorder)
    ax.add_patch(b)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, zorder=zorder + 1, weight=weight)
    return b

def arrow(x1, y1, x2, y2, color="#2c3e50", lw=1.6, style="-|>", connstyle="arc3,rad=0.0", zorder=3, ls="-"):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14,
                         linewidth=lw, color=color, connectionstyle=connstyle, zorder=zorder, linestyle=ls)
    ax.add_patch(a)

# ---------------------------------------------------------------
# (1) Input frames
box(0.3, 5.55, 1.7, 0.9, "Input frames\n$I_1,\\ldots,I_S$", fc="#eaf2f8")

# ---------------------------------------------------------------
# (2) DINOv2 encoder
box(2.5, 5.55, 1.9, 0.9, "DINOv2 ViT-L/14\nencoder (frozen)", fc="#eaf6f1")
arrow(2.0, 6.0, 2.5, 6.0)

# Outputs of encoder: CLS tokens + patch tokens
box(4.85, 6.15, 2.05, 0.55, "CLS tokens\n$\\mathbf{f}_1^{\\mathrm{CLS}},\\ldots,\\mathbf{f}_S^{\\mathrm{CLS}}$", fc="#fdebd0", fontsize=9)
box(4.85, 5.45, 2.05, 0.55, "Patch tokens\n$\\mathbf{F}_1,\\ldots,\\mathbf{F}_S \\in \\mathbb{R}^{P\\times 1024}$", fc="#eaf2f8", fontsize=9)
arrow(4.4, 6.25, 4.85, 6.4)
arrow(4.4, 5.85, 4.85, 5.7)

# ---------------------------------------------------------------
# (3) CoSA side path: covisibility graph
box(7.35, 6.05, 2.55, 0.85,
    "CoSA: build $k$-NN covisibility\ngraph $\\mathcal{G}$ from CLS cosine\nsimilarity (Eq. 1--3) -- zero cost",
    fc="#fef9e7", ec="#b9770e", fontsize=8.7)
arrow(6.9, 6.45, 7.35, 6.45, color="#b9770e")

box(7.35, 5.05, 2.55, 0.7,
    "Sparse bias mask\n$\\mathbf{B}\\in\\{0,-\\infty\\}^{SP\\times SP}$",
    fc="#fef9e7", ec="#b9770e", fontsize=9)
arrow(8.6, 6.05, 8.6, 5.75, color="#b9770e")

# ---------------------------------------------------------------
# (4) Aggregator: 24 blocks, alternating frame / global attention
agg_y0 = 2.6
agg_h = 2.3
box(0.3, agg_y0, 11.4, agg_h, "", fc="#ffffff", ec="#7f8c8d", lw=1.2, zorder=1)
ax.text(0.55, agg_y0 + agg_h - 0.18, "Aggregator -- 24 alternating-attention blocks", fontsize=10, weight="bold")

# Single representative block, drawn inside
bx, by, bw, bh = 1.4, agg_y0 + 0.25, 9.6, agg_h - 0.6
box(bx, by, bw, bh, "", fc="#f7f9f9", ec="#aab7b8", lw=1.0, zorder=1)
ax.text(bx + 0.15, by + bh - 0.18, "Block $\\ell$ ($\\ell=1,\\ldots,24$)", fontsize=8.5, style="italic", color="#566573")

# Frame attention sub-block
fa_x, fa_w = bx + 0.4, 3.4
box(fa_x, by + 0.15, fa_w, bh - 0.55,
    "Frame attention\n(intra-frame)\n$\\mathcal{O}(SP^2)$\nunmodified", fc="#eaf2f8", fontsize=9)

# Global attention sub-block (where CoSA injects the mask)
ga_x, ga_w = fa_x + fa_w + 0.7, 4.0
box(ga_x, by + 0.15, ga_w, bh - 0.55,
    "Global attention\n(inter-frame)\nsoftmax$\\left(\\dfrac{QK^\\top}{\\sqrt{d}} + \\mathbf{B}\\right)V$\n$\\mathcal{O}(S^2P^2)\\to$ sparse",
    fc="#fdedec", ec="#c0392b", fontsize=8.7)

arrow(fa_x + fa_w, by + (bh - 0.55) / 2 + 0.15, ga_x, by + (bh - 0.55) / 2 + 0.15)

# Mask injection arrow from CoSA box down to global attention
arrow(8.6, 5.05, ga_x + ga_w * 0.78, by + bh - 0.05, color="#c0392b",
      connstyle="arc3,rad=0.25", lw=1.8, ls="--")
ax.text(9.6, 4.35, "inject $\\mathbf{B}$ into all 24 blocks", fontsize=7.5, color="#c0392b", ha="center")

# Patch tokens feed into the aggregator
arrow(5.85, 5.45, 5.85, by + bh, color="#2c3e50")

ax.text(bx + bw / 2, agg_y0 - 0.28, "$\\times$ 24 (weights frozen; $\\mathbf{B}$ recomputed once per input sequence)",
        fontsize=8.5, ha="center", style="italic", color="#566573")

# ---------------------------------------------------------------
# (5) Task heads
arrow(2.5, agg_y0, 2.5, 2.18, color="#2c3e50")
box(2.0, 1.15, 7.7, 0.9,
    "Task heads:  depth maps  |  camera intrinsics/extrinsics  |  3D point maps  |  dense features",
    fc="#eafaf1", fontsize=8.5)

# Legend
leg_handles = [
    Line2D([0], [0], color="#2c3e50", lw=1.6, label="Standard VGGT data flow"),
    Line2D([0], [0], color="#b9770e", lw=1.6, label="CoSA: covisibility graph construction"),
    Line2D([0], [0], color="#c0392b", lw=1.8, ls="--", label="CoSA: sparse mask injection (training-free)"),
]
ax.legend(handles=leg_handles, loc="lower left", bbox_to_anchor=(0.0, -0.02),
          fontsize=8.5, frameon=False, ncol=1)

plt.tight_layout()
out = OUTDIR / "fig_architecture.png"
plt.savefig(out, dpi=200, bbox_inches="tight")
print(f"Saved {out}")
