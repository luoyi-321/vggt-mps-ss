#!/usr/bin/env python3
"""Paper figures that need only the numbers already in the manuscript tables (no GPU).

  fig1_attention_patterns   -- frame masks of the five rule families (S = 8)
  fig_vggt_overview         -- where the frame mask acts inside VGGT
  fig_reference_ablation    -- with / without frame 0 in three sparsity mechanisms
                               (Tables 4 and 5)
  fig_budget_sweep          -- shared vs DPP sets over m = 3..12 (Table 8)

Usage::

    python scripts/figures/make_figures_from_tables.py --out release_work/handoff_2026-12-19/figures

If a table changes, edit the dictionaries below. They are copied from
docs/paper_draft/manuscript_2026-12.tex (version 72c4c81).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402

# --------------------------------------------------------------------------- data
# Table 4 (per-query, k=3) and Table 5 (six-frame shared / DPP sets): pose AUC@30.
DATASETS = ["TartanAir", "TUM", "7-Scenes", "RealEstate10K", "CO3D bottle"]
DENSE = {"TartanAir": 69.1, "TUM": 90.8, "7-Scenes": 82.1, "RealEstate10K": 72.2, "CO3D bottle": 81.2}
PERQ_ANCHOR = {"TartanAir": 36.3, "TUM": 62.9, "7-Scenes": 67.7, "RealEstate10K": 66.2, "CO3D bottle": 72.3}
PERQ_MID = {"TartanAir": 24.0, "TUM": 25.3, "7-Scenes": 42.2, "RealEstate10K": 56.9, "CO3D bottle": 45.0}
SHARED_K6 = {"TartanAir": 51.6, "TUM": 74.6, "7-Scenes": 78.4, "RealEstate10K": 71.1, "CO3D bottle": 79.1}
SHARED_SHIFT = {"TartanAir": 41.4, "TUM": 44.8, "7-Scenes": 42.6, "RealEstate10K": 53.7, "CO3D bottle": 25.5}
BLAZE_K6 = {"TartanAir": 44.4, "TUM": 74.8, "7-Scenes": 76.0, "RealEstate10K": 71.4, "CO3D bottle": 79.4}
BLAZE_MID = {"TartanAir": 26.0, "TUM": 51.1, "7-Scenes": 47.7, "RealEstate10K": 66.1, "CO3D bottle": None}

# Table 8: budget sweep, shared / blaze, S = 48 (RealEstate10K S = 24).
SWEEP_M = [3, 4, 6, 8, 12]
SWEEP_SPEEDUP = ["4.2×", "3.9×", "3.5×", "3.1×", "2.6×"]
SWEEP = {
    "TartanAir": ([32.8, 34.4, 51.6, 56.4, 60.6], [24.7, 31.5, 44.4, 49.2, 56.4]),
    "TUM": ([58.3, 65.1, 74.6, 76.6, 85.1], [53.8, 68.0, 74.8, 75.5, 82.1]),
    "7-Scenes": ([72.1, 74.9, 78.4, 80.0, 81.6], [70.2, 74.6, 76.0, 78.7, 80.9]),
    "RealEstate10K": ([66.5, 69.4, 71.1, 71.6, 72.3], [68.8, 69.1, 71.4, 70.3, 71.2]),
}
# Shared better with p < 0.05 (bold in Table 8).
SWEEP_SIG = {"TartanAir": {3, 6, 8, 12}}


# --------------------------------------------------------------------------- Fig. 1
def uniform_mask(S: int, k: int) -> np.ndarray:
    m = np.eye(S, dtype=bool)
    for i in range(S):
        for j in range(1, k + 1):
            m[i, (i + (j * S) // (k + 1)) % S] = True
    return m | m.T


def shared_mask(S: int, members) -> np.ndarray:
    m = np.zeros((S, S), dtype=bool)
    m[:, list(members)] = True
    return m


def fig_attention_patterns(out: Path) -> None:
    S = 8
    perq = uniform_mask(S, 1)
    perq_anchor = perq.copy()
    perq_anchor[0, :] = True
    perq_anchor[:, 0] = True
    panels = [
        ("(a) Dense", "dense", np.ones((S, S), bool)),
        ("(b) Per-query", "perq", perq),
        ("(c) Per-query\n+ anchor", "perq", perq_anchor),
        ("(d) Shared,\nwith frame 0", "shared", shared_mask(S, [0, 4])),
        ("(e) Shared,\nshifted", "shared", shared_mask(S, [2, 6])),
    ]
    base = {"dense": "#3E4C59", "perq": style.PERQ, "shared": style.SHARED}
    fig, axes = plt.subplots(1, 5, figsize=(7.16, 1.95))
    for n, (ax, (title, kind, mask)) in enumerate(zip(axes, panels)):
        rgb = np.zeros((S, S, 3))
        for i in range(S):
            for j in range(S):
                if not mask[i, j]:
                    color = style.OMIT
                elif j == 0 or (n == 2 and i == 0):
                    color = style.REF
                else:
                    color = base[kind]
                rgb[i, j] = [int(color[k:k + 2], 16) / 255 for k in (1, 3, 5)]
        ax.imshow(rgb, interpolation="nearest")
        ax.set_xticks(range(S))
        ax.set_yticks(range(S))
        ax.set_xticks(np.arange(-0.5, S), minor=True)
        ax.set_yticks(np.arange(-0.5, S), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.8)
        ax.tick_params(which="both", length=0, pad=1.5, labelsize=6.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.add_patch(Rectangle((-0.5, -0.5), 1, S, fill=False, edgecolor=style.REF, linewidth=1.3,
                               linestyle="--"))
        rho = mask.sum() / S**2
        ax.set_title(f"{title}\n$\\rho={rho:.2f}$", fontsize=7.5, pad=3, linespacing=1.15)
        ax.set_xlabel("key frame $j$", fontsize=7, labelpad=1)
        if n == 0:
            ax.set_ylabel("query frame $i$", fontsize=7)
        else:
            ax.set_yticklabels([])
        ax.get_xticklabels()[0].set_color(style.REF)
        ax.get_xticklabels()[0].set_fontweight("bold")
    handles = [Rectangle((0, 0), 1, 1, color=c)
               for c in ("#3E4C59", style.PERQ, style.SHARED, style.REF, style.OMIT)]
    labels = ["dense key", "per-query key", "shared key", "reference frame 0", "omitted"]
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.07),
               handlelength=1.2, columnspacing=1.2)
    fig.subplots_adjust(wspace=0.18)
    style.save(fig, out, "fig1_attention_patterns")
    plt.close(fig)


# --------------------------------------------------------------------------- overview
def _box(ax, x, y, w, h, text, fc="#F4F6F8", ec="#3E4C59", lw=0.8, ls="-", fs=6.5, color="black"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.02",
                                fc=fc, ec=ec, lw=lw, ls=ls, mutation_aspect=0.3))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color,
                linespacing=1.25)


def _arrow(ax, x0, y0, x1, y1, color="#3E4C59"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7,
                                 lw=0.9, color=color, shrinkA=0, shrinkB=0))


def _tokens(ax, x, y, cam, reg, w=0.105, h=0.07):
    cw, rw = 0.012, 0.007
    ax.add_patch(Rectangle((x, y), cw, h, fc=cam, ec="white", lw=0.6))
    for r in range(4):
        ax.add_patch(Rectangle((x + cw + r * rw, y), rw, h, fc=reg, ec="white", lw=0.6))
    px = x + cw + 4 * rw
    ax.add_patch(Rectangle((px, y), w - (px - x), h, fc="#C9D3DD", ec="white", lw=0.6))
    ax.text(px + (w - (px - x)) / 2, y + h / 2, "1369 patch", ha="center", va="center", fontsize=5.5)


def fig_vggt_overview(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.16, 2.15))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    mid = 0.52

    # input frames
    for n in range(3, -1, -1):
        x, y = 0.010 + n * 0.009, mid - 0.02 - n * 0.05
        ec = style.REF if n == 0 else "#3E4C59"
        ax.add_patch(Rectangle((x, y), 0.055, 0.25, fc="white", ec=ec, lw=1.3 if n == 0 else 0.7))
    ax.text(0.038, mid + 0.30, "frame 0\n(reference)", color=style.REF, ha="center", fontsize=6.3)
    ax.text(0.052, mid - 0.25, "$S$ images", ha="center", va="top", fontsize=6.3)
    _arrow(ax, 0.095, mid + 0.05, 0.115, mid + 0.05)

    _box(ax, 0.115, mid - 0.08, 0.075, 0.26, "DINOv2\npatch\nembed", fs=6.3)
    _arrow(ax, 0.19, mid + 0.05, 0.208, mid + 0.05)

    # tokens of frame 0 and of the other frames
    _tokens(ax, 0.21, mid + 0.12, style.REF, "#F2C9A0")
    ax.text(0.262, mid + 0.22, "frame 0: its own camera\n+ 4 register tokens", ha="center",
            fontsize=5.8, color=style.REF)
    _tokens(ax, 0.21, mid - 0.06, "#6B7785", "#AEB8C2")
    ax.text(0.262, mid - 0.17, "frames $1..S{-}1$: one shared\ncamera + register set", ha="center",
            fontsize=5.8)
    ax.text(0.262, mid - 0.30, "$P = 1374$ tokens per frame", ha="center", fontsize=5.8, color="#444")
    _arrow(ax, 0.318, mid + 0.05, 0.338, mid + 0.05)

    # aggregator
    _box(ax, 0.338, 0.06, 0.375, 0.80, "", fc="white", lw=0.9)
    ax.text(0.5255, 0.92, "aggregator: 24 × (frame-wise block → global block)", ha="center",
            fontsize=6.8, fontweight="bold")
    _box(ax, 0.352, mid - 0.17, 0.12, 0.42, "frame-wise\nattention\n\nwithin each\nframe\n$S\\cdot P^2$", fs=6.3)
    _arrow(ax, 0.472, mid + 0.05, 0.49, mid + 0.05)
    _box(ax, 0.49, mid - 0.17, 0.21, 0.42, "", fc="#FFF6EE", ec=style.REF, lw=1.3, ls="--")
    ax.text(0.545, mid + 0.05, "global\nattention\n\nqueries: all\nkeys/values:\n$\\mathcal{N}(i)$ only",
            ha="center", va="center", fontsize=6.3, linespacing=1.25)
    S = 6
    mask = shared_mask(S, [0, 3])
    cw, ch = 0.0105, 0.05
    mx, my = 0.605, mid - 0.12
    for i in range(S):
        for j in range(S):
            fc = (style.REF if j == 0 else style.SHARED) if mask[i, j] else style.OMIT
            ax.add_patch(Rectangle((mx + j * cw, my + (S - 1 - i) * ch), cw, ch, fc=fc, ec="white", lw=0.4))
    ax.text(mx + S * cw / 2, my - 0.06, "frame mask", ha="center", fontsize=6, color=style.REF,
            fontweight="bold")
    ax.text(0.5255, 0.13, "only the global blocks change: weights, frame-wise blocks,\n"
            "MLPs and heads are untouched; the same mask in all 24 blocks",
            ha="center", va="center", fontsize=5.8, style="italic", color="#444")

    # heads
    _arrow(ax, 0.713, mid + 0.18, 0.74, 0.74)
    _arrow(ax, 0.713, mid - 0.08, 0.74, 0.30)
    _box(ax, 0.74, 0.60, 0.25, 0.28, "camera head (last layer)\nevery pose is expressed\nrelative to frame 0",
         fc="#FFF6EE", ec=style.REF, fs=6.2)
    _box(ax, 0.74, 0.12, 0.25, 0.30, "DPT depth head\n(layers 4, 11, 17, 23)\ndepth of each frame\nin its own camera", fs=6.2)
    ax.text(0.865, 0.51, "pose needs frame 0; depth does not", ha="center", fontsize=5.9,
            color=style.REF)
    style.save(fig, out, "fig_vggt_overview")
    plt.close(fig)


# --------------------------------------------------------------------------- reference ablation
def fig_reference_ablation(out: Path) -> None:
    groups = [
        ("Per-query graph (uniform, $k=3$)\nhub at frame 0 vs. middle frame", PERQ_ANCHOR, PERQ_MID),
        ("Shared evenly spaced set ($m=6$)\nfrom frame 0 vs. shifted", SHARED_K6, SHARED_SHIFT),
        ("Shared DPP set ($m=6$)\nstart at frame 0 vs. middle frame", BLAZE_K6, BLAZE_MID),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.0), sharey=True)
    y = np.arange(len(DATASETS))[::-1]
    for ax, (title, with0, without0) in zip(axes, groups):
        for yi, ds in zip(y, DATASETS):
            a, b = with0[ds], without0[ds]
            ax.plot([DENSE[ds]], [yi], marker="|", color=style.DENSE, markersize=9, mew=1.2)
            if b is None:
                ax.text(a - 3, yi, "not run", va="center", ha="right", fontsize=6, color=style.NOREF)
                ax.plot(a, yi, "o", color=style.REF, markersize=4.5)
                continue
            ax.plot([b, a], [yi, yi], color="#C5CCD3", lw=2, solid_capstyle="round", zorder=1)
            ax.plot(b, yi, "o", mfc="white", mec=style.NOREF, mew=1.2, markersize=4.5, zorder=2)
            ax.plot(a, yi, "o", color=style.REF, markersize=4.5, zorder=3)
            ax.text((a + b) / 2, yi + 0.22, f"+{a - b:.1f}", ha="center", fontsize=5.8, color="#555")
        ax.set_title(title, fontsize=7.5)
        ax.set_xlim(15, 95)
        ax.set_xlabel("pose AUC@30", labelpad=1)
        ax.grid(axis="x", color="#E5E8EB", lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([d + ("*" if d == "CO3D bottle" else "") for d in DATASETS])
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=style.REF, label="contains frame 0"),
        plt.Line2D([], [], marker="o", ls="", mfc="white", mec=style.NOREF, label="same rule without frame 0"),
        plt.Line2D([], [], marker="|", ls="", color=style.DENSE, markersize=9, label="dense VGGT"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.16))
    fig.text(0.01, -0.12, "*CO3D: $S\\leq72$, shared $\\rho=0.090$; scene datasets $S=48$, $\\rho=0.125$ "
             "(RealEstate10K $S=24$, $\\rho=0.25$).", fontsize=6)
    fig.subplots_adjust(wspace=0.08)
    style.save(fig, out, "fig_reference_ablation")
    plt.close(fig)


# --------------------------------------------------------------------------- budget sweep
def fig_budget_sweep(out: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 1.95))
    for ax, (ds, (shared, blaze)) in zip(axes, SWEEP.items()):
        S = 24 if ds == "RealEstate10K" else 48
        x = np.arange(len(SWEEP_M))
        ax.axhline(DENSE[ds], color=style.DENSE, lw=0.8, ls=":", zorder=1)
        ax.plot(x, blaze, "s--", color=style.DPP, markersize=3.2, lw=1.1, label="DPP set (blaze:k$m$)")
        ax.plot(x, shared, "o-", color=style.SHARED, markersize=3.5, lw=1.3, label="evenly spaced (shared:k$m$)")
        for m in SWEEP_SIG.get(ds, ()):
            i = SWEEP_M.index(m)
            ax.text(x[i], shared[i] + 1.2, "*", ha="center", fontsize=9, color=style.SHARED)
        ax.set_xlim(-0.4, len(SWEEP_M) - 0.6)
        ax.set_xticks(x)
        if S == 48:
            ax.set_xticklabels([f"{m}\n{s}" for m, s in zip(SWEEP_M, SWEEP_SPEEDUP)], fontsize=6.3)
        else:
            ax.set_xticklabels([str(m) for m in SWEEP_M], fontsize=6.3)
        ax.minorticks_off()
        ax.set_title(f"{ds} ($S={S}$)", fontsize=7.5)
        ax.text(x[0], DENSE[ds] + 0.6, "dense", fontsize=6, va="bottom")
        lo = min(min(shared), min(blaze))
        ax.set_ylim(lo - 4, DENSE[ds] + 5)
        ax.grid(axis="y", color="#E5E8EB", lw=0.6)
    axes[0].set_ylabel("pose AUC@30")
    fig.text(0.5, -0.08, "shared frames $m$ (speedup at $S=48$, float32)", ha="center", fontsize=7.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.1))
    fig.text(0.99, -0.08, "* shared better, $p<0.05$", ha="right", fontsize=6)
    fig.subplots_adjust(wspace=0.32)
    style.save(fig, out, "fig_budget_sweep")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("release_work/handoff_2026-12-19/figures"))
    args = parser.parse_args()
    style.apply()
    fig_attention_patterns(args.out)
    fig_vggt_overview(args.out)
    fig_reference_ablation(args.out)
    fig_budget_sweep(args.out)


if __name__ == "__main__":
    main()
