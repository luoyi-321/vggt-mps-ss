#!/usr/bin/env python3
"""Per-sequence paired differences, the figure version of the paper's permutation tests.

One row per dataset and one column per comparison. Each dot is one sequence (config A minus
config B). The bar is the mean, and the text gives the wins and the sign-flip permutation p,
computed exactly as in ``scripts/paired_stats.py``.

Inputs are the multi-sequence result JSONs that the tables were made from
(``sequences -> <seq> -> configurations -> <config> -> auc30 / gt_abs_rel``).
Give each dataset as ``label=file1.json[+file2.json]``. When several files are given, the first
file that holds a config for a sequence is used, as in paired_stats.py.

Example::

    python scripts/figures/plot_paired_deltas.py \\
        --dataset "TartanAir=results/cosa_v2/scenes/tartanair_shared.json" \\
        --dataset "TUM=results/cosa_v2/scenes/tum_shared.json" \\
        --dataset "7-Scenes=results/cosa_v2/scenes/7scenes_shared.json" \\
        --dataset "RealEstate10K=results/cosa_v2/scenes/re10k_shared.json" \\
        --dataset "CO3D bottle=results/cosa_v2/bottle_shared.json" \\
        --pairs "shared:k6/uniform+anchor,shared:k6/blaze:k6,shared:k6/shared:k6+anchor@4" \\
        --metric auc30 --name fig_paired_shared
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import style  # noqa: E402
from paired_stats import METRICS, load_runs, metric_column, permutation_p  # noqa: E402

PRETTY = {
    "shared:k6": "shared:k6", "uniform+anchor": "per-query+anchor", "blaze:k6": "DPP",
    "uniform+anchor@mid": "mid hub", "uniform": "per-query",
}


def pretty(cfg: str) -> str:
    if "+anchor@" in cfg and cfg.startswith("shared"):
        return "shifted set"
    return PRETTY.get(cfg, cfg)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", action="append", required=True, help="label=file.json[+file2.json]")
    parser.add_argument("--pairs", required=True, help="A/B,A/B,... (A minus B)")
    parser.add_argument("--metric", default="auc30", choices=sorted(METRICS))
    parser.add_argument("--alias", action="append", default=[],
                        help="label:config=other per dataset, e.g. 'RealEstate10K:shared:k6+anchor@4=shared:k6+anchor@2'")
    parser.add_argument("--out", type=Path, default=Path("release_work/handoff_2026-12-19/figures"))
    parser.add_argument("--name", default="fig_paired_deltas")
    args = parser.parse_args()
    style.apply()

    scale, higher_better = METRICS[args.metric]
    pairs = [tuple(p.split("/", 1)) for p in args.pairs.split(",")]
    datasets = []
    for spec in args.dataset:
        label, files = spec.split("=", 1)
        datasets.append((label, load_runs([Path(f) for f in files.split("+")])))
    alias = {}
    for a in args.alias:
        left, right = a.split("=", 1)
        label, cfg = left.split(":", 1)
        alias[(label, cfg)] = right

    fig, axes = plt.subplots(1, len(pairs), figsize=(2.35 * len(pairs), 0.42 * len(datasets) + 0.7),
                             sharey=True, squeeze=False)
    axes = axes[0]
    for c, (a, b) in enumerate(pairs):
        ax = axes[c]
        ax.axvline(0, color="#999", lw=0.7)
        for r, (label, runs) in enumerate(datasets):
            ca = metric_column(runs, alias.get((label, a), a), args.metric)
            cb = metric_column(runs, alias.get((label, b), b), args.metric)
            shared = sorted(set(ca) & set(cb))
            y = len(datasets) - 1 - r
            if not shared:
                ax.text(0, y, "not run", ha="center", va="center", fontsize=6, color="#999")
                continue
            diff = np.array([ca[s] - cb[s] for s in shared]) * scale
            better = diff > 0 if higher_better else diff < 0
            jitter = np.random.default_rng(r).uniform(-0.17, 0.17, len(diff))
            ax.scatter(diff, y + jitter, s=7, c=np.where(better, style.SHARED, style.NOREF), lw=0, zorder=3)
            ax.plot([diff.mean()] * 2, [y - 0.3, y + 0.3], color=style.REF, lw=1.6, zorder=4)
            p = permutation_p(diff / scale)
            ax.text(0.99, y + 0.36, f"{int(better.sum())}/{len(diff)}  p={p:.3f}" if p >= 0.001 else
                    f"{int(better.sum())}/{len(diff)}  p<0.001", transform=ax.get_yaxis_transform(),
                    ha="right", va="center", fontsize=5.6, color="#333")
        unit = "AUC@30" if scale == 100 else args.metric
        ax.set_title(f"{pretty(a)} − {pretty(b)}", fontsize=7.5)
        ax.set_xlabel(f"Δ {unit} per sequence", fontsize=7)
        ax.grid(axis="x", color="#EEE", lw=0.6)
    axes[0].set_ylim(-0.5, len(datasets) - 0.4)
    axes[0].set_yticks(range(len(datasets)))
    axes[0].set_yticklabels([d[0] for d in datasets][::-1])
    handles = [
        plt.Line2D([], [], ls="", marker="o", color=style.SHARED, markersize=3.5, label="first config better"),
        plt.Line2D([], [], ls="", marker="o", color=style.NOREF, markersize=3.5, label="second config better"),
        plt.Line2D([], [], color=style.REF, lw=1.6, label="mean"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(wspace=0.08, top=1 - 0.45 / fig.get_figheight())
    style.save(fig, args.out, args.name)


if __name__ == "__main__":
    main()
