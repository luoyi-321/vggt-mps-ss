#!/usr/bin/env python3
"""Scaling with the number of frames, from ``scripts/run_long_sequences.py`` JSONs.

Panels: (a) forward time and (b) speedup over dense, both against S; (c) pose AUC@30 against S,
when the JSON holds pose metrics. Values are means over the sequences that finished the
configuration at that S. Points that ran out of memory or were skipped are left out, and the
script prints them.

Example::

    python scripts/figures/plot_scaling.py results/long/tum.json results/long/tartanair.json \\
        --configs dense,uniform+anchor,shared:k6,shared:k16,shared:k32,shared:k16+anchor@half,blaze:k16 \\
        --name fig_scaling_long
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402

STYLE = {
    "dense": (style.DENSE, "-", "o", "dense"),
    "uniform+anchor": (style.PERQ, "-", "^", "per-query + anchor"),
    "shared:k6": (style.SHARED, "-", "o", "shared, m=6"),
    "shared:k16": (style.SHARED, "--", "o", "shared, m=16"),
    "shared:k32": (style.SHARED, ":", "o", "shared, m=32"),
    "shared:k16+anchor@half": (style.NOREF, "--", "o", "shared m=16, shifted"),
    "blaze:k6": (style.DPP, "-", "s", "DPP, m=6"),
    "blaze:k16": (style.DPP, "--", "s", "DPP, m=16"),
    "blaze:k16+anchor@mid": (style.NOREF, ":", "s", "DPP m=16, start mid"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--configs", default=None)
    parser.add_argument("--out", type=Path, default=Path("release_work/handoff_2026-12-19/figures"))
    parser.add_argument("--name", default="fig_scaling")
    args = parser.parse_args()
    style.apply()

    time_ = defaultdict(lambda: defaultdict(list))
    auc = defaultdict(lambda: defaultdict(list))
    dense_time = defaultdict(dict)  # (file, seq@S) -> dense ms
    missing = []
    dtypes = set()
    for f in args.files:
        data = json.loads(f.read_text())
        dtypes.add(data.get("dtype", "?"))
        for key, entry in data["sequences"].items():
            S = entry["n_images"]
            for cfg, r in entry["configurations"].items():
                if r.get("status") != "ok":
                    missing.append(f"{f.name}:{key}:{cfg}:{r.get('status')}")
                    continue
                time_[cfg][S].append((f.name, key, r["time_ms"] / 1000))
                if r.get("auc30", -1) >= 0:
                    auc[cfg][S].append(100 * r["auc30"])
                if cfg == "dense":
                    dense_time[(f.name, key)] = r["time_ms"] / 1000

    configs = args.configs.split(",") if args.configs else sorted(time_)
    has_auc = any(auc[c] for c in configs)
    n = 3 if has_auc else 2
    fig, axes = plt.subplots(1, n, figsize=(2.4 * n, 2.0))
    for cfg in configs:
        if cfg not in time_:
            continue
        color, ls, mk, label = STYLE.get(cfg, ("#666", "-", "o", cfg))
        Ss = sorted(time_[cfg])
        t = [np.mean([v for _, _, v in time_[cfg][S]]) for S in Ss]
        axes[0].plot(Ss, t, ls=ls, marker=mk, color=color, ms=3, lw=1.1, label=label)
        sp_S, sp = [], []
        for S in Ss:
            ratios = [dense_time[(fn, k)] / v for fn, k, v in time_[cfg][S] if (fn, k) in dense_time]
            if ratios and cfg != "dense":
                sp_S.append(S)
                sp.append(np.mean(ratios))
        if sp:
            axes[1].plot(sp_S, sp, ls=ls, marker=mk, color=color, ms=3, lw=1.1)
        if has_auc and auc[cfg]:
            aS = sorted(auc[cfg])
            axes[2].plot(aS, [np.mean(auc[cfg][S]) for S in aS], ls=ls, marker=mk, color=color, ms=3, lw=1.1)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("forward time (s)")
    ymin, ymax = axes[0].get_ylim()
    ticks = [t for t in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000) if ymin <= t <= ymax]
    axes[0].set_yticks(ticks)
    axes[0].set_yticklabels([str(t) for t in ticks])
    axes[0].yaxis.set_minor_locator(plt.NullLocator())
    axes[1].set_xscale("log")
    axes[1].set_ylabel("speedup over dense")
    axes[1].axhline(1, color="#999", lw=0.6)
    if has_auc:
        axes[2].set_xscale("log")
        axes[2].set_ylabel("pose AUC@30")
    all_S = sorted({S for c in time_ for S in time_[c]})
    nseq = {S: len({(fn, k) for c in time_ for fn, k, _ in time_[c][S]}) for S in all_S}
    for ax, t in zip(axes, "abc"):
        ax.set_xticks(all_S)
        ax.set_xticklabels([str(S) for S in all_S])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_xlabel("frames $S$")
        ax.grid(color="#EEE", lw=0.6)
        ax.set_title(f"({t})", fontsize=8, loc="left")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 1.16))
    counts = ", ".join(f"S={S}: {nseq[S]}" for S in all_S)
    fig.text(0.99, -0.10, f"precision: {', '.join(sorted(dtypes))}; mean over sequences ({counts})",
             ha="right", fontsize=6)
    fig.subplots_adjust(wspace=0.35)
    style.save(fig, args.out, args.name)
    if missing:
        print(f"{len(missing)} entries not plotted (oom/skipped):")
        for m in missing[:40]:
            print("  ", m)


if __name__ == "__main__":
    main()
