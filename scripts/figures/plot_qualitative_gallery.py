#!/usr/bin/env python3
"""Gallery of camera trajectories: one row per sequence, one column per configuration.

Reads several ``scripts/dump_qualitative.py`` folders (any mix of CO3D categories and scene
datasets) and draws the Sim(3)-aligned camera centres of every configuration against ground
truth, with AUC@30 in each panel. Each row has its own projection (the two main axes of its GT
trajectory) and scale, shared by all panels of that row. Optional ``--points`` adds the fused
point cloud of the dense and anchored shared runs for CO3D rows.

Example::

    python scripts/figures/plot_qualitative_gallery.py results/qualitative/gallery/* \\
        --configs dense,uniform,uniform+anchor,shared:k6,shared:k6+anchor@half \\
        --name fig_gallery_co3d
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402
from plot_trajectories import COLORS, LABELS, centres, shared_members, umeyama  # noqa: E402


def load_pose_metrics():
    try:
        from vggt_mps.pose_metrics import pose_metrics
    except ImportError:
        metric_dir = Path(__file__).resolve().parents[2] / "src" / "vggt_mps"
        sys.path.insert(0, str(metric_dir))
        from pose_metrics import pose_metrics
    return pose_metrics


def row_label(dump: Path) -> str:
    meta = json.loads((dump / "meta.json").read_text()) if (dump / "meta.json").exists() else {}
    src = Path(meta.get("source", dump.name))
    parts = src.parts
    if "co3d" in str(src).lower() and len(parts) >= 2:
        name = f"CO3D {parts[-2]}\n{parts[-1]}"
    else:
        ds = next((d for d, k in (("TUM", "tum"), ("TartanAir", "tartan"), ("7-Scenes", "scenes"),
                                  ("RealEstate10K", "re10k")) if k in str(src).lower()), "")
        name = f"{ds}\n{'/'.join(parts[-2:]) if ds == 'TartanAir' else parts[-1]}".strip()
    return f"{name.replace('rgbd_dataset_', '')}\nS = {meta.get('frames', '?')}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dumps", nargs="+", type=Path)
    parser.add_argument("--configs", default="dense,uniform,uniform+anchor,shared:k6,shared:k6+anchor@half")
    parser.add_argument("--out", type=Path, default=Path("release_work/handoff_2026-12-19/figures"))
    parser.add_argument("--name", default="fig_gallery")
    parser.add_argument("--max-rows", type=int, default=12, help="split into several files above this")
    args = parser.parse_args()
    style.apply()
    pose_metrics = load_pose_metrics()

    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    # only finished dumps: dump_qualitative writes meta.json after the last configuration
    dumps = [d for d in args.dumps if (d / "inputs.npz").exists() and (d / "meta.json").exists()]
    skipped = [d for d in args.dumps if d not in dumps]
    if skipped:
        print("unfinished (no meta.json), skipped:", *skipped, sep="\n  ")
    if not dumps:
        raise SystemExit("no dump folders")

    summary = {}
    for part, start in enumerate(range(0, len(dumps), args.max_rows)):
        rows = dumps[start:start + args.max_rows]
        # square panels: the height follows the panel width, so no empty band at the top
        W, left, right, wsp, hsp = 1.45 * len(configs) + 0.9, 0.16, 0.99, 0.06, 0.08
        panel = W * (right - left) / (len(configs) + wsp * (len(configs) - 1))
        top_in, bottom_in = 0.35, 0.45
        H = panel * (len(rows) + hsp * (len(rows) - 1)) + top_in + bottom_in
        fig, axes = plt.subplots(len(rows), len(configs), figsize=(W, H), squeeze=False)
        for r, dump in enumerate(rows):
            inputs = np.load(dump / "inputs.npz")
            gt = inputs["gt_extrinsic"].astype(np.float64)
            gt_c = centres(gt)
            _, _, Vt = np.linalg.svd(gt_c - gt_c.mean(0))
            P = Vt[:2].T
            g2 = (gt_c - gt_c.mean(0)) @ P
            lim = float(np.abs(g2).max()) * 1.3 + 1e-9  # square panels, same scale within a row
            summary[dump.name] = {}
            for c, cfg in enumerate(configs):
                ax = axes[r, c]
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_color("#DDDDDD")
                f = dump / f"{cfg}.npz"
                if r == 0:
                    ax.set_title(LABELS.get(cfg, cfg), fontsize=7.5)
                if not f.exists():
                    ax.text(0.5, 0.5, "not run", ha="center", va="center", fontsize=6, color="#888",
                            transform=ax.transAxes)
                    continue
                d = np.load(f)
                pred = d["extrinsic"].astype(np.float64)
                s, R, t = umeyama(centres(pred), gt_c)
                p_c = (s * (R @ centres(pred).T)).T + t
                p2 = (p_c - gt_c.mean(0)) @ P
                score = pose_metrics(pred, gt).get("auc30", float("nan")) * 100
                summary[dump.name][cfg] = round(score, 1)
                color = COLORS.get(cfg, style.SHARED)
                ax.plot(g2[:, 0], g2[:, 1], color="#9AA1A8", lw=1.5, ls="--", zorder=1)
                ax.plot(p2[:, 0], p2[:, 1], "-", color=color, lw=0.7, zorder=2)
                ax.scatter(p2[:, 0], p2[:, 1], s=2, color=color, zorder=3)
                if "frame_mask" in d and cfg.startswith(("shared", "blaze")):
                    mem = shared_members(d["frame_mask"])
                    ax.scatter(p2[mem, 0], p2[mem, 1], s=14, facecolors="none", edgecolors=color, lw=0.7, zorder=4)
                ax.scatter([p2[0, 0]], [p2[0, 1]], marker="*", s=36, color=style.REF, zorder=5,
                           edgecolors="white", lw=0.3)
                ax.text(0.04, 0.04, f"{score:.1f}", transform=ax.transAxes, fontsize=6.5,
                        color=color, fontweight="bold")
                ax.set_xlim(-lim, lim)
                ax.set_ylim(-lim, lim)
                ax.set_aspect("equal", adjustable="box")
            axes[r, 0].set_ylabel(row_label(dump), fontsize=6, rotation=0, ha="right", va="center", labelpad=4)
        handles = [
            plt.Line2D([], [], color="#9AA1A8", lw=1.5, ls="--", label="ground truth"),
            plt.Line2D([], [], color=style.SHARED, lw=0.7, marker=".", label="prediction (Sim(3)-aligned)"),
            plt.Line2D([], [], ls="", marker="*", color=style.REF, markersize=6, label="frame 0"),
            plt.Line2D([], [], ls="", marker="o", mfc="none", mec=style.SHARED, label="shared key frames"),
        ]
        fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.57, 0.0))
        fig.text(right, 1.0 - 0.05 / H, "number in panel: pose AUC@30", ha="right", va="top", fontsize=6, color="#555")
        fig.subplots_adjust(wspace=wsp, hspace=hsp, left=left, right=right,
                            top=1 - top_in / H, bottom=bottom_in / H)
        name = args.name if len(dumps) <= args.max_rows else f"{args.name}_{part + 1}"
        style.save(fig, args.out, name)
        plt.close(fig)
    (args.out / f"{args.name}_auc.json").write_text(json.dumps(summary, indent=1))
    print(f"AUC@30 per panel -> {args.out / (args.name + '_auc.json')}")


if __name__ == "__main__":
    main()
