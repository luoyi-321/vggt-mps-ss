#!/usr/bin/env python3
"""Predicted vs. ground-truth camera trajectories, one panel per configuration.

Reads a folder that ``scripts/dump_qualitative.py`` wrote. The predicted camera centres are
aligned to the GT centres with a similarity transform (Umeyama). The plot is a projection onto
the two main axes of the GT trajectory. Frame 0 is a star, the frames in a shared key set are
ringed, and each panel title gives the ATE after alignment and the pair AUC@30.

Example::

    python scripts/figures/plot_trajectories.py results/qualitative/tartanair_<seq> \\
        --configs dense,uniform,uniform+anchor,shared:k6,shared:k6+anchor@half \\
        --out release_work/handoff_2026-12-19/figures --name fig_traj_tartanair
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import style  # noqa: E402

LABELS = {
    "dense": "dense",
    "uniform": "per-query",
    "uniform+anchor": "per-query + anchor",
    "uniform+anchor@mid": "per-query + mid hub",
    "shared:k6": "shared, frame 0",
    "shared:k6+anchor@half": "shared, shifted",
    "blaze:k6": "DPP set",
}
COLORS = {
    "dense": style.DENSE, "uniform": style.PERQ, "uniform+anchor": style.PERQ,
    "uniform+anchor@mid": style.PERQ, "shared:k6": style.SHARED,
    "shared:k6+anchor@half": style.NOREF, "blaze:k6": style.DPP,
}


def centres(extrinsic: np.ndarray) -> np.ndarray:
    R, t = extrinsic[:, :, :3], extrinsic[:, :, 3]
    return -np.einsum("sji,sj->si", R, t)


def umeyama(src: np.ndarray, dst: np.ndarray):
    """s, R, t minimising ||dst - (s R src + t)||."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    E = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        E[2, 2] = -1
    R = U @ E @ Vt
    var = (xs**2).sum() / len(src)
    s = np.trace(np.diag(D) @ E) / max(var, 1e-12)
    return s, R, mu_d - s * R @ mu_s


def shared_members(mask: np.ndarray) -> np.ndarray:
    """Columns every query reads (the shared key set), or empty."""
    cols = np.flatnonzero(mask.all(axis=0))
    return cols if len(cols) < mask.shape[0] else np.array([], int)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dump_dir", type=Path)
    parser.add_argument("--configs", default="dense,uniform,uniform+anchor,shared:k6,shared:k6+anchor@half")
    parser.add_argument("--out", type=Path, default=Path("release_work/handoff_2026-12-19/figures"))
    parser.add_argument("--name", default="fig_trajectories")
    parser.add_argument("--title", default="")
    args = parser.parse_args()
    style.apply()

    inputs = np.load(args.dump_dir / "inputs.npz")
    gt = inputs["gt_extrinsic"]
    if gt.size == 0:
        raise SystemExit("no GT cameras in inputs.npz")
    gt_c = centres(gt)
    # projection plane: two main axes of the GT trajectory
    _, _, Vt = np.linalg.svd(gt_c - gt_c.mean(0))
    P = Vt[:2].T

    try:
        from vggt_mps.pose_metrics import pose_metrics
    except ImportError:
        pose_metrics = None

    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    fig, axes = plt.subplots(1, len(configs), figsize=(1.45 * len(configs), 1.9))
    axes = np.atleast_1d(axes)
    g2 = (gt_c - gt_c.mean(0)) @ P
    for ax, cfg in zip(axes, configs):
        f = args.dump_dir / f"{cfg.replace('/', '_')}.npz"
        if not f.exists():
            ax.set_title(f"{LABELS.get(cfg, cfg)}\n(missing)", fontsize=7)
            ax.axis("off")
            continue
        d = np.load(f)
        pred = d["extrinsic"].astype(np.float64)
        s, R, t = umeyama(centres(pred), gt_c)
        p_c = (s * (R @ centres(pred).T)).T + t
        ate = float(np.sqrt(((p_c - gt_c) ** 2).sum(1).mean()))
        auc = pose_metrics(pred, gt.astype(np.float64)).get("auc30", float("nan")) * 100 if pose_metrics else float("nan")
        p2 = (p_c - gt_c.mean(0)) @ P
        color = COLORS.get(cfg, style.SHARED)
        ax.plot(g2[:, 0], g2[:, 1], "-", color="#BBBBBB", lw=1.6, zorder=1)
        ax.plot(p2[:, 0], p2[:, 1], "-", color=color, lw=0.9, zorder=2)
        ax.scatter(p2[:, 0], p2[:, 1], s=3, color=color, zorder=3)
        if "frame_mask" in d:
            mem = shared_members(d["frame_mask"])
            ax.scatter(p2[mem, 0], p2[mem, 1], s=22, facecolors="none", edgecolors=color, lw=0.9, zorder=4)
        ax.scatter([p2[0, 0]], [p2[0, 1]], marker="*", s=55, color=style.REF, zorder=5, edgecolors="white", lw=0.4)
        ax.set_title(f"{LABELS.get(cfg, cfg)}\nAUC@30 {auc:.1f}\nATE {ate:.3f}", fontsize=6.3, linespacing=1.1)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#DDDDDD")
    handles = [
        plt.Line2D([], [], color="#BBBBBB", lw=1.6, label="ground truth"),
        plt.Line2D([], [], color=style.SHARED, lw=0.9, marker=".", label="prediction (Sim(3)-aligned)"),
        plt.Line2D([], [], ls="", marker="*", color=style.REF, markersize=7, label="frame 0"),
        plt.Line2D([], [], ls="", marker="o", mfc="none", mec=style.SHARED, label="shared key frames"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.08))
    if args.title:
        fig.suptitle(args.title, fontsize=8, y=1.05)
    fig.subplots_adjust(wspace=0.08)
    style.save(fig, args.out, args.name)


if __name__ == "__main__":
    main()
