#!/usr/bin/env python3
"""Qualitative CO3D figures from a ``scripts/dump_qualitative.py --co3d-sequence`` folder.

Two figures:

* ``<name>_depth``  -- for a few frames: RGB, GT depth, then the per-pixel AbsRel error of every
  configuration after per-frame median scaling, the same alignment as in Table 7. This shows that
  depth survives sparsification.
* ``<name>_points`` -- the fused point cloud of all frames per configuration. Depth is unprojected
  with the predicted cameras, and the predicted cameras are Sim(3)-aligned to GT. A wrong pose
  shows up as duplicated or smeared geometry, so this figure shows that pose does not survive.

Example::

    python scripts/figures/plot_co3d_qualitative.py results/qualitative/co3d_hotdog_<seq> \\
        --configs dense,uniform,uniform+anchor,shared:k6,shared:k6+anchor@half --frames 10,40
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402
from plot_trajectories import LABELS, centres, umeyama  # noqa: E402


def abs_rel_map(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    valid = gt > 0
    out = np.full(gt.shape, np.nan, np.float32)
    if valid.sum() < 10:
        return out
    scale = np.median(gt[valid]) / max(np.median(pred[valid]), 1e-8)
    out[valid] = np.abs(scale * pred[valid] - gt[valid]) / gt[valid]
    return out


def fused_points(d, step: int, conf_quantile: float, max_points: int, gt_c: np.ndarray, rng):
    extri = d["extrinsic"].astype(np.float64)
    intri = d["intrinsic"].astype(np.float64)
    depth = d["depth"].astype(np.float32)[:, ::step, ::step]
    conf = d["depth_conf"].astype(np.float32)[:, ::step, ::step]
    S, H, W = depth.shape
    s, Ra, ta = umeyama(centres(extri), gt_c)
    v, u = np.mgrid[0:H, 0:W]
    pts, idx = [], []
    thr = np.quantile(conf, conf_quantile)
    for i in range(S):
        K = intri[i].copy()
        K[:2] /= step
        z = depth[i]
        keep = (conf[i] >= thr) & (z > 0)
        x = (u[keep] - K[0, 2]) * z[keep] / K[0, 0]
        y = (v[keep] - K[1, 2]) * z[keep] / K[1, 1]
        cam = np.stack([x, y, z[keep]], 1)
        R, t = extri[i, :, :3], extri[i, :, 3]
        world = (cam - t) @ R          # R^T (X_c - t)
        world = s * world @ Ra.T + ta  # Sim(3) into the GT frame
        pts.append(world)
        idx.append(np.stack([np.full(keep.sum(), i), v[keep], u[keep]], 1))
    pts, idx = np.concatenate(pts), np.concatenate(idx)
    if len(pts) > max_points:
        sel = rng.choice(len(pts), max_points, replace=False)
        pts, idx = pts[sel], idx[sel]
    return pts, idx


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dump_dir", type=Path)
    parser.add_argument("--configs", default="dense,uniform,uniform+anchor,shared:k6,shared:k6+anchor@half")
    parser.add_argument("--frames", default="", help="frame indices for the depth figure (default: 2 frames)")
    parser.add_argument("--out", type=Path, default=Path("release_work/handoff_2026-12-19/figures"))
    parser.add_argument("--name", default="fig_co3d_qualitative")
    parser.add_argument("--max-points", type=int, default=60_000)
    parser.add_argument("--conf-quantile", type=float, default=0.5)
    parser.add_argument("--vmax", type=float, default=0.05)
    args = parser.parse_args()
    style.apply()
    rng = np.random.default_rng(0)

    inputs = np.load(args.dump_dir / "inputs.npz")
    images, gt_depth, gt = inputs["images"], inputs["gt_depth"], inputs["gt_extrinsic"]
    configs = [c for c in (s.strip() for s in args.configs.split(",")) if (args.dump_dir / f"{c}.npz").exists()]
    data = {c: np.load(args.dump_dir / f"{c}.npz") for c in configs}
    S = images.shape[0]
    frames = [int(f) for f in args.frames.split(",")] if args.frames else [S // 6, S // 2 + 1]

    # ---- depth error figure (cropped to the GT-depth region: CO3D depth covers the object only)
    if gt_depth.size:
        cols = 2 + len(configs)
        fig, axes = plt.subplots(len(frames), cols, figsize=(0.95 * cols, 1.05 * len(frames) + 0.35),
                                 squeeze=False)
        cmap = plt.get_cmap("magma").copy()
        cmap.set_bad("#EEEEEE")
        for r, f in enumerate(frames):
            g = gt_depth[f].astype(np.float32)
            ys, xs = np.nonzero(g > 0)
            if len(ys):
                pad = int(0.25 * max(np.ptp(ys), np.ptp(xs))) + 4
                y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, g.shape[0])
                x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, g.shape[1])
            else:
                y0, y1, x0, x1 = 0, g.shape[0], 0, g.shape[1]
            crop = (slice(y0, y1), slice(x0, x1))
            img = images[f]
            sy, sx = img.shape[0] / g.shape[0], img.shape[1] / g.shape[1]
            axes[r, 0].imshow(img[int(y0 * sy):int(y1 * sy), int(x0 * sx):int(x1 * sx)])
            axes[r, 1].imshow(np.where(g > 0, g, np.nan)[crop], cmap="viridis")
            for c, cfg in enumerate(configs):
                err = abs_rel_map(data[cfg]["depth"][f].astype(np.float32), g)
                im = axes[r, 2 + c].imshow(err[crop], cmap=cmap, vmin=0, vmax=args.vmax)
                axes[r, 2 + c].set_xlabel(f"{np.nanmean(err):.3f}", fontsize=6, labelpad=1.5)
                if r == 0:
                    axes[r, 2 + c].set_title(LABELS.get(cfg, cfg).replace(" + ", "\n+ ").replace(", ", ",\n"),
                                             fontsize=6.3)
            axes[r, 0].set_ylabel(f"frame {f}", fontsize=6.5)
        axes[0, 0].set_title("input", fontsize=6.3)
        axes[0, 1].set_title("GT depth", fontsize=6.3)
        for ax in axes.ravel():
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
        cb = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01)
        cb.set_label("AbsRel (median-scaled)", fontsize=6)
        cb.ax.tick_params(labelsize=5.5)
        fig.text(0.02, 0.02, "number under each map: mean AbsRel of that frame", fontsize=5.5)
        style.save(fig, args.out, f"{args.name}_depth")
        plt.close(fig)

    # ---- fused point clouds
    gt_c = centres(gt.astype(np.float64))
    step = max(1, round(data[configs[0]]["depth"].shape[1] / images.shape[1]))
    clouds = {c: fused_points(data[c], step, args.conf_quantile, args.max_points, gt_c, rng) for c in configs}
    ref = clouds.get("dense", next(iter(clouds.values())))[0]
    lo, hi = np.percentile(ref, 2, axis=0), np.percentile(ref, 98, axis=0)
    centre = (lo + hi) / 2
    _, _, Vt = np.linalg.svd(ref - ref.mean(0), full_matrices=False)
    P = Vt[[0, 1]].T
    lim = np.abs((ref - centre) @ P).max(0) * 1.15
    fig, axes = plt.subplots(1, len(configs), figsize=(1.5 * len(configs), 1.6))
    for ax, cfg in zip(np.atleast_1d(axes), configs):
        pts, idx = clouds[cfg]
        xy = (pts - centre) @ P
        colors = images[idx[:, 0], np.minimum(idx[:, 1], images.shape[1] - 1),
                        np.minimum(idx[:, 2], images.shape[2] - 1)] / 255.0
        ax.scatter(xy[:, 0], xy[:, 1], c=colors, s=0.15, linewidths=0)
        cam = ((gt_c - centre) @ P)
        ax.scatter(cam[0, 0], cam[0, 1], marker="*", s=40, color=style.REF, edgecolors="white", lw=0.3)
        ax.set_xlim(-lim[0], lim[0])
        ax.set_ylim(-lim[1], lim[1])
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(LABELS.get(cfg, cfg), fontsize=6.8)
    style.save(fig, args.out, f"{args.name}_points")


if __name__ == "__main__":
    main()
