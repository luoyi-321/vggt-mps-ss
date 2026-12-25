#!/usr/bin/env python3
"""Save VGGT predictions of ONE sequence under several key-set rules, for qualitative figures.

For every configuration it stores the predicted cameras (world-to-camera
extrinsics and intrinsics), the depth maps and their confidence, the frame mask
and the measured K/V fraction. The images and the ground truth (cameras, and depth for
CO3D) are stored once. The forward pass is the same float32 forward that the paper's tables
use.

Output: ``<out>/<config>.npz`` and ``<out>/inputs.npz``.  Plot with
``scripts/figures/plot_trajectories.py`` and ``scripts/figures/plot_co3d_qualitative.py``.

Examples::

    # scene dataset (poses.json layout of run_pose_scenes.py)
    python -u scripts/dump_qualitative.py --scene-dir ~/public/suvan_data/tartanair_seqs/<seq> \\
        --pose-convention c2w_ned --out results/qualitative/tartanair_<seq>

    # CO3D sequence (GT depth too), 72 evenly spaced frames
    python -u scripts/dump_qualitative.py --co3d-sequence co3d-main/hotdog/<seq> --num-views 72 \\
        --out results/qualitative/co3d_hotdog_<seq>

Take ``--pose-convention`` from ``pose_convention.chosen`` in the dataset's S=48 result JSON.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for extra in (PROJECT_ROOT / "src", PROJECT_ROOT / "scripts", PROJECT_ROOT / "repo" / "vggt"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

DEFAULT_CONFIGS = "dense,uniform,uniform+anchor,uniform+anchor@mid,shared:k6,shared:k6+anchor@half,blaze:k6"


def resolve_spec(spec: str, S: int) -> str:
    """``shared:k6+anchor@half`` -> the half-spacing shift used in the paper (s = floor(S / 2m))."""
    if spec.endswith("+anchor@half"):
        base = spec[: -len("+anchor@half")]
        m = int(base.split(":k")[1])
        return f"{base}+anchor@{S // (2 * m)}"
    return spec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--scene-dir", type=Path, help="folder with images/ and poses.json")
    src.add_argument("--co3d-sequence", type=Path, help="CO3D sequence folder (images/, depths/, ...)")
    parser.add_argument("--num-views", type=int, default=0, help="frames (0 = all; CO3D: evenly spaced)")
    parser.add_argument("--pose-convention", default="w2c", help="scene datasets only (see run_pose_scenes.py)")
    parser.add_argument("--configs", default=DEFAULT_CONFIGS,
                        help="comma list; '+anchor@half' = shared set shifted by half a spacing")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image-scale", type=float, default=0.5, help="downscale of the stored RGB images")
    parser.add_argument("--light", action="store_true",
                        help="keep only the aggregator layers the camera/depth heads read (still float32; "
                             "same cameras and depth, ~20 GB less at 72 frames; see run_long_sequences.py)")
    args = parser.parse_args()

    import torch
    from evaluate_vggt import clear_memory, find_images, get_device, load_model
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    from vggt_mps.cosa_baselines import last_graph_statistics, make_vggt_frame_graph_sparse
    from vggt_mps.cosa_v2 import remove_vggt_cosa_v2

    device = get_device()
    if device.type != "cuda":
        print("warning: no CUDA device; this will be very slow")

    tmp_dir = None
    gt_depth = None
    if args.co3d_sequence is not None:
        from run_ablations import load_co3d_gt_depths, original_frame_name, prepare_co3d_image_dir
        from vggt_mps.co3d_utils import load_co3d_gt_extrinsics

        tmp_dir = prepare_co3d_image_dir(args.co3d_sequence, args.num_views or 10_000)
        image_dir = tmp_dir
        names = [p.name for p in find_images(image_dir, 10_000)]
        gt = load_co3d_gt_extrinsics(args.co3d_sequence, [original_frame_name(n) for n in names])
        depths = load_co3d_gt_depths(args.co3d_sequence, names)
        if any(d is not None for d in depths):
            shape = next(d.shape for d in depths if d is not None)
            gt_depth = np.stack([d if d is not None else np.zeros(shape, np.float32) for d in depths])
    else:
        from run_pose_scenes import load_extrinsics

        image_dir = args.scene_dir / "images"
        names = [p.name for p in find_images(image_dir, args.num_views or 10_000)]
        if args.num_views and len(names) > args.num_views:
            names = names[: args.num_views]
        gt = load_extrinsics(args.scene_dir, names, args.pose_convention)

    paths = [str(image_dir / n) for n in names]
    images = load_and_preprocess_images(paths).to(device)
    S = images.shape[0]
    print(f"{S} frames, image tensor {tuple(images.shape)}")

    args.out.mkdir(parents=True, exist_ok=True)
    rgb = images.permute(0, 2, 3, 1).cpu().numpy()
    if args.image_scale != 1.0:
        step = max(1, int(round(1 / args.image_scale)))
        rgb = rgb[:, ::step, ::step]
    np.savez_compressed(
        args.out / "inputs.npz",
        images=(rgb * 255).astype(np.uint8), names=np.array(names),
        gt_extrinsic=gt if gt is not None else np.zeros(0),
        gt_depth=gt_depth.astype(np.float16) if gt_depth is not None else np.zeros(0),
    )

    model = load_model(device, mode="dense")
    if args.light:
        from run_long_sequences import install_light_aggregator
        install_light_aggregator(model)  # before any sparse controller, which restores it on removal
    meta = {"frames": S, "source": str(args.co3d_sequence or args.scene_dir), "configs": {}}
    for raw in [c.strip() for c in args.configs.split(",") if c.strip()]:
        spec = resolve_spec(raw, S)
        print(f"--- {raw} ({spec}) ---")
        remove_vggt_cosa_v2(model)
        if spec != "dense":
            make_vggt_frame_graph_sparse(model, graph=spec, k_nearest=args.k, seed=0)
        with torch.no_grad():
            pred = model(images)
        extri, intri = pose_encoding_to_extri_intri(pred["pose_enc"], images.shape[-2:])
        stats = last_graph_statistics(model) if spec != "dense" else None
        controller = getattr(model, "_cosa_v2_controller", None)
        mask = getattr(controller, "last_frame_mask", None)
        arrays = {
            "extrinsic": extri[0].float().cpu().numpy(),
            "intrinsic": intri[0].float().cpu().numpy(),
            "depth": pred["depth"][0, ..., 0].float().cpu().numpy().astype(np.float16),
            "depth_conf": pred["depth_conf"][0].float().cpu().numpy().astype(np.float16),
            "spec": np.array(spec),
        }
        if mask is not None:
            m = mask.bool().cpu().numpy()
            arrays["frame_mask"] = m[0] if m.ndim == 3 else m
        np.savez_compressed(args.out / f"{raw.replace('/', '_')}.npz", **arrays)
        meta["configs"][raw] = {"spec": spec, "kv_fraction": (stats or {}).get("kv_fraction", 1.0)}
        del pred
        remove_vggt_cosa_v2(model)
        clear_memory()

    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))
    if tmp_dir is not None:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
