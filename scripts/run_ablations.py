#!/usr/bin/env python3
"""
Ablation Study Driver Script — CO3D Real Image Edition

Runs systematic ablation studies on REAL CO3D dataset images (tv category).
Evaluates both efficiency and depth quality against CO3D ground-truth.

Ablation studies:
1. k-nearest: Test different k values (3, 5, 10, 15, 20, 30)
2. threshold: Test different τ values (0.5, 0.6, 0.7, 0.8, 0.9)
3. mask_type: Compare covisibility, random, and sliding window masks
4. soft_mask: Compare hard vs soft probabilistic masks
5. temperature: Test different soft mask temperatures

Usage:
    # Use real CO3D tv images (default)
    python scripts/run_ablations.py --ablation k_nearest
    python scripts/run_ablations.py --ablation threshold --tau-values 0.5,0.6,0.7,0.8,0.9
    python scripts/run_ablations.py --ablation mask_type
    python scripts/run_ablations.py --ablation soft_mask

    # Specify CO3D category and sequence
    python scripts/run_ablations.py --ablation k_nearest --co3d-category tv --sequence 396_49386_97450

    # Run across multiple CO3D sequences
    python scripts/run_ablations.py --ablation k_nearest --multi-sequence --max-sequences 5

    # Control number of views sampled per sequence
    python scripts/run_ablations.py --ablation k_nearest --num-views 6

    # Legacy: use a custom image directory
    python scripts/run_ablations.py --ablation k_nearest --image-dir data/real_data/bottle_cap --images 50
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

# Project root
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))


# ═══════════════════════════════════════════════════════════════
# CO3D Dataset Helpers
# ═══════════════════════════════════════════════════════════════

def find_co3d_sequences(co3d_dir: Path, max_sequences: int = 0, min_frames: int = 0) -> List[Path]:
    """Find valid CO3D sequences (directories with an images/ subfolder), in sorted order.

    ``min_frames`` skips sequences with fewer images, so that every sequence
    gives the requested number of views.
    """
    sequences = []
    for d in sorted(co3d_dir.iterdir()):
        if d.is_dir() and (d / "images").is_dir():
            if min_frames > 0:
                n = sum(1 for p in (d / "images").iterdir() if p.suffix.lower() in (".jpg", ".png"))
                if n < min_frames:
                    continue
            sequences.append(d)
    if max_sequences > 0:
        sequences = sequences[:max_sequences]
    return sequences


def select_co3d_images(
    sequence_dir: Path, num_views: int = 4
) -> List[Path]:
    """Select evenly-spaced frames from a CO3D sequence."""
    images_dir = sequence_dir / "images"
    all_frames = sorted(images_dir.glob("*.jpg")) + sorted(images_dir.glob("*.png"))
    if not all_frames:
        return []
    if len(all_frames) <= num_views:
        return all_frames
    indices = np.linspace(0, len(all_frames) - 1, num_views, dtype=int)
    return [all_frames[i] for i in indices]


def prepare_co3d_image_dir(
    sequence_dir: Path, num_views: int = 4
) -> Path:
    """
    Create a temporary directory with symlinked CO3D images for evaluate().
    evaluate() expects a flat directory of images, so we symlink selected
    frames into a temp directory.
    """
    import tempfile

    import os

    frames = select_co3d_images(sequence_dir, num_views)
    if not frames:
        raise FileNotFoundError(f"No images in {sequence_dir / 'images'}")

    # VGGT_SHUFFLE_FRAMES=<seed> feeds the same frames in a random order; the
    # links get a rank prefix because find_images() sorts by name.
    shuffle_seed = os.environ.get("VGGT_SHUFFLE_FRAMES")
    if shuffle_seed is not None:
        order = np.random.default_rng(int(shuffle_seed)).permutation(len(frames))
        frames = [frames[i] for i in order]

    tmp_dir = Path(tempfile.mkdtemp(prefix="co3d_ablation_"))
    for rank, frame_path in enumerate(frames):
        name = frame_path.name
        if shuffle_seed is not None:
            name = f"{rank:04d}{SHUFFLE_SEPARATOR}{name}"
        link = tmp_dir / name
        link.symlink_to(frame_path.resolve())

    return tmp_dir


SHUFFLE_SEPARATOR = "__"


def original_frame_name(name: str) -> str:
    """Strip the rank prefix added by prepare_co3d_image_dir() when shuffling."""
    prefix, sep, rest = name.partition(SHUFFLE_SEPARATOR)
    return rest if sep and prefix.isdigit() else name


def compute_pose_metrics(
    pose_enc: Optional[np.ndarray], gt_extrinsics: Optional[np.ndarray]
) -> Dict[str, float]:
    """RRA/RTA@15/30 and AUC@30 of VGGT's predicted cameras against CO3D GT."""
    if pose_enc is None or gt_extrinsics is None:
        return {}
    import torch
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    from vggt_mps.pose_metrics import pose_metrics

    extrinsics, _ = pose_encoding_to_extri_intri(
        torch.from_numpy(pose_enc).float(), build_intrinsics=False
    )
    pred = extrinsics[0].double().numpy()
    if pred.shape != gt_extrinsics.shape:
        print(f"  Warning: pose shape {pred.shape} != GT {gt_extrinsics.shape}; pose metrics skipped.")
        return {}
    return pose_metrics(pred, gt_extrinsics)


def load_co3d_gt_depths(
    sequence_dir: Path, frame_names: List[str]
) -> List[Optional[np.ndarray]]:
    """Load CO3D ground-truth depth, aligned pixel-for-pixel with VGGT output.

    Depth is decoded as float16 x scale_adjustment (frame_annotations.jgz),
    invalid pixels (depth_masks/) are set to 0, and the map is resized and
    centre-cropped exactly like load_and_preprocess_images(mode="crop").
    """
    from vggt_mps.co3d_utils import align_to_vggt_crop, load_co3d_gt_frame

    results = []
    for fname in frame_names:
        fname = original_frame_name(fname)
        try:
            depth, valid = load_co3d_gt_frame(sequence_dir, fname)
        except Exception as e:
            print(f"  Warning: could not load GT depth for {fname}: {e}")
            depth = None
        if depth is None:
            results.append(None)
            continue
        depth = np.where(valid, depth, 0.0).astype(np.float32)
        results.append(align_to_vggt_crop(depth))
    return results


def compute_gt_depth_metrics(
    pred_depths: np.ndarray,
    gt_depths: List[Optional[np.ndarray]],
    align_scale: bool = True,
) -> Dict[str, float]:
    """
    Compute depth quality metrics against CO3D ground-truth.

    Args:
        pred_depths: VGGT predicted depths [1, N, H, W, 1]
        gt_depths: list of GT depth arrays (or None per frame)
        align_scale: If True, apply median scaling alignment before computing metrics

    Returns:
        Dict with avg mae, rmse, abs_rel, delta_1, and count of evaluated frames
    """
    from vggt_mps.co3d_utils import unpad_prediction

    all_mae, all_rmse, all_abs_rel, all_delta1 = [], [], [], []
    all_scales = []  # Track scale factors for reporting

    for i, gt in enumerate(gt_depths):
        if gt is None or gt.max() <= 0:
            continue
        if i >= pred_depths.shape[1]:
            break

        pred = pred_depths[0, i, :, :, 0].astype(np.float32)

        # GT is already crop-aligned (load_co3d_gt_depths); a larger prediction
        # only happens when VGGT padded a mixed-size batch, so strip the padding.
        if pred.shape != gt.shape:
            pred = unpad_prediction(pred, gt.shape)

        valid = np.isfinite(pred) & np.isfinite(gt) & (gt > 0) & (pred > 0)
        if valid.sum() < 10:
            continue

        p, g = pred[valid], gt[valid]

        # Apply median scaling alignment (standard practice for monocular depth)
        if align_scale:
            scale = np.median(g) / (np.median(p) + 1e-8)
            p = p * scale
            all_scales.append(scale)

        diff = np.abs(p - g)
        all_mae.append(float(np.mean(diff)))
        all_rmse.append(float(np.sqrt(np.mean(diff**2))))
        all_abs_rel.append(float(np.mean(diff / (g + 1e-8))))

        # Delta accuracy (threshold = 1.25)
        thresh = np.maximum(p / (g + 1e-8), g / (p + 1e-8))
        delta1 = float((thresh < 1.25).mean() * 100)
        all_delta1.append(delta1)

    if not all_mae:
        return {"gt_mae": -1.0, "gt_rmse": -1.0, "gt_abs_rel": -1.0, "gt_delta1": -1.0, "gt_frames": 0, "gt_scale": -1.0}

    return {
        "gt_mae": float(np.mean(all_mae)),
        "gt_rmse": float(np.mean(all_rmse)),
        "gt_abs_rel": float(np.mean(all_abs_rel)),
        "gt_delta1": float(np.mean(all_delta1)),
        "gt_frames": len(all_mae),
        "gt_scale": float(np.mean(all_scales)) if all_scales else 1.0,
    }


# ═══════════════════════════════════════════════════════════════
# Evaluate wrapper that returns both metrics + raw predictions
# ═══════════════════════════════════════════════════════════════

def evaluate_co3d(
    image_dir: Path,
    mode: str = "dense",
    k_nearest: int = 10,
    threshold: float = 0.7,
    max_images: int = 10,
    model=None,
) -> Dict[str, Any]:
    """
    Run VGGT on images and return metrics + raw depth predictions.
    Re-uses evaluate_vggt.evaluate() for timing/memory, then also
    returns raw depth for GT comparison.
    """
    from evaluate_vggt import evaluate, find_images, get_device, load_model, clear_memory

    device = get_device()

    if model is None:
        model = load_model(device, mode, k_nearest, threshold)

    metrics = evaluate(
        image_dir, mode=mode, k_nearest=k_nearest,
        threshold=threshold, max_images=max_images, model=model
    )
    # Depth from the timed forward pass, with the same image list/order.
    images = find_images(image_dir, max_images)
    clear_memory()

    return {
        "metrics": metrics,
        "raw_depth": metrics.raw_depth,
        "image_names": [p.name for p in images],
    }


# ═══════════════════════════════════════════════════════════════
# CoSA V2 graph sweeps (one model load, graph swapped in place)
# ═══════════════════════════════════════════════════════════════

TOPOLOGY_KEYS = ("components", "diameter", "algebraic_connectivity", "mean_index_distance",
                 "ref_reach", "ref_hops")
POSE_KEYS = ("rra15", "rta15", "rra30", "rta30", "auc30", "rot_err_mean", "trans_err_mean")


def _sparse_impl() -> str:
    import os
    return os.environ.get("VGGT_SPARSE_IMPL", "cosa_v2")


def normalize_config_spec(spec: str) -> str:
    """Canonical graph spec, or a FastVGGT spec (``fastvggt[:ratio]``) unchanged."""
    from vggt_mps.cosa_baselines import normalize_graph_spec
    from vggt_mps.fastvggt_baseline import is_fastvggt_spec, parse_fastvggt_spec

    if is_fastvggt_spec(spec):
        parse_fastvggt_spec(spec)  # validate early
        return spec.strip()
    return normalize_graph_spec(spec)


def _dump_cameras(path: Path, model, pose_enc, gt_extrinsics, graph: Optional[str]) -> None:
    """Save predicted/GT world-to-camera ``[S, 3, 4]`` and the ``[S, S]`` frame mask."""
    if pose_enc is None:
        return
    import torch
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    pred, _ = pose_encoding_to_extri_intri(torch.from_numpy(pose_enc).float(), build_intrinsics=False)
    arrays = {"pred": pred[0].double().numpy(), "graph": np.array(graph or "dense")}
    if gt_extrinsics is not None:
        arrays["gt"] = np.asarray(gt_extrinsics, dtype=np.float64)
    controller = getattr(model, "_cosa_v2_controller", None)
    mask = getattr(controller, "last_frame_mask", None) if graph is not None else None
    if mask is not None:
        mask = mask.bool().cpu().numpy()
        arrays["frame_mask"] = mask[0] if mask.ndim == 3 else mask
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def _run_graph_config(
    model,
    image_dir: Path,
    max_images: int,
    graph: Optional[str],
    k: int,
    n_runs: int,
    gt_depths: Optional[List[Optional[np.ndarray]]] = None,
    gt_extrinsics: Optional[np.ndarray] = None,
    dump_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Time and score one frame-graph configuration on an already-loaded model.

    graph=None runs dense attention.  For graph="random" every run draws a
    different graph (seed = run index), so the spread covers graph variance.
    With ``dump_path`` the last run's per-frame cameras, the GT cameras and the
    frame mask are saved as ``.npz`` for per-pair analysis.
    """
    from evaluate_vggt import evaluate, clear_memory
    from vggt_mps.cosa_baselines import last_graph_statistics, make_vggt_frame_graph_sparse
    from vggt_mps.cosa_v2 import remove_vggt_cosa_v2

    from vggt_mps.fastvggt_baseline import (
        is_fastvggt_model, is_fastvggt_spec, parse_fastvggt_spec, set_fastvggt_merging,
    )

    merge_ratio = None
    if is_fastvggt_spec(graph):
        if not is_fastvggt_model(model):
            raise SystemExit(f"{graph} needs FastVGGT: set FASTVGGT_ROOT=/path/to/FastVGGT")
        merge_ratio, graph = parse_fastvggt_spec(graph), None
    if is_fastvggt_model(model):
        set_fastvggt_merging(model, merge_ratio)

    runs = []
    topology = []
    for run in range(n_runs):
        remove_vggt_cosa_v2(model)
        if graph is not None:
            make_vggt_frame_graph_sparse(
                model, graph=graph, k_nearest=k, seed=run if graph == "random" else 0
            )
        m = evaluate(
            image_dir, mode="dense" if graph is None else "sparse",
            k_nearest=k, max_images=max_images, model=model,
        )
        gt_m = compute_gt_depth_metrics(m.raw_depth, gt_depths) if gt_depths else {}
        gt_m.update(compute_pose_metrics(m.raw_pose_enc, gt_extrinsics))
        runs.append((m, gt_m))
        stats = last_graph_statistics(model) if graph is not None else None
        if stats is not None:
            topology.append(stats)
        if dump_path is not None and run == n_runs - 1:
            _dump_cameras(dump_path, model, m.raw_pose_enc, gt_extrinsics, graph)
        clear_memory()
    remove_vggt_cosa_v2(model)
    if merge_ratio is not None:
        set_fastvggt_merging(model, None)

    def mean_std(values):
        values = [v for v in values if v is not None and v >= 0]
        if not values:
            return -1.0, 0.0
        return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0

    times = [m.inference_time_ms for m, _ in runs]
    memories = [m.peak_memory_mb for m, _ in runs]
    last = runs[-1][0]
    config = {
        "graph": graph or (f"fastvggt:{merge_ratio}" if merge_ratio is not None else "dense"),
        "mode": "dense" if graph is None else "sparse",
        "k": k if graph is not None else 0,
        "n_images": last.num_images,
        "time_ms": float(np.mean(times)),
        "time_std": float(np.std(times, ddof=1)) if len(times) > 1 else 0.0,
        "memory_mb": float(np.mean(memories)),
        "memory_std": float(np.std(memories, ddof=1)) if len(memories) > 1 else 0.0,
        "sparsity": float(np.mean([m.sparsity_ratio for m, _ in runs])),
        "sparsity_source": last.sparsity_source or "dense",
        "mean_degree": float(np.mean([m.mean_degree for m, _ in runs])),
        "max_degree": int(max(m.max_degree for m, _ in runs)),
        "kv_fraction": float(np.mean([m.kv_fraction for m, _ in runs])),
        "n_runs": n_runs,
    }
    for key in TOPOLOGY_KEYS:
        if topology:
            config[key] = float(np.mean([t[key] for t in topology]))
    if gt_depths:
        for key in ("gt_mae", "gt_rmse", "gt_abs_rel", "gt_delta1"):
            config[key], config[f"{key}_std"] = mean_std([g.get(key) for _, g in runs])
        config["gt_frames"] = runs[-1][1].get("gt_frames", 0)
    if gt_extrinsics is not None:
        for key in POSE_KEYS:
            config[key], config[f"{key}_std"] = mean_std([g.get(key) for _, g in runs])

    line = (f"  Time: {config['time_ms']:.1f} ± {config['time_std']:.1f} ms | "
            f"Peak mem: {config['memory_mb']:.1f} MB")
    if graph is not None:
        line += (f" | Sparsity: {config['sparsity'] * 100:.1f}% "
                 f"(deg {config['mean_degree']:.2f}, max {config['max_degree']})")
    if topology:
        line += (f" | diam {config['diameter']:.1f}, "
                 f"gap {config['algebraic_connectivity']:.3f}, "
                 f"idx-dist {config['mean_index_distance']:.3f}")
    if gt_depths and config.get("gt_abs_rel", -1) >= 0:
        line += f" | AbsRel: {config['gt_abs_rel']:.4f} δ1: {config['gt_delta1']:.1f}%"
    if config.get("auc30", -1) >= 0 and gt_extrinsics is not None:
        line += (f" | RRA30 {config['rra30'] * 100:.1f} RTA30 {config['rta30'] * 100:.1f} "
                 f"AUC30 {config['auc30'] * 100:.1f}")
    print(line)
    return config


def _run_graph_sweep(
    ablation: str,
    image_dir: Path,
    configs: List[tuple],
    max_images: int,
    n_runs: int,
    output_file: Optional[Path],
    sequence_dir: Optional[Path],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run [(name, graph_or_None, k), ...] on one model load and save JSON."""
    from evaluate_vggt import find_images, get_device, load_model, clear_memory

    device = get_device()
    image_names = [p.name for p in find_images(image_dir, max_images)]
    n = len(image_names)
    gt_depths = load_co3d_gt_depths(sequence_dir, image_names) if sequence_dir else None
    if gt_depths is not None and not any(g is not None for g in gt_depths):
        print("  Warning: no CO3D GT depth found for these frames; GT metrics skipped.")
        gt_depths = None
    gt_extrinsics = None
    if sequence_dir:
        from vggt_mps.co3d_utils import load_co3d_gt_extrinsics
        gt_extrinsics = load_co3d_gt_extrinsics(
            sequence_dir, [original_frame_name(name) for name in image_names]
        )
        if gt_extrinsics is None:
            print("  Warning: no CO3D GT cameras for these frames; pose metrics skipped.")

    for _, graph, k in configs:
        if graph is not None and k >= n - 1:
            print(f"  Warning: k={k} with {n} views keeps every frame (dense graph). "
                  f"Use --num-views > k + 1.")

    results = {
        "ablation": ablation,
        "implementation": "cosa_v2",
        "max_images": max_images,
        "n_images": n,
        "n_runs": n_runs,
        "data_source": str(sequence_dir) if sequence_dir else str(image_dir),
        "image_names": image_names,
        "configurations": {},
        **(extra or {}),
    }

    model = load_model(device, mode="dense")
    for name, graph, k in configs:
        print(f"\n--- {name} ---")
        results["configurations"][name] = _run_graph_config(
            model, image_dir, max_images, graph, k, n_runs, gt_depths, gt_extrinsics
        )
    del model
    clear_memory()

    if output_file:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {output_file}")
    return results


# ═══════════════════════════════════════════════════════════════
# Ablation runners — now CO3D aware
# ═══════════════════════════════════════════════════════════════

def run_k_nearest_ablation(
    image_dir: Path,
    k_values: List[int],
    max_images: int = 50,
    n_runs: int = 3,
    output_file: Optional[Path] = None,
    sequence_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Ablation study on k-nearest neighbors parameter.
    When sequence_dir is provided, also evaluates against CO3D GT depth.
    """
    if _sparse_impl() == "cosa_v2":
        import os
        graph = os.environ.get("VGGT_GRAPH", "cosa")
        configs = [("dense", None, 0)] + [(f"k={k}", graph, k) for k in k_values]
        results = _run_graph_sweep(
            "k_nearest", image_dir, configs, max_images, n_runs,
            output_file, sequence_dir, extra={"k_values": k_values, "graph": graph},
        )
        return results

    from evaluate_vggt import run_with_statistics, clear_memory

    print("=" * 70)
    print("K-Nearest Ablation Study (CO3D)")
    print("=" * 70)
    print(f"K values: {k_values}")
    print(f"Images: {max_images}")
    print(f"Runs: {n_runs}")
    if sequence_dir:
        print(f"CO3D sequence: {sequence_dir.name}")

    results = {
        "ablation": "k_nearest",
        "k_values": k_values,
        "max_images": max_images,
        "n_runs": n_runs,
        "data_source": str(sequence_dir) if sequence_dir else str(image_dir),
        "configurations": {},
    }

    # --- Dense baseline ---
    print("\n--- Dense baseline ---")
    dense_result = evaluate_co3d(image_dir, mode="dense", max_images=max_images)
    dense_m = dense_result["metrics"]
    gt_metrics_dense = {"gt_mae": -1.0}
    if sequence_dir:
        gt_depths = load_co3d_gt_depths(sequence_dir, dense_result["image_names"])
        gt_metrics_dense = compute_gt_depth_metrics(dense_result["raw_depth"], gt_depths)

    results["configurations"]["dense"] = {
        "k": 0,
        "mode": "dense",
        "time_ms": dense_m.inference_time_ms,
        "memory_mb": dense_m.peak_memory_mb,
        "depth_l1": dense_m.depth_l1,
        **gt_metrics_dense,
    }
    print(f"  Time: {dense_m.inference_time_ms:.1f} ms | Memory: {dense_m.peak_memory_mb:.1f} MB")
    if gt_metrics_dense["gt_mae"] >= 0:
        print(f"  GT MAE: {gt_metrics_dense['gt_mae']:.4f} | GT RMSE: {gt_metrics_dense['gt_rmse']:.4f}")
    clear_memory()

    # --- Each k value ---
    for k in k_values:
        print(f"\n--- Sparse k={k} ---")

        metrics = run_with_statistics(
            image_dir, mode="sparse", k_nearest=k,
            max_images=max_images, n_runs=n_runs,
        )

        config = {
            "k": k,
            "mode": "sparse",
            "time_ms": metrics.inference_time_ms,
            "time_std": metrics.time_std,
            "memory_mb": metrics.peak_memory_mb,
            "sparsity": metrics.sparsity_ratio,
            "depth_l1": metrics.depth_l1,
        }

        # GT comparison
        if sequence_dir:
            sparse_result = evaluate_co3d(
                image_dir, mode="sparse", k_nearest=k, max_images=max_images
            )
            gt_depths = load_co3d_gt_depths(sequence_dir, sparse_result["image_names"])
            gt_m = compute_gt_depth_metrics(sparse_result["raw_depth"], gt_depths)
            config.update(gt_m)
            if gt_m["gt_mae"] >= 0:
                print(f"  GT MAE: {gt_m['gt_mae']:.4f} | GT RMSE: {gt_m['gt_rmse']:.4f}")

        results["configurations"][f"k={k}"] = config

        print(f"  Time: {metrics.inference_time_ms:.1f} ± {metrics.time_std:.1f} ms")
        print(f"  Memory: {metrics.peak_memory_mb:.1f} MB")
        print(f"  Sparsity: {metrics.sparsity_ratio * 100:.1f}%")

        clear_memory()

    # Optimal k
    configs = results["configurations"]
    sparse_configs = {k: v for k, v in configs.items() if k != "dense"}
    if sparse_configs:
        best_k = min(sparse_configs.keys(), key=lambda x: sparse_configs[x]["time_ms"])
        results["optimal_k"] = sparse_configs[best_k]["k"]

    if output_file:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {output_file}")

    return results


def run_threshold_ablation(
    image_dir: Path,
    tau_values: List[float],
    k_nearest: int = 10,
    max_images: int = 50,
    n_runs: int = 3,
    output_file: Optional[Path] = None,
    sequence_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Ablation study on covisibility threshold parameter.
    """
    from evaluate_vggt import evaluate, load_model, get_device, clear_memory

    print("=" * 70)
    print("Threshold Ablation Study (CO3D)")
    print("=" * 70)
    print(f"Tau values: {tau_values}")
    print(f"K: {k_nearest}")
    print(f"Images: {max_images}")
    if sequence_dir:
        print(f"CO3D sequence: {sequence_dir.name}")

    device = get_device()
    results = {
        "ablation": "threshold",
        "tau_values": tau_values,
        "k_nearest": k_nearest,
        "max_images": max_images,
        "data_source": str(sequence_dir) if sequence_dir else str(image_dir),
        "configurations": {},
    }

    for tau in tau_values:
        print(f"\n--- Testing τ={tau} ---")

        times = []
        sparsities = []

        for run in range(n_runs):
            clear_memory()
            model = load_model(device, mode="sparse", k_nearest=k_nearest, threshold=tau)
            metrics = evaluate(
                image_dir, mode="sparse", k_nearest=k_nearest,
                threshold=tau, max_images=max_images, model=model,
            )
            times.append(metrics.inference_time_ms)
            sparsities.append(metrics.sparsity_ratio)
            del model
            clear_memory()

        config = {
            "threshold": tau,
            "time_ms": float(np.mean(times)),
            "time_std": float(np.std(times)),
            "sparsity": float(np.mean(sparsities)),
        }

        # GT comparison
        if sequence_dir:
            clear_memory()
            sparse_result = evaluate_co3d(
                image_dir, mode="sparse", k_nearest=k_nearest,
                threshold=tau, max_images=max_images,
            )
            gt_depths = load_co3d_gt_depths(sequence_dir, sparse_result["image_names"])
            gt_m = compute_gt_depth_metrics(sparse_result["raw_depth"], gt_depths)
            config.update(gt_m)
            if gt_m["gt_mae"] >= 0:
                print(f"  GT MAE: {gt_m['gt_mae']:.4f}")

        results["configurations"][f"tau={tau}"] = config

        print(f"  Time: {np.mean(times):.1f} ± {np.std(times):.1f} ms")
        print(f"  Sparsity: {np.mean(sparsities) * 100:.1f}%")

    if output_file:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {output_file}")

    return results


def run_mask_type_ablation(
    image_dir: Path,
    mask_types: List[str],
    k_nearest: int = 10,
    max_images: int = 50,
    n_runs: int = 3,
    output_file: Optional[Path] = None,
    sequence_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Ablation study comparing different mask types.

    With CoSA V2 (default) every mask type is a real run through the same
    block-sparse attention at the same k: covisibility (DINOv2 CLS top-k),
    random (seed = run index), sliding_window/temporal and uniform (strided).
    """
    if _sparse_impl() == "cosa_v2":
        configs = [("dense", None, 0)] + [
            (mask_type, normalize_config_spec(mask_type), k_nearest)
            for mask_type in mask_types
        ]
        return _run_graph_sweep(
            "mask_type", image_dir, configs, max_images, n_runs,
            output_file, sequence_dir,
            extra={"mask_types": mask_types, "k_nearest": k_nearest},
        )

    print("=" * 70)
    print("Mask Type Ablation Study (CO3D)")
    print("=" * 70)
    print(f"Mask types: {mask_types}")
    print(f"K: {k_nearest}, Images: {max_images}")
    if sequence_dir:
        print(f"CO3D sequence: {sequence_dir.name}")

    results = {
        "ablation": "mask_type",
        "mask_types": mask_types,
        "k_nearest": k_nearest,
        "max_images": max_images,
        "data_source": str(sequence_dir) if sequence_dir else str(image_dir),
        "configurations": {},
    }

    for mask_type in mask_types:
        print(f"\n--- Testing {mask_type} mask ---")

        if mask_type == "covisibility":
            from evaluate_vggt import run_with_statistics, clear_memory

            metrics = run_with_statistics(
                image_dir, mode="sparse", k_nearest=k_nearest,
                max_images=max_images, n_runs=n_runs,
            )
            config = {
                "type": mask_type,
                "time_ms": metrics.inference_time_ms,
                "time_std": metrics.time_std,
                "memory_mb": metrics.peak_memory_mb,
                "sparsity": metrics.sparsity_ratio,
            }

            if sequence_dir:
                sparse_result = evaluate_co3d(
                    image_dir, mode="sparse", k_nearest=k_nearest, max_images=max_images
                )
                gt_depths = load_co3d_gt_depths(sequence_dir, sparse_result["image_names"])
                gt_m = compute_gt_depth_metrics(sparse_result["raw_depth"], gt_depths)
                config.update(gt_m)

            results["configurations"][mask_type] = config
            clear_memory()

        elif mask_type == "random":
            n = max_images
            k = k_nearest
            sparsity = 1.0 - (n * k) / (n * (n - 1)) if n > 1 else 0.0
            results["configurations"][mask_type] = {
                "type": mask_type,
                "time_ms": 0.0,
                "sparsity": sparsity,
                "note": "Theoretical values — requires random mask implementation",
            }

        elif mask_type == "sliding_window":
            n = max_images
            w = k_nearest // 2
            connections = min(2 * w + 1, n)
            sparsity = 1.0 - (n * connections) / (n * (n - 1)) if n > 1 else 0.0
            results["configurations"][mask_type] = {
                "type": mask_type,
                "window_size": w,
                "time_ms": 0.0,
                "sparsity": sparsity,
                "note": "Theoretical values — requires sliding window implementation",
            }

        print(f"  Sparsity: {results['configurations'][mask_type].get('sparsity', 0) * 100:.1f}%")

    if output_file:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {output_file}")

    return results


def run_soft_mask_ablation(
    image_dir: Path,
    temperatures: List[float] = [0.05, 0.1, 0.2, 0.5],
    k_nearest: int = 10,
    max_images: int = 50,
    n_runs: int = 3,
    output_file: Optional[Path] = None,
    sequence_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Ablation study comparing hard vs soft masks at different temperatures."""
    from evaluate_vggt import evaluate, load_model, get_device, clear_memory

    print("=" * 70)
    print("Soft Mask Ablation Study (CO3D)")
    print("=" * 70)
    print(f"Testing: hard mask vs soft mask at T={temperatures}")
    print(f"K: {k_nearest}, Images: {max_images}")
    if sequence_dir:
        print(f"CO3D sequence: {sequence_dir.name}")

    device = get_device()
    results = {
        "ablation": "soft_mask",
        "temperatures": temperatures,
        "k_nearest": k_nearest,
        "max_images": max_images,
        "data_source": str(sequence_dir) if sequence_dir else str(image_dir),
        "configurations": {},
    }

    # --- Hard mask ---
    print("\n--- Testing hard mask ---")
    times = []
    for run in range(n_runs):
        clear_memory()
        model = load_model(device, mode="sparse", k_nearest=k_nearest)
        metrics = evaluate(
            image_dir, mode="sparse", k_nearest=k_nearest,
            max_images=max_images, model=model,
        )
        times.append(metrics.inference_time_ms)
        del model
        clear_memory()

    config_hard = {
        "soft_mask": False,
        "temperature": None,
        "time_ms": float(np.mean(times)),
        "time_std": float(np.std(times)),
        "sparsity": metrics.sparsity_ratio,
    }

    if sequence_dir:
        hard_result = evaluate_co3d(
            image_dir, mode="sparse", k_nearest=k_nearest, max_images=max_images
        )
        gt_depths = load_co3d_gt_depths(sequence_dir, hard_result["image_names"])
        gt_m = compute_gt_depth_metrics(hard_result["raw_depth"], gt_depths)
        config_hard.update(gt_m)
        if gt_m["gt_mae"] >= 0:
            print(f"  GT MAE: {gt_m['gt_mae']:.4f}")

    results["configurations"]["hard"] = config_hard
    print(f"  Time: {np.mean(times):.1f} ± {np.std(times):.1f} ms")

    # --- Soft masks at each temperature ---
    for temp in temperatures:
        print(f"\n--- Testing soft mask (T={temp}) ---")

        times = []
        for run in range(n_runs):
            clear_memory()
            try:
                from vggt_mps.vggt_sparse_attention import make_vggt_sparse
                from vggt.models.vggt import VGGT
                import torch

                model_path = PROJECT_ROOT / "models" / "model.pt"
                if not model_path.exists():
                    print(f"  Model not found at {model_path}")
                    continue

                model = VGGT()
                checkpoint = torch.load(model_path, map_location=device, weights_only=True)
                model.load_state_dict(checkpoint)
                model = model.to(device).eval()

                model = make_vggt_sparse(
                    model, device=str(device), k_nearest=k_nearest,
                    lightweight=True, soft_mask=True, temperature=temp,
                )

                metrics = evaluate(
                    image_dir, mode="sparse", k_nearest=k_nearest,
                    max_images=max_images, model=model,
                )
                times.append(metrics.inference_time_ms)

                del model
            except ImportError as e:
                print(f"  Import error: {e}")
                break

            clear_memory()

        if times:
            config_soft = {
                "soft_mask": True,
                "temperature": temp,
                "time_ms": float(np.mean(times)),
                "time_std": float(np.std(times)) if len(times) > 1 else 0.0,
            }

            if sequence_dir:
                try:
                    clear_memory()
                    import torch
                    from vggt_mps.vggt_sparse_attention import make_vggt_sparse
                    from vggt.models.vggt import VGGT

                    model = VGGT()
                    ckpt = torch.load(
                        PROJECT_ROOT / "models" / "model.pt",
                        map_location=device, weights_only=True,
                    )
                    model.load_state_dict(ckpt)
                    model = model.to(device).eval()
                    model = make_vggt_sparse(
                        model, device=str(device), k_nearest=k_nearest,
                        lightweight=True, soft_mask=True, temperature=temp,
                    )
                    soft_result = evaluate_co3d(
                        image_dir, mode="sparse", k_nearest=k_nearest, model=model,
                        max_images=max_images,
                    )
                    gt_depths = load_co3d_gt_depths(sequence_dir, soft_result["image_names"])
                    gt_m = compute_gt_depth_metrics(soft_result["raw_depth"], gt_depths)
                    config_soft.update(gt_m)
                    del model
                    clear_memory()
                except Exception as e:
                    print(f"  GT eval error: {e}")

            results["configurations"][f"soft_T={temp}"] = config_soft
            print(f"  Time: {np.mean(times):.1f} ± {np.std(times):.1f} ms")

    if output_file:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {output_file}")

    return results


# ═══════════════════════════════════════════════════════════════
# Multi-sequence aggregation
# ═══════════════════════════════════════════════════════════════

def _write_multi_sequence(
    all_seq_results: Dict[str, Any], output_file: Optional[Path]
) -> Dict[str, Any]:
    """Average per-config metrics over sequences and (optionally) save JSON."""
    aggregated = {"sequences": all_seq_results, "n_sequences": len(all_seq_results)}

    # Compute per-config averages
    if all_seq_results:
        config_keys = set()
        for sr in all_seq_results.values():
            config_keys.update(sr.get("configurations", {}).keys())

        averages = {}
        for ck in config_keys:
            values = {}
            for sr in all_seq_results.values():
                cfg = sr.get("configurations", {}).get(ck, {})
                for metric_key in ["time_ms", "memory_mb", "sparsity", "mean_degree",
                                   "kv_fraction", "gt_mae", "gt_rmse", "gt_abs_rel",
                                   "gt_delta1", *TOPOLOGY_KEYS, *POSE_KEYS]:
                    if metric_key in cfg and cfg[metric_key] is not None and cfg[metric_key] >= 0:
                        values.setdefault(metric_key, []).append(cfg[metric_key])
            averages[ck] = {k: float(np.mean(v)) for k, v in values.items()}

        aggregated["averaged_configs"] = averages

    if output_file:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w") as f:
            json.dump(aggregated, f, indent=2)
    return aggregated


def run_multi_sequence_ablation(
    ablation_func,
    co3d_dir: Path,
    max_sequences: int = 5,
    num_views: int = 4,
    output_file: Optional[Path] = None,
    min_frames: int = 0,
    **kwargs,
) -> Dict[str, Any]:
    """
    Run an ablation across multiple CO3D sequences and aggregate results.

    Results are written after every sequence, and sequences already present in
    an existing ``output_file`` are skipped, so a crashed run can be resumed by
    rerunning the same command.
    """
    sequences = find_co3d_sequences(co3d_dir, max_sequences, min_frames)
    if not sequences:
        print(f"❌ No CO3D sequences found in {co3d_dir}")
        sys.exit(1)

    print(f"\n🔁 Running ablation across {len(sequences)} CO3D sequences")
    all_seq_results = {}
    if output_file and output_file.exists():
        with open(output_file) as f:
            all_seq_results = json.load(f).get("sequences", {})
        if all_seq_results:
            print(f"  Resuming: {len(all_seq_results)} sequence(s) already in {output_file}")

    for seq in sequences:
        if seq.name in all_seq_results:
            print(f"\n⏭️  Skipping {seq.name} (already done)")
            continue
        print(f"\n{'═' * 70}")
        print(f"📂 Sequence: {seq.name}")
        print(f"{'═' * 70}")

        try:
            tmp_image_dir = prepare_co3d_image_dir(seq, num_views)
            seq_result = ablation_func(
                image_dir=tmp_image_dir,
                sequence_dir=seq,
                max_images=num_views,
                **kwargs,
            )
            all_seq_results[seq.name] = seq_result

            # Cleanup temp dir
            import shutil
            shutil.rmtree(tmp_image_dir, ignore_errors=True)
        except Exception as e:
            print(f"  ⚠️ Error on {seq.name}: {e}")
            continue
        if output_file:
            _write_multi_sequence(all_seq_results, output_file)

    aggregated = _write_multi_sequence(all_seq_results, output_file)
    if output_file:
        print(f"\n📄 Aggregated results saved to: {output_file}")

    # Print summary table
    print(f"\n{'═' * 70}")
    print("📊 Aggregated Results Across Sequences")
    print(f"{'═' * 70}")
    print(f"{'Config':<20} {'Time (ms)':<12} {'Memory (MB)':<12} {'Sparsity':<10} "
          f"{'AbsRel':<10} {'δ1 (%)':<8}")
    print("-" * 76)
    for ck, avg in sorted(aggregated.get("averaged_configs", {}).items()):
        t = avg.get("time_ms", -1)
        m = avg.get("memory_mb", -1)
        sp = avg.get("sparsity", -1)
        rel = avg.get("gt_abs_rel", -1)
        d1 = avg.get("gt_delta1", -1)
        t_s = f"{t:.1f}" if t >= 0 else "N/A"
        m_s = f"{m:.1f}" if m >= 0 else "N/A"
        sp_s = f"{sp * 100:.1f}%" if sp >= 0 else "N/A"
        rel_s = f"{rel:.4f}" if rel >= 0 else "N/A"
        d1_s = f"{d1:.1f}" if d1 >= 0 else "N/A"
        print(f"{ck:<20} {t_s:<12} {m_s:<12} {sp_s:<10} {rel_s:<10} {d1_s:<8}")
    print("-" * 76)

    return aggregated


# ═══════════════════════════════════════════════════════════════
# Novel ablation 1: Covisibility mode comparison
# visual vs. adaptive-k vs. pose-guided
# ═══════════════════════════════════════════════════════════════

def run_covis_mode_ablation(
    image_dir: Path,
    k_nearest: int = 10,
    max_images: int = 50,
    n_runs: int = 3,
    output_file: Optional[Path] = None,
    sequence_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Novel ablation: compare covisibility estimation strategies.

    Modes:
      dense    — full O(S²) attention (baseline)
      visual   — DINOv2/pixel similarity k-NN (original)
      adaptive — per-frame adaptive k based on isolation score
      pose     — geometric frustum overlap from predicted camera poses

    The adaptive and pose-guided modes are new contributions.
    """
    from evaluate_vggt import get_device, clear_memory
    import torch

    device = get_device()

    print("=" * 70)
    print("Covisibility Mode Ablation (novel contribution)")
    print("=" * 70)
    print(f"Modes: dense | visual | adaptive | pose-guided")
    print(f"k={k_nearest}, images={max_images}")

    results = {
        "ablation": "covis_mode",
        "k_nearest": k_nearest,
        "max_images": max_images,
        "n_runs": n_runs,
        "configurations": {},
    }

    modes = [
        ("dense",    {"mode": "dense"}),
        ("visual",   {"mode": "sparse", "covis_mode": "visual"}),
        ("adaptive", {"mode": "sparse", "covis_mode": "adaptive"}),
    ]

    for mode_name, kwargs in modes:
        print(f"\n--- {mode_name} ---")
        try:
            from evaluate_vggt import load_model, evaluate, run_with_statistics

            if kwargs["mode"] == "dense":
                model = load_model(device, mode="dense")
            else:
                # Patch load_model to pass covis_mode via env
                import os
                os.environ["VGGT_COVIS_MODE"] = kwargs.get("covis_mode", "visual")
                model = load_model(device, mode="sparse", k_nearest=k_nearest)

            times = []
            for _ in range(n_runs):
                m = evaluate(image_dir, mode=kwargs["mode"],
                             k_nearest=k_nearest, max_images=max_images,
                             model=model)
                times.append(m.inference_time_ms)

            config = {
                "mode": mode_name,
                "time_ms": float(np.mean(times)),
                "time_std": float(np.std(times)) if len(times) > 1 else 0.0,
                "memory_mb": m.peak_memory_mb,
                "sparsity": m.sparsity_ratio,
            }

            if sequence_dir:
                # GT depth comparison
                img_names = sorted(
                    list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.png"))
                )[:max_images]
                from vggt.utils.load_fn import load_and_preprocess_images
                input_tensor = load_and_preprocess_images(
                    [str(p) for p in img_names]
                ).to(device)
                with torch.no_grad():
                    preds = model(input_tensor)
                raw_depth = preds["depth"].cpu().numpy()
                del input_tensor, preds
                gt_depths = load_co3d_gt_depths(sequence_dir, [p.name for p in img_names])
                config.update(compute_gt_depth_metrics(raw_depth, gt_depths))

            results["configurations"][mode_name] = config
            print(f"  Time: {config['time_ms']:.1f} ms")

            del model
            clear_memory()

        except Exception as e:
            print(f"  Error: {e}")
            results["configurations"][mode_name] = {"error": str(e)}

    if output_file:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved: {output_file}")

    return results


# ═══════════════════════════════════════════════════════════════
# Novel ablation 2: Layer entropy analysis
# Measure which global_blocks are safe to sparsify
# ═══════════════════════════════════════════════════════════════

def run_layer_entropy_analysis(
    image_dir: Path,
    max_images: int = 16,
    output_file: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Novel analysis: measure attention weight entropy per global_block layer.

    High entropy → attention spread across all frames → keep dense.
    Low entropy  → attention concentrated → safe to sparsify.

    This is our own empirical evidence for layer-selective sparsity,
    independent of Faster VGGT's findings.
    """
    from evaluate_vggt import get_device, load_model
    import torch

    device = get_device()
    print("=" * 70)
    print("Layer Entropy Analysis (novel contribution)")
    print("=" * 70)

    model = load_model(device, mode="dense")

    # Attach analyzer
    from vggt_mps.attention_analyzer import AttentionEntropyAnalyzer
    analyzer = AttentionEntropyAnalyzer(model.aggregator)
    analyzer.attach_hooks()

    # Run forward pass
    from vggt.utils.load_fn import load_and_preprocess_images
    images = sorted(
        list(image_dir.glob("*.jpg")) + list(image_dir.glob("*.png"))
    )[:max_images]

    if not images:
        print("No images found.")
        return {}

    input_tensor = load_and_preprocess_images([str(p) for p in images]).to(device)
    S = input_tensor.shape[1] if input_tensor.ndim == 5 else input_tensor.shape[0]
    analyzer.set_S(S)

    with torch.no_grad():
        _ = model(input_tensor)

    analyzer.detach_hooks()

    report = analyzer.get_report()
    analyzer.print_report(report)

    sparse_layers = analyzer.recommend_sparse_layers(report, percentile=0.4)
    print(f"\nRecommended sparse_layers for this scene: {sparse_layers}")

    results = {
        "analysis": "layer_entropy",
        "n_images": len(images),
        "layers": [
            {
                "layer_idx": r.layer_idx,
                "mean_entropy": r.mean_entropy,
                "std_entropy": r.std_entropy,
                "cross_frame_ratio": r.cross_frame_ratio,
                "effective_frames": r.effective_frames,
            }
            for r in report
        ],
        "recommended_sparse_layers": sparse_layers,
    }

    if output_file:
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Results saved: {output_file}")

    return results


# ═══════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Ablation study driver for VGGT-MPS on CO3D dataset"
    )
    parser.add_argument(
        "--ablation", type=str, required=True,
        choices=["k_nearest", "threshold", "mask_type", "soft_mask", "covis_mode", "layer_entropy"],
        help="Type of ablation study to run",
    )

    # ── CO3D options ───────────────────────────────────────────
    parser.add_argument(
        "--co3d-category", type=str, default="skateboard",
        help="CO3D category to use (default: chair)",
    )
    parser.add_argument(
        "--sequence", type=str, default=None,
        help="Specific CO3D sequence name (default: first available)",
    )
    parser.add_argument(
        "--num-views", type=int, default=4,
        help="Number of views to sample per sequence (default: 4)",
    )
    parser.add_argument(
        "--multi-sequence", action="store_true",
        help="Run across multiple sequences and aggregate",
    )
    parser.add_argument(
        "--max-sequences", type=int, default=5,
        help="Max sequences for --multi-sequence (default: 5)",
    )
    parser.add_argument(
        "--min-frames", type=int, default=0,
        help="With --multi-sequence, skip CO3D sequences with fewer images (default: 0 = keep all)",
    )

    # ── Legacy / fallback ──────────────────────────────────────
    parser.add_argument(
        "--image-dir", type=Path, default=None,
        help="Custom image directory (overrides CO3D)",
    )
    parser.add_argument(
        "--images", type=int, default=50,
        help="Number of images to process (for --image-dir mode)",
    )

    # ── Shared options ─────────────────────────────────────────
    parser.add_argument("--runs", type=int, default=3, help="Runs per configuration")
    parser.add_argument("--k-values", type=str, default="3,5,10,15,20,30")
    parser.add_argument("--tau-values", type=str, default="0.5,0.6,0.7,0.8,0.9")
    parser.add_argument("--mask-types", type=str,
                        default="covisibility,random,sliding_window,uniform")
    parser.add_argument("--temperatures", type=str, default="0.05,0.1,0.2,0.5")
    parser.add_argument("--output", type=Path, default=None)

    # ── Model / precision options (from VGGT-X / Faster VGGT papers) ──
    parser.add_argument(
        "--bfloat16", action="store_true",
        help="Use BFloat16 inference (VGGT-X: ~74%% VRAM reduction, MPS/CUDA only)",
    )
    parser.add_argument(
        "--all-layers", action="store_true",
        help="Apply sparse attention to all 24 global blocks "
             "(default: middle layers 10-18 only, per Faster VGGT paper)",
    )
    parser.add_argument(
        "--sparse-layers", type=str, default=None,
        help="Comma-separated list of global_block indices to sparsify "
             "(e.g. '10,11,12,13,14,15,16,17,18'). Overrides --all-layers default.",
    )
    parser.add_argument(
        "--sparse-impl", choices=["cosa_v2", "legacy"], default="cosa_v2",
        help="cosa_v2 (default): DINOv2 CLS top-k graph on all global layers with "
             "measured sparsity. legacy: old make_vggt_sparse (threshold OR top-k). "
             "threshold/soft_mask/covis_mode ablations always use legacy.",
    )
    parser.add_argument(
        "--graph", type=str, default=None,
        help="Frame graph for the k_nearest sweep: cosa (default), random, temporal, "
             "uniform, bridge[:b], mmr[:lambda]. mask_type takes graphs via --mask-types.",
    )

    parser.add_argument(
        "--shuffle-frames", type=int, default=None, metavar="SEED",
        help="Feed the sampled CO3D frames in a random order (seeded), to test "
             "whether a graph depends on sequence order.",
    )
    parser.add_argument(
        "--allow-cpu", action="store_true",
        help="Run even if no GPU (CUDA/MPS) is available. Timing and memory are "
             "meaningless on CPU, so this is off by default.",
    )

    args = parser.parse_args()

    import os
    from evaluate_vggt import get_device
    if get_device().type == "cpu" and not args.allow_cpu:
        print("❌ No GPU available (torch.cuda.is_available() is False). Refusing to run on CPU; "
              "fix the GPU (e.g. restart the container) or pass --allow-cpu.")
        sys.exit(2)
    if args.shuffle_frames is not None:
        os.environ["VGGT_SHUFFLE_FRAMES"] = str(args.shuffle_frames)
    legacy_only = {"threshold", "soft_mask", "covis_mode"}
    if args.ablation in legacy_only and args.sparse_impl == "cosa_v2":
        print(f"Note: '{args.ablation}' only exists in the legacy implementation; "
              "running with --sparse-impl legacy.")
        args.sparse_impl = "legacy"
    os.environ["VGGT_SPARSE_IMPL"] = args.sparse_impl
    if args.graph:
        from vggt_mps.cosa_baselines import normalize_graph_spec
        os.environ["VGGT_GRAPH"] = normalize_graph_spec(args.graph)

    # Parse lists
    k_values = [int(x.strip()) for x in args.k_values.split(",")]
    tau_values = [float(x.strip()) for x in args.tau_values.split(",")]
    mask_types = [x.strip() for x in args.mask_types.split(",")]
    temperatures = [float(x.strip()) for x in args.temperatures.split(",")]

    # Parse sparse-layers option
    sparse_layers_arg = None
    if args.sparse_layers:
        sparse_layers_arg = [int(x.strip()) for x in args.sparse_layers.split(",")]

    # Propagate model options into the evaluate_vggt module at import time
    # by storing them as globals; evaluate_co3d / load_model will pick them up.
    import importlib, sys as _sys
    # We set module-level defaults that load_model reads via os.environ to keep
    # things simple across the subprocess boundary.
    import os
    if args.bfloat16:
        os.environ["VGGT_BFLOAT16"] = "1"
    if args.all_layers:
        os.environ["VGGT_ALL_LAYERS"] = "1"
    if sparse_layers_arg is not None:
        os.environ["VGGT_SPARSE_LAYERS"] = ",".join(str(x) for x in sparse_layers_arg)

    # Default output
    if args.output is None:
        args.output = PROJECT_ROOT / "results" / f"ablation_{args.ablation}_co3d.json"

    # ── Resolve image source ───────────────────────────────────
    sequence_dir = None  # CO3D sequence for GT comparison

    if args.image_dir:
        # Legacy mode: custom directory
        image_dir = args.image_dir
        max_images = args.images
        print(f"📂 Using custom images: {image_dir}")
    else:
        # CO3D mode
        co3d_dir = PROJECT_ROOT / "co3d-main" / args.co3d_category
        if not co3d_dir.exists():
            print(f"❌ CO3D category not found: {co3d_dir}")
            print("   Download first: cd co3d-main && python co3d/download_dataset.py ...")
            sys.exit(1)

        if args.multi_sequence:
            # Multi-sequence mode — delegate to aggregation wrapper
            ablation_funcs = {
                "k_nearest": run_k_nearest_ablation,
                "threshold": run_threshold_ablation,
                "mask_type": run_mask_type_ablation,
                "soft_mask": run_soft_mask_ablation,
                "covis_mode": run_covis_mode_ablation,
            }
            extra_kwargs = {
                "k_nearest": {"k_values": k_values, "n_runs": args.runs},
                "threshold": {"tau_values": tau_values, "k_nearest": k_values[0] if k_values else 10, "n_runs": args.runs},
                "mask_type": {"mask_types": mask_types, "k_nearest": k_values[0] if k_values else 10, "n_runs": args.runs},
                "soft_mask": {"temperatures": temperatures, "k_nearest": k_values[0] if k_values else 10, "n_runs": args.runs},
                "covis_mode": {"k_nearest": k_values[0] if k_values else 10, "n_runs": args.runs},
            }

            run_multi_sequence_ablation(
                ablation_funcs[args.ablation],
                co3d_dir=co3d_dir,
                max_sequences=args.max_sequences,
                min_frames=args.min_frames,
                num_views=args.num_views,
                output_file=args.output,
                **extra_kwargs[args.ablation],
            )
            return

        # Single sequence mode
        sequences = find_co3d_sequences(co3d_dir)
        if not sequences:
            print(f"❌ No sequences in {co3d_dir}")
            sys.exit(1)

        if args.sequence:
            sequence_dir = co3d_dir / args.sequence
            if not (sequence_dir / "images").is_dir():
                print(f"❌ Sequence not found: {args.sequence}")
                sys.exit(1)
        else:
            sequence_dir = sequences[0]

        print(f"📂 CO3D category: {args.co3d_category}")
        print(f"🎯 Sequence: {sequence_dir.name}")
        print(f"📸 Sampling {args.num_views} views")

        image_dir = prepare_co3d_image_dir(sequence_dir, args.num_views)
        max_images = args.num_views

    # ── Run the ablation ───────────────────────────────────────
    if args.ablation == "k_nearest":
        run_k_nearest_ablation(
            image_dir, k_values=k_values, max_images=max_images,
            n_runs=args.runs, output_file=args.output, sequence_dir=sequence_dir,
        )
    elif args.ablation == "threshold":
        run_threshold_ablation(
            image_dir, tau_values=tau_values,
            max_images=max_images, n_runs=args.runs,
            output_file=args.output, sequence_dir=sequence_dir,
        )
    elif args.ablation == "mask_type":
        run_mask_type_ablation(
            image_dir, mask_types=mask_types,
            k_nearest=k_values[0] if k_values else 10,
            max_images=max_images, n_runs=args.runs,
            output_file=args.output, sequence_dir=sequence_dir,
        )
    elif args.ablation == "soft_mask":
        run_soft_mask_ablation(
            image_dir, temperatures=temperatures,
            max_images=max_images, n_runs=args.runs,
            output_file=args.output, sequence_dir=sequence_dir,
        )
    elif args.ablation == "covis_mode":
        run_covis_mode_ablation(
            image_dir, k_nearest=k_values[0] if k_values else 10,
            max_images=max_images, n_runs=args.runs,
            output_file=args.output, sequence_dir=sequence_dir,
        )
    elif args.ablation == "layer_entropy":
        run_layer_entropy_analysis(
            image_dir, max_images=max_images,
            output_file=args.output,
        )

    # Cleanup temp dir if using CO3D
    if not args.image_dir and sequence_dir:
        import shutil
        shutil.rmtree(image_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
