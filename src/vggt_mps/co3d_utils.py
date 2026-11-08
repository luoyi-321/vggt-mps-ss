"""CO3D ground-truth helpers for evaluating VGGT depth predictions.

CO3Dv2 stores depth as float16 values bit-packed into a 16-bit PNG
(``*.jpg.geometric.png``).  Reading the PNG as an integer image and dividing by
65535 yields a non-linear transform of depth that median scaling cannot undo,
so the decoding below mirrors ``co3d/challenge/io.py::load_depth``.

VGGT's ``load_and_preprocess_images(mode="crop")`` resizes every image to a
width of 518 px, rounds the height to a multiple of 14, and centre-crops the
height to 518 px.  :func:`align_to_vggt_crop` applies the same geometry to a
ground-truth map so it is pixel-aligned with VGGT's prediction.
"""

from __future__ import annotations

import gzip
import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image

VGGT_TARGET_SIZE = 518
VGGT_PATCH_SIZE = 14


def load_co3d_depth(path: Path, scale_adjustment: float = 1.0) -> np.ndarray:
    """Decode a CO3D float16-in-uint16 depth PNG into metric-ish float32 depth."""
    depth_pil = Image.open(path)
    depth = (
        np.frombuffer(np.array(depth_pil, dtype=np.uint16), dtype=np.float16)
        .astype(np.float32)
        .reshape((depth_pil.size[1], depth_pil.size[0]))
    )
    return depth * float(scale_adjustment)


def load_co3d_depth_mask(path: Path) -> np.ndarray:
    """Load a CO3D depth mask as a boolean array (True = valid depth)."""
    return np.array(Image.open(path)).astype(np.float32) > 0.5


@lru_cache(maxsize=8)
def _load_annotations(annotation_file: str) -> Dict[Tuple[str, str], dict]:
    with gzip.open(annotation_file, "rt", encoding="utf8") as f:
        entries = json.load(f)
    index = {}
    for entry in entries:
        image_name = Path(entry["image"]["path"]).name
        index[(entry["sequence_name"], image_name)] = entry
    return index


def find_frame_annotation(sequence_dir: Path, image_name: str) -> Optional[dict]:
    """Return the ``frame_annotations.jgz`` entry for one image, if available.

    ``sequence_dir`` is ``<co3d_root>/<category>/<sequence_name>``; the
    annotation file lives in the category directory.
    """
    annotation_file = Path(sequence_dir).parent / "frame_annotations.jgz"
    if not annotation_file.exists():
        return None
    return _load_annotations(str(annotation_file)).get(
        (Path(sequence_dir).name, Path(image_name).name)
    )


def load_co3d_gt_frame(
    sequence_dir: Path, image_name: str
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Load (depth, valid_mask) for one CO3D frame at its original resolution.

    Uses ``scale_adjustment`` from ``frame_annotations.jgz`` when present.
    Returns ``(None, None)`` if the depth file is missing.
    """
    sequence_dir = Path(sequence_dir)
    image_name = Path(image_name).name
    depth_path = sequence_dir / "depths" / f"{image_name}.geometric.png"
    mask_path = sequence_dir / "depth_masks" / f"{Path(image_name).stem}.png"
    scale = 1.0

    annotation = find_frame_annotation(sequence_dir, image_name)
    if annotation is not None and annotation.get("depth"):
        depth_info = annotation["depth"]
        scale = depth_info.get("scale_adjustment", 1.0) or 1.0
        dataset_root = sequence_dir.parent.parent
        if depth_info.get("path"):
            depth_path = dataset_root / depth_info["path"]
        if depth_info.get("mask_path"):
            mask_path = dataset_root / depth_info["mask_path"]

    if not depth_path.exists():
        return None, None
    depth = load_co3d_depth(depth_path, scale)
    valid = depth > 0
    if mask_path.exists():
        mask = load_co3d_depth_mask(mask_path)
        if mask.shape == depth.shape:
            valid &= mask
    return depth, valid


def load_co3d_gt_extrinsics(
    sequence_dir: Path, image_names
) -> Optional[np.ndarray]:
    """GT world-to-camera extrinsics ``[S, 3, 4]`` (OpenCV) for the given frames.

    Returns ``None`` if any frame lacks a ``viewpoint`` annotation.
    """
    from .pose_metrics import pytorch3d_to_opencv_extrinsic

    extrinsics = []
    for image_name in image_names:
        annotation = find_frame_annotation(Path(sequence_dir), Path(image_name).name)
        viewpoint = (annotation or {}).get("viewpoint")
        if not viewpoint or "R" not in viewpoint or "T" not in viewpoint:
            return None
        extrinsics.append(pytorch3d_to_opencv_extrinsic(viewpoint["R"], viewpoint["T"]))
    return np.stack(extrinsics)


def vggt_crop_geometry(
    width: int, height: int, target_size: int = VGGT_TARGET_SIZE
) -> Tuple[int, int, int]:
    """Return ``(resized_width, resized_height, crop_top)`` for VGGT crop mode."""
    new_width = target_size
    new_height = round(height * (new_width / width) / VGGT_PATCH_SIZE) * VGGT_PATCH_SIZE
    crop_top = (new_height - target_size) // 2 if new_height > target_size else 0
    return new_width, new_height, crop_top


def align_to_vggt_crop(
    array: np.ndarray, target_size: int = VGGT_TARGET_SIZE
) -> np.ndarray:
    """Resize/crop a GT map (depth or mask) exactly like VGGT crops the image.

    Nearest-neighbour resampling is used so depth values are never blended
    across object boundaries and masks stay binary.
    """
    height, width = array.shape[:2]
    new_width, new_height, crop_top = vggt_crop_geometry(width, height, target_size)
    is_bool = array.dtype == np.bool_
    source = array.astype(np.float32)
    resized = np.array(
        Image.fromarray(source).resize(
            (new_width, new_height), Image.Resampling.NEAREST
        )
    )
    if new_height > target_size:
        resized = resized[crop_top : crop_top + target_size]
    return resized > 0.5 if is_bool else resized


def unpad_prediction(pred: np.ndarray, gt_shape: Tuple[int, int]) -> np.ndarray:
    """Undo VGGT's centred white padding for mixed-size image batches."""
    pred_h, pred_w = pred.shape[:2]
    gt_h, gt_w = gt_shape
    if pred_h < gt_h or pred_w < gt_w:
        raise ValueError(f"prediction {pred.shape} is smaller than GT {gt_shape}")
    top = (pred_h - gt_h) // 2
    left = (pred_w - gt_w) // 2
    return pred[top : top + gt_h, left : left + gt_w]


__all__ = [
    "align_to_vggt_crop",
    "find_frame_annotation",
    "load_co3d_depth",
    "load_co3d_depth_mask",
    "load_co3d_gt_extrinsics",
    "load_co3d_gt_frame",
    "unpad_prediction",
    "vggt_crop_geometry",
]
