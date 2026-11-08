"""Relative camera pose metrics for CO3D, following the VGGT / PoseDiffusion protocol.

For every frame pair ``(i, j)`` the relative pose ``R_ij = R_j R_i^T``,
``t_ij = t_j - R_ij t_i`` is compared between prediction and ground truth:

* rotation error: geodesic angle of ``R_ij_pred^T R_ij_gt`` (degrees);
* translation error: angle between the relative translation directions,
  sign-agnostic (``arccos |cos|``), so scale and sign ambiguity do not count.

RRA@t / RTA@t are the fractions of pairs below ``t`` degrees, and AUC@t is the
area under the accuracy curve of ``max(rotation, translation)`` error over
integer thresholds ``1..t``.

Extrinsics are world-to-camera ``[S, 3, 4]`` in OpenCV convention, which is
what ``vggt.utils.pose_enc.pose_encoding_to_extri_intri`` returns.
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np


def pytorch3d_to_opencv_extrinsic(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """Convert a CO3D (PyTorch3D) viewpoint to an OpenCV world-to-camera ``[3, 4]``.

    PyTorch3D uses row vectors (``X_cam = X_world R + T``) and x-left / y-up
    camera axes; OpenCV uses column vectors and x-right / y-down.
    """
    rotation = np.array(rotation, dtype=np.float64)
    translation = np.array(translation, dtype=np.float64)
    rotation[:, :2] *= -1
    translation[:2] *= -1
    return np.hstack([rotation.T, translation[:, None]])


def _pair_indices(frame_count: int) -> Tuple[np.ndarray, np.ndarray]:
    i, j = np.triu_indices(frame_count, k=1)
    return i, j


def relative_pose_errors(
    pred_extrinsics: np.ndarray, gt_extrinsics: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-pair rotation and translation-direction errors in degrees."""
    pred = np.asarray(pred_extrinsics, dtype=np.float64)
    gt = np.asarray(gt_extrinsics, dtype=np.float64)
    if pred.shape != gt.shape or pred.ndim != 3 or pred.shape[1:] != (3, 4):
        raise ValueError(f"expected matching [S, 3, 4] extrinsics, got {pred.shape} and {gt.shape}")
    i, j = _pair_indices(pred.shape[0])

    def relative(extrinsics):
        rotation, translation = extrinsics[:, :, :3], extrinsics[:, :, 3]
        rel_rotation = rotation[j] @ np.transpose(rotation[i], (0, 2, 1))
        rel_translation = translation[j] - np.einsum("pab,pb->pa", rel_rotation, translation[i])
        return rel_rotation, rel_translation

    pred_r, pred_t = relative(pred)
    gt_r, gt_t = relative(gt)

    delta = np.transpose(pred_r, (0, 2, 1)) @ gt_r
    cos_r = np.clip((np.trace(delta, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
    rotation_error = np.degrees(np.arccos(cos_r))

    eps = 1e-12
    pred_dir = pred_t / (np.linalg.norm(pred_t, axis=1, keepdims=True) + eps)
    gt_dir = gt_t / (np.linalg.norm(gt_t, axis=1, keepdims=True) + eps)
    cos_t = np.clip(np.abs(np.sum(pred_dir * gt_dir, axis=1)), 0.0, 1.0)
    translation_error = np.degrees(np.arccos(cos_t))
    return rotation_error, translation_error


def pose_auc(rotation_error: np.ndarray, translation_error: np.ndarray, max_threshold: int = 30) -> float:
    """Mean accuracy of ``max(r, t)`` error over thresholds ``1..max_threshold`` degrees."""
    error = np.maximum(rotation_error, translation_error)
    if error.size == 0:
        return 0.0
    thresholds = np.arange(1, max_threshold + 1)
    return float(np.mean([(error < t).mean() for t in thresholds]))


def pose_metrics(
    pred_extrinsics: np.ndarray,
    gt_extrinsics: np.ndarray,
    thresholds: Sequence[int] = (15, 30),
) -> Dict[str, float]:
    """RRA / RTA at each threshold, AUC@30 and mean errors, as fractions in [0, 1]."""
    rotation_error, translation_error = relative_pose_errors(pred_extrinsics, gt_extrinsics)
    metrics: Dict[str, float] = {"pose_pairs": int(rotation_error.size)}
    for t in thresholds:
        metrics[f"rra{t}"] = float((rotation_error < t).mean()) if rotation_error.size else 0.0
        metrics[f"rta{t}"] = float((translation_error < t).mean()) if translation_error.size else 0.0
    metrics["auc30"] = pose_auc(rotation_error, translation_error, 30)
    metrics["rot_err_mean"] = float(rotation_error.mean()) if rotation_error.size else 0.0
    metrics["trans_err_mean"] = float(translation_error.mean()) if translation_error.size else 0.0
    return metrics


__all__ = [
    "pose_auc",
    "pose_metrics",
    "pytorch3d_to_opencv_extrinsic",
    "relative_pose_errors",
]
