"""Unit tests for relative camera pose metrics and CO3D camera conversion."""

import gzip
import json

import numpy as np
import pytest

from vggt_mps.co3d_utils import load_co3d_gt_extrinsics
from vggt_mps.pose_metrics import (
    pose_auc,
    pose_metrics,
    pytorch3d_to_opencv_extrinsic,
    relative_pose_errors,
)


def _rotation(axis, degrees):
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    theta = np.radians(degrees)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(theta) * k + (1 - np.cos(theta)) * k @ k


def _orbit_cameras(count=6, radius=3.0):
    """World-to-camera extrinsics of cameras on a circle looking at the origin."""
    extrinsics = []
    for angle in np.linspace(0, 300, count):
        rotation = _rotation([0, 1, 0], angle)
        centre = rotation.T @ np.array([0.0, 0.0, -radius])
        extrinsics.append(np.hstack([rotation, (-rotation @ centre)[:, None]]))
    return np.stack(extrinsics)


def test_identical_poses_have_zero_error():
    cameras = _orbit_cameras()
    metrics = pose_metrics(cameras, cameras)
    assert metrics["pose_pairs"] == 15
    assert metrics["rra15"] == metrics["rta15"] == metrics["auc30"] == 1.0
    assert metrics["rot_err_mean"] == pytest.approx(0.0, abs=1e-5)


def test_metrics_ignore_world_frame_and_scale():
    cameras = _orbit_cameras()
    # Change of world frame X = s * Q X' + c leaves relative rotations unchanged
    # and scales relative translations by s.
    q, c, s = _rotation([1, 2, 3], 40), np.array([0.5, -1.0, 2.0]), 2.5
    moved = []
    for extrinsic in cameras:
        rotation, translation = extrinsic[:, :3], extrinsic[:, 3]
        moved.append(np.hstack([rotation @ q, (s * translation + rotation @ c)[:, None]]))
    rotation_error, translation_error = relative_pose_errors(np.stack(moved), cameras)
    assert rotation_error.max() == pytest.approx(0.0, abs=1e-4)
    assert translation_error.max() == pytest.approx(0.0, abs=1e-4)


def test_rotation_perturbation_is_measured():
    cameras = _orbit_cameras(count=3)
    perturbed = cameras.copy()
    perturbed[2, :, :3] = _rotation([0, 0, 1], 20) @ cameras[2, :, :3]
    perturbed[2, :, 3] = _rotation([0, 0, 1], 20) @ cameras[2, :, 3]
    rotation_error, _ = relative_pose_errors(perturbed, cameras)
    # Pairs (0,1), (0,2), (1,2): only the two pairs with frame 2 are off by 20 degrees.
    np.testing.assert_allclose(rotation_error, [0.0, 20.0, 20.0], atol=1e-4)
    metrics = pose_metrics(perturbed, cameras)
    assert metrics["rra15"] == pytest.approx(1 / 3)
    assert metrics["rra30"] == 1.0


def test_pose_auc_matches_threshold_average():
    errors = np.array([0.5, 10.5, 40.0])
    # Below t for t = 1..30: first error always, second for t >= 11 (20 values).
    expected = np.mean([(1 + (t > 10.5)) / 3 for t in range(1, 31)])
    assert pose_auc(errors, np.zeros(3)) == pytest.approx(expected)
    assert pose_auc(np.array([]), np.array([])) == 0.0


def test_pytorch3d_conversion_matches_projection():
    rotation = _rotation([0.3, 1.0, -0.2], 35)
    translation = np.array([0.2, -0.4, 3.0])
    point = np.array([0.1, 0.7, -0.5])
    # PyTorch3D: row vectors, camera x-left / y-up.
    camera_p3d = point @ rotation + translation
    extrinsic = pytorch3d_to_opencv_extrinsic(rotation, translation)
    camera_cv = extrinsic[:, :3] @ point + extrinsic[:, 3]
    np.testing.assert_allclose(camera_cv, camera_p3d * np.array([-1, -1, 1]), atol=1e-12)


def test_load_co3d_gt_extrinsics(tmp_path):
    seq = tmp_path / "bottle" / "seq1"
    seq.mkdir(parents=True)
    annotations = [
        {
            "sequence_name": "seq1",
            "frame_number": n,
            "image": {"path": f"bottle/seq1/images/frame{n:06d}.jpg", "size": [4, 6]},
            "viewpoint": {"R": np.eye(3).tolist(), "T": [0.0, 0.0, float(n)]},
        }
        for n in (1, 2)
    ]
    with gzip.open(tmp_path / "bottle" / "frame_annotations.jgz", "wt") as f:
        json.dump(annotations, f)

    extrinsics = load_co3d_gt_extrinsics(seq, ["frame000001.jpg", "frame000002.jpg"])
    assert extrinsics.shape == (2, 3, 4)
    np.testing.assert_allclose(extrinsics[1, :, 3], [0.0, 0.0, 2.0])
    np.testing.assert_allclose(extrinsics[0, :, :3], np.diag([-1.0, -1.0, 1.0]))
    assert load_co3d_gt_extrinsics(seq, ["frame000009.jpg"]) is None
