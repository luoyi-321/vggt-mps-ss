"""Tests for the scene-dataset pose ablation helpers."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_pose_scenes as rps  # noqa: E402
from tests.test_pose_metrics import _orbit_cameras  # noqa: E402
from vggt_mps.pose_metrics import pose_metrics  # noqa: E402


def _make_sequence(path, extrinsics, as_c2w=False):
    (path / "images").mkdir(parents=True)
    entries = []
    for i, e in enumerate(extrinsics):
        r, t = e[:, :3], e[:, 3]
        if as_c2w:
            r, t = r.T, -r.T @ t
        entries.append({"frame": f"frame_{i:04d}.jpg", "R": r.tolist(), "t": t.tolist()})
    (path / "poses.json").write_text(json.dumps(entries))


def test_find_sequences_interleaves_groups(tmp_path):
    cams = _orbit_cameras(3)
    for env, traj in [("a", "P0"), ("a", "P1"), ("a", "P2"), ("b", "P0")]:
        _make_sequence(tmp_path / env / traj, cams)
    (tmp_path / "a" / "no_images").mkdir()
    (tmp_path / "a" / "no_images" / "poses.json").write_text("[]")
    names = [str(p.relative_to(tmp_path)) for p in rps.find_sequences(tmp_path)]
    assert names == ["a/P0", "b/P0", "a/P1", "a/P2"]


@pytest.mark.parametrize("stored_c2w", [False, True])
def test_conventions_recover_world_to_camera(tmp_path, stored_c2w):
    cams = _orbit_cameras(5)
    _make_sequence(tmp_path / "s", cams, as_c2w=stored_c2w)
    names = [f"frame_{i:04d}.jpg" for i in range(5)]
    right = "c2w" if stored_c2w else "w2c"
    wrong = "w2c" if stored_c2w else "c2w"
    np.testing.assert_allclose(rps.load_extrinsics(tmp_path / "s", names, right), cams, atol=1e-12)
    assert pose_metrics(rps.load_extrinsics(tmp_path / "s", names, right), cams)["auc30"] == 1.0
    assert pose_metrics(rps.load_extrinsics(tmp_path / "s", names, wrong), cams)["auc30"] < 1.0
    gl = rps.load_extrinsics(tmp_path / "s", names, right + "_gl")
    np.testing.assert_allclose(gl[:, :, :3], rps.GL_FLIP @ cams[:, :, :3], atol=1e-12)
    assert rps.load_extrinsics(tmp_path / "s", ["missing.jpg"], right) is None
    with pytest.raises(ValueError):
        rps.load_extrinsics(tmp_path / "s", names, "bad")


def test_ned_convention_maps_camera_axes(tmp_path):
    cams = _orbit_cameras(4)
    # Store camera-to-world poses whose camera axes are NED (x fwd, y right, z down).
    ned_w2c = np.stack([np.hstack([rps.NED_TO_CV.T @ c[:, :3], (rps.NED_TO_CV.T @ c[:, 3])[:, None]]) for c in cams])
    _make_sequence(tmp_path / "s", ned_w2c, as_c2w=True)
    names = [f"frame_{i:04d}.jpg" for i in range(4)]
    np.testing.assert_allclose(rps.load_extrinsics(tmp_path / "s", names, "c2w_ned"), cams, atol=1e-12)
