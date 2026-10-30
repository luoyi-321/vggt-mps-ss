"""Unit tests for CO3D ground-truth decoding and VGGT crop alignment."""

import gzip
import json

import numpy as np
import pytest
from PIL import Image

from vggt_mps.co3d_utils import (
    align_to_vggt_crop,
    load_co3d_depth,
    load_co3d_gt_frame,
    unpad_prediction,
    vggt_crop_geometry,
)


def _store_co3d_depth(depth, path):
    # Same encoding as co3d/challenge/io.py::store_depth.
    packed = np.frombuffer(depth.astype(np.float16), dtype=np.uint16).reshape(depth.shape)
    Image.fromarray(packed).save(path)


def test_depth_is_decoded_as_float16_not_uint16(tmp_path):
    depth = np.array([[0.0, 0.9], [1.7, 3.2]], dtype=np.float32)
    _store_co3d_depth(depth, tmp_path / "d.png")
    decoded = load_co3d_depth(tmp_path / "d.png", scale_adjustment=2.0)
    np.testing.assert_allclose(decoded, depth * 2.0, rtol=1e-3)


def test_gt_frame_uses_annotation_scale_and_depth_mask(tmp_path):
    seq = tmp_path / "microwave" / "seq1"
    (seq / "depths").mkdir(parents=True)
    (seq / "depth_masks").mkdir()
    depth = np.full((4, 6), 2.0, dtype=np.float32)
    _store_co3d_depth(depth, seq / "depths" / "frame000001.jpg.geometric.png")
    mask = np.ones((4, 6), dtype=np.uint8)
    mask[0, 0] = 0
    Image.fromarray(mask.astype(bool)).save(seq / "depth_masks" / "frame000001.png")
    annotations = [{
        "sequence_name": "seq1",
        "frame_number": 1,
        "image": {"path": "microwave/seq1/images/frame000001.jpg", "size": [4, 6]},
        "depth": {
            "path": "microwave/seq1/depths/frame000001.jpg.geometric.png",
            "scale_adjustment": 1.5,
            "mask_path": "microwave/seq1/depth_masks/frame000001.png",
        },
    }]
    with gzip.open(tmp_path / "microwave" / "frame_annotations.jgz", "wt") as f:
        json.dump(annotations, f)

    loaded, valid = load_co3d_gt_frame(seq, "frame000001.jpg")
    np.testing.assert_allclose(loaded, 3.0, rtol=1e-3)
    assert not valid[0, 0]
    assert valid.sum() == 23
    assert load_co3d_gt_frame(seq, "frame000099.jpg") == (None, None)


@pytest.mark.parametrize(
    "width,height,expected",
    [
        (342, 456, (518, 686, 84)),  # portrait CO3D frame: crop 84 rows top
        (616, 292, (518, 252, 0)),   # landscape: no crop
    ],
)
def test_crop_geometry_matches_vggt_load_fn(width, height, expected):
    assert vggt_crop_geometry(width, height) == expected


def test_align_to_vggt_crop_shapes_and_mask_dtype():
    portrait = np.arange(456 * 342, dtype=np.float32).reshape(456, 342)
    aligned = align_to_vggt_crop(portrait)
    assert aligned.shape == (518, 518)
    # Nearest-neighbour keeps original values (no blending).
    assert np.isin(aligned, portrait).all()

    mask = np.zeros((292, 616), dtype=bool)
    mask[:, 300:] = True
    aligned_mask = align_to_vggt_crop(mask)
    assert aligned_mask.dtype == np.bool_
    assert aligned_mask.shape == (252, 518)


def test_align_matches_vggt_preprocessing_shape(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    load_fn = pytest.importorskip("vggt.utils.load_fn")
    Image.new("RGB", (342, 456)).save(tmp_path / "a.png")
    images = load_fn.load_and_preprocess_images([str(tmp_path / "a.png")])
    assert tuple(images.shape[-2:]) == align_to_vggt_crop(np.zeros((456, 342))).shape
    assert isinstance(images, torch.Tensor)


def test_unpad_prediction_strips_centred_padding():
    pred = np.zeros((10, 8), dtype=np.float32)
    pred[2:8, 1:7] = 1.0
    np.testing.assert_array_equal(unpad_prediction(pred, (6, 6)), np.ones((6, 6)))
    with pytest.raises(ValueError):
        unpad_prediction(pred, (12, 8))
