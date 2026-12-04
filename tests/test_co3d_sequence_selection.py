import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from run_ablations import find_co3d_sequences  # noqa: E402


def _make_sequence(root: Path, name: str, frames: int) -> None:
    images = root / name / "images"
    images.mkdir(parents=True)
    for i in range(frames):
        (images / f"frame{i:06d}.jpg").write_bytes(b"")


def test_min_frames_skips_short_sequences_before_the_limit(tmp_path):
    for name, frames in [("a", 5), ("b", 80), ("c", 72), ("d", 10), ("e", 100)]:
        _make_sequence(tmp_path, name, frames)
    (tmp_path / "frame_annotations.jgz").write_bytes(b"")

    assert [p.name for p in find_co3d_sequences(tmp_path)] == ["a", "b", "c", "d", "e"]
    assert [p.name for p in find_co3d_sequences(tmp_path, 2)] == ["a", "b"]
    assert [p.name for p in find_co3d_sequences(tmp_path, 2, min_frames=72)] == ["b", "c"]
    assert [p.name for p in find_co3d_sequences(tmp_path, 0, min_frames=72)] == ["b", "c", "e"]
