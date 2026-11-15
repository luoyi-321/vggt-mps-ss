import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from pose_error_by_hop import hop_distances, report, sequence_pairs  # noqa: E402


def _cameras(n, noise=0.0, rng=None):
    out = []
    for k in range(n):
        a = 0.1 * k + (rng.normal() * noise if rng is not None else 0.0)
        r = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        out.append(np.hstack([r, np.array([[k * 0.2], [0.0], [1.0]])]))
    return np.stack(out)


def test_hop_distances_chain_and_unreachable():
    mask = np.zeros((4, 4), bool)
    mask[0, 1] = mask[2, 1] = True  # directed edges count both ways
    hops = hop_distances(mask)
    assert hops[0, 2] == 2 and hops[2, 0] == 2 and hops[0, 3] == -1 and hops[1, 1] == 0


def test_sequence_pairs_and_report(tmp_path):
    rng = np.random.default_rng(0)
    gt = _cameras(6)
    chain = np.eye(6, dtype=bool) | np.eye(6, k=1, dtype=bool)
    anchored = chain.copy()
    anchored[:, 0] = anchored[0, :] = True
    for s in range(3):
        d = tmp_path / f"seq{s}"
        d.mkdir()
        np.savez(d / "dense.npz", pred=gt, gt=gt)
        np.savez(d / "uniform.npz", pred=gt, gt=gt, frame_mask=chain)
        np.savez(d / "uniform+anchor.npz", pred=_cameras(6, 0.05, rng), gt=gt, frame_mask=anchored)
    pairs = sequence_pairs(tmp_path / "seq0", "uniform+anchor", "uniform", "dense")
    assert pairs["hop"].shape == (15,) and pairs["hop"].max() == 5
    assert np.allclose(pairs["err_ref"], 0, atol=1e-2)
    assert pairs["direct"].sum() == 5 + 4  # chain edges plus anchor edges not already in the chain
    text = "\n".join(report({f"s{s}": sequence_pairs(tmp_path / f"seq{s}", "uniform+anchor", "uniform", "dense")
                             for s in range(3)}))
    assert "Excess per extra hop" in text and "4+" in text
    assert sequence_pairs(tmp_path / "seq0", "random", "uniform", "dense") is None
