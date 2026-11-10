"""Tests for the paired multi-sequence statistics script."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paired_stats  # noqa: E402


def _write(path, configs_by_seq):
    sequences = {seq: {"configurations": cfgs} for seq, cfgs in configs_by_seq.items()}
    path.write_text(json.dumps({"sequences": sequences}))
    return path


def test_merge_pairs_and_permutation(tmp_path):
    first = _write(tmp_path / "a.json", {
        f"s{i}": {"dense": {"gt_abs_rel": 0.02, "auc30": 0.85}, "uniform": {"gt_abs_rel": 0.03, "auc30": 0.15}}
        for i in range(6)
    })
    second = _write(tmp_path / "b.json", {
        f"s{i}": {"dense": {"gt_abs_rel": 9.0}, "uniform+anchor": {"gt_abs_rel": 0.025, "auc30": 0.75}}
        for i in range(5)
    })
    runs = paired_stats.load_runs([first, second])
    assert runs["s0"]["dense"]["gt_abs_rel"] == 0.02  # first file wins
    mean, wins, n, p = paired_stats.paired(runs, "uniform+anchor", "uniform", "auc30")
    assert (wins, n) == (5, 5) and mean == pytest.approx(0.6)
    assert p == pytest.approx(2 / 32)  # exact: only all-plus / all-minus reach the sum
    assert paired_stats.paired(runs, "uniform+anchor", "uniform", "gt_abs_rel")[1] == 5
    assert paired_stats.permutation_p(np.zeros(4)) == 1.0
    assert paired_stats.parse_pairs("bridge:2+anchor/bridge:2, a/b") == [("bridge:2+anchor", "bridge:2"), ("a", "b")]
    with pytest.raises(ValueError):
        paired_stats.parse_pairs("ab")
    assert len(paired_stats.summary_table(runs)) == 4
