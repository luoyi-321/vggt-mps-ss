#!/usr/bin/env python3
"""Per-config means and paired per-sequence tests over multi-sequence ablation JSONs.

Several result files (from ``run_ablations.py --multi-sequence``) can be merged;
the first file that contains a config for a sequence wins, so ``dense`` from the
first file is the reference.  Pairs are compared on the sequences both configs share
with a two-sided sign-flip permutation test (exact up to 18 sequences).

Example::

    python scripts/paired_stats.py results/cosa_v2/graphs20_bottle.json \\
        results/cosa_v2/anchor20_bottle.json \\
        --pairs uniform+anchor/uniform,bridge:2+anchor/bridge:2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

# (key, display scale, higher_is_better)
METRICS = {
    "gt_abs_rel": (1.0, False),
    "auc30": (100.0, True),
    "rra30": (100.0, True),
    "rta30": (100.0, True),
}


def load_runs(paths: Sequence[Path]) -> Dict[str, Dict[str, Dict[str, float]]]:
    """``{sequence: {config: metrics}}`` merged over files (first file wins)."""
    merged: Dict[str, Dict[str, Dict[str, float]]] = {}
    for path in paths:
        data = json.loads(Path(path).read_text())
        for seq, result in data.get("sequences", {}).items():
            configs = merged.setdefault(seq, {})
            for name, metrics in result.get("configurations", {}).items():
                configs.setdefault(name, metrics)
    return merged


def permutation_p(diff: np.ndarray, n_samples: int = 200_000, seed: int = 0) -> float:
    """Two-sided paired sign-flip permutation p-value for a zero mean difference."""
    diff = np.asarray(diff, dtype=np.float64)
    n = diff.size
    if n == 0 or not np.any(diff):
        return 1.0
    if n <= 18:
        signs = 1 - 2 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1)
    else:
        signs = np.random.default_rng(seed).choice([-1, 1], size=(n_samples, n))
    return float(np.mean(np.abs(signs @ diff) >= abs(diff.sum()) - 1e-12))


def metric_column(runs, config: str, key: str) -> Dict[str, float]:
    out = {}
    for seq, configs in runs.items():
        value = configs.get(config, {}).get(key)
        if value is not None and value >= 0:
            out[seq] = float(value)
    return out


def paired(runs, a: str, b: str, key: str) -> Tuple[float, int, int, float]:
    """Mean of a - b (raw units), wins of a, shared count, permutation p."""
    col_a, col_b = metric_column(runs, a, key), metric_column(runs, b, key)
    shared = sorted(set(col_a) & set(col_b))
    diff = np.array([col_a[s] - col_b[s] for s in shared])
    if diff.size == 0:
        return float("nan"), 0, 0, float("nan")
    higher_better = METRICS[key][1]
    wins = int(((diff > 0) if higher_better else (diff < 0)).sum())
    return float(diff.mean()), wins, len(shared), permutation_p(diff)


def summary_table(runs) -> List[str]:
    configs = sorted({c for configs in runs.values() for c in configs})
    lines = [f"{'config':24s} {'n':>3s} {'time s':>7s} {'KV':>6s} {'AbsRel':>8s} "
             f"{'RRA30':>6s} {'RTA30':>6s} {'AUC30':>6s}"]
    for config in configs:
        def mean(key, scale=1.0):
            values = list(metric_column(runs, config, key).values())
            return scale * float(np.mean(values)) if values else float("nan")
        n = max(len(metric_column(runs, config, k)) for k in ("gt_abs_rel", "auc30", "time_ms"))
        lines.append(
            f"{config:24s} {n:3d} {mean('time_ms', 1e-3):7.1f} {mean('kv_fraction'):6.3f} "
            f"{mean('gt_abs_rel'):8.4f} {mean('rra30', 100):6.1f} {mean('rta30', 100):6.1f} "
            f"{mean('auc30', 100):6.1f}"
        )
    return lines


def pair_table(runs, pairs: Sequence[Tuple[str, str]]) -> List[str]:
    lines = [f"{'a vs b':40s} {'dAbsRel':>9s} {'wins':>6s} {'p':>6s} | "
             f"{'dAUC30':>7s} {'wins':>6s} {'p':>6s}"]
    for a, b in pairs:
        cells = []
        for key in ("gt_abs_rel", "auc30"):
            mean, wins, n, p = paired(runs, a, b, key)
            scale = METRICS[key][0]
            width = 9 if key == "gt_abs_rel" else 7
            fmt = f"{{:+{width}.4f}}" if key == "gt_abs_rel" else f"{{:+{width}.1f}}"
            cells.append(f"{fmt.format(mean * scale)} {f'{wins}/{n}':>6s} {p:6.3f}")
        lines.append(f"{a + ' vs ' + b:40s} {cells[0]} | {cells[1]}")
    return lines


def parse_pairs(text: str) -> List[Tuple[str, str]]:
    """``"a/b,c/d"`` -> ``[(a, b), (c, d)]`` (config names may contain ``:`` and ``+``)."""
    pairs = []
    for item in filter(None, (x.strip() for x in text.split(","))):
        a, sep, b = item.partition("/")
        if not sep or not a or not b:
            raise ValueError(f"cannot split pair {item!r}; use a/b")
        pairs.append((a.strip(), b.strip()))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--pairs", default="", help="comma-separated a/b pairs (a minus b)")
    parser.add_argument("--ref", default="dense", help="also compare every config against this one (empty to skip)")
    args = parser.parse_args()

    runs = load_runs(args.files)
    print(f"sequences: {len(runs)}\n")
    print("\n".join(summary_table(runs)))
    pairs = parse_pairs(args.pairs)
    if args.ref:
        configs = sorted({c for configs in runs.values() for c in configs} - {args.ref})
        pairs += [(c, args.ref) for c in configs]
    if pairs:
        print("\nPaired (a - b). AbsRel: lower is better; AUC30: higher is better")
        print("\n".join(pair_table(runs, pairs)))


if __name__ == "__main__":
    main()
