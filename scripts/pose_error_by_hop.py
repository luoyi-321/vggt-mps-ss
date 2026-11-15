#!/usr/bin/env python3
"""Where does a sparse frame graph add pose error?  Per-pair excess error by graph hop.

Reads the ``.npz`` dumps written by ``run_pose_scenes.py --dump-dir`` (one folder
per sequence, one file per configuration).  For every frame pair the pose error
``max(rotation, translation-direction)`` in degrees is computed for the sparse
config and for the reference (dense), and the *excess* ``err(config) - err(ref)``
is related to:

* ``hop``  -- shortest-path length between the two frames in the *base* graph
  (e.g. ``uniform`` without the anchor; with the anchor every frame is 1-2 hops
  from every other, so that graph carries no information);
* ``gap``  -- temporal index gap ``|i - j|``;
* ``rot``  -- GT relative rotation angle, a proxy for how hard the pair is.

Pairs that are hard even for dense VGGT are controlled for by using the excess
and by a per-sequence least-squares fit ``excess ~ hop + gap + rot`` (standardised
covariates).  The per-sequence hop coefficients are then summarised with a
sign-flip permutation p and a bootstrap 95% CI over sequences.

Example::

    python scripts/pose_error_by_hop.py results/cosa_v2/dumps/tartanair \\
        --config uniform+anchor --base uniform
"""

from __future__ import annotations

import argparse
import sys
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for extra in (PROJECT_ROOT / "src", PROJECT_ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from paired_stats import permutation_p  # noqa: E402
from vggt_mps.pose_metrics import relative_pose_errors  # noqa: E402

HOP_BINS = ("1", "2", "3", "4+", "unreachable")


def pair_errors(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """``max(rotation, translation)`` error per pair, in ``np.triu_indices(S, 1)`` order."""
    rotation, translation = relative_pose_errors(pred, gt)
    return np.maximum(rotation, translation)


def hop_distances(frame_mask: np.ndarray) -> np.ndarray:
    """All-pairs BFS hop count on the undirected version of ``frame_mask`` (-1 = unreachable)."""
    adjacency = np.asarray(frame_mask, dtype=bool)
    adjacency = adjacency | adjacency.T
    np.fill_diagonal(adjacency, False)
    n = adjacency.shape[0]
    neighbours = [np.flatnonzero(row) for row in adjacency]
    hops = np.full((n, n), -1, dtype=np.int64)
    for source in range(n):
        hops[source, source] = 0
        queue = deque([source])
        while queue:
            node = queue.popleft()
            for nxt in neighbours[node]:
                if hops[source, nxt] < 0:
                    hops[source, nxt] = hops[source, node] + 1
                    queue.append(nxt)
    return hops


def hop_bin(hop: int) -> str:
    if hop < 0:
        return "unreachable"
    return str(hop) if hop < 4 else "4+"


def sequence_pairs(seq_dir: Path, config: str, base: str, ref: str) -> Optional[Dict[str, np.ndarray]]:
    """Per-pair arrays for one sequence, or None if a needed dump is missing."""
    files = {name: seq_dir / f"{name.replace('/', '_')}.npz" for name in (config, base, ref)}
    if not all(path.exists() for path in files.values()):
        return None
    data = {name: np.load(path) for name, path in files.items()}
    if "gt" not in data[ref] or "frame_mask" not in data[base]:
        return None
    gt = data[ref]["gt"]
    i, j = np.triu_indices(gt.shape[0], k=1)
    hops = hop_distances(data[base]["frame_mask"])[i, j]
    kv = data[config]["frame_mask"] if "frame_mask" in data[config] else np.ones((gt.shape[0],) * 2, bool)
    rel_rot = gt[j, :, :3] @ np.transpose(gt[i, :, :3], (0, 2, 1))
    cos = np.clip((np.trace(rel_rot, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
    err_cfg = pair_errors(data[config]["pred"], gt)
    err_ref = pair_errors(data[ref]["pred"], gt)
    return {
        "err_cfg": err_cfg,
        "err_ref": err_ref,
        "excess": err_cfg - err_ref,
        "hop": hops,
        "direct": (kv[i, j] | kv[j, i]).astype(bool),
        "gap": (j - i).astype(np.float64),
        "rot": np.degrees(np.arccos(cos)),
    }


def hop_coefficient(pairs: Dict[str, np.ndarray]) -> float:
    """Excess error per extra hop, controlling for temporal gap and GT rotation (standardised)."""
    keep = pairs["hop"] >= 0
    if keep.sum() < 5 or np.unique(pairs["hop"][keep]).size < 2:
        return float("nan")

    def z(x):
        x = x[keep].astype(np.float64)
        return (x - x.mean()) / (x.std() + 1e-12)

    design = np.column_stack([np.ones(keep.sum()), pairs["hop"][keep].astype(np.float64), z(pairs["gap"]), z(pairs["rot"])])
    coef, *_ = np.linalg.lstsq(design, pairs["excess"][keep], rcond=None)
    return float(coef[1])


def bootstrap_ci(values: np.ndarray, n: int = 10_000, seed: int = 0) -> tuple:
    values = np.asarray(values, dtype=np.float64)
    if values.size < 2:
        return float("nan"), float("nan")
    means = np.random.default_rng(seed).choice(values, size=(n, values.size)).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def gap_tertiles(all_gaps: np.ndarray) -> np.ndarray:
    return np.quantile(all_gaps, [1 / 3, 2 / 3])


def report(per_seq: Dict[str, Dict[str, np.ndarray]]) -> List[str]:
    lines = [f"sequences: {len(per_seq)}", ""]
    lines.append("Per-sequence mean, then mean over sequences (degrees). excess = config - ref.")
    lines.append(f"{'hop (base graph)':18s} {'seqs':>4s} {'pairs':>6s} {'ref err':>8s} {'cfg err':>8s} "
                 f"{'excess':>7s} {'95% CI':>17s}")
    for b in HOP_BINS:
        rows = [(p["err_ref"][m].mean(), p["err_cfg"][m].mean(), p["excess"][m].mean(), m.sum())
                for p in per_seq.values()
                for m in [np.array([hop_bin(h) == b for h in p["hop"]])] if m.any()]
        if not rows:
            continue
        ref, cfg, exc, cnt = map(np.array, zip(*rows))
        lo, hi = bootstrap_ci(exc)
        lines.append(f"{b:18s} {len(rows):4d} {int(cnt.sum()):6d} {ref.mean():8.2f} {cfg.mean():8.2f} "
                     f"{exc.mean():+7.2f} [{lo:+6.2f}, {hi:+6.2f}]")

    edges = gap_tertiles(np.concatenate([p["gap"] for p in per_seq.values()]))
    lines += ["", f"Excess by hop within temporal-gap tertiles (gap <= {edges[0]:.0f}, <= {edges[1]:.0f}, rest):"]
    lines.append(f"{'hop':12s} " + " ".join(f"{name:>14s}" for name in ("short gap", "mid gap", "long gap")))
    for b in HOP_BINS:
        cells = []
        for t in range(3):
            vals = []
            for p in per_seq.values():
                tert = np.digitize(p["gap"], edges, right=True)
                m = (tert == t) & np.array([hop_bin(h) == b for h in p["hop"]])
                if m.any():
                    vals.append(p["excess"][m].mean())
            cells.append(f"{np.mean(vals):+7.2f} (n={len(vals):2d})" if vals else f"{'-':>14s}")
        if any(c.strip() != "-" for c in cells):
            lines.append(f"{b:12s} " + " ".join(f"{c:>14s}" for c in cells))

    direct = [(p["excess"][p["direct"]].mean(), p["excess"][~p["direct"]].mean())
              for p in per_seq.values() if p["direct"].any() and (~p["direct"]).any()]
    if direct:
        d = np.array([a - b for a, b in direct])
        lines += ["", f"Pairs with a direct K/V edge in the config minus pairs without: "
                      f"{d.mean():+.2f} deg, p={permutation_p(d):.3f} (n={d.size})"]

    coefs = np.array([c for c in (hop_coefficient(p) for p in per_seq.values()) if np.isfinite(c)])
    if coefs.size:
        lo, hi = bootstrap_ci(coefs)
        lines += ["", f"Excess per extra hop, controlling gap and GT rotation: {coefs.mean():+.2f} deg "
                      f"[{lo:+.2f}, {hi:+.2f}], >0 in {(coefs > 0).sum()}/{coefs.size}, "
                      f"p={permutation_p(coefs):.3f}"]
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dump_dir", type=Path)
    parser.add_argument("--config", default="uniform+anchor", help="sparse config whose excess error is analysed")
    parser.add_argument("--base", default="uniform", help="config whose frame mask defines hop distance")
    parser.add_argument("--ref", default="dense")
    args = parser.parse_args()

    per_seq = {}
    for seq_dir in sorted({p.parent for p in args.dump_dir.rglob("*.npz")}):
        pairs = sequence_pairs(seq_dir, args.config, args.base, args.ref)
        if pairs is not None:
            per_seq[str(seq_dir.relative_to(args.dump_dir))] = pairs
    if not per_seq:
        sys.exit(f"no sequence under {args.dump_dir} has {args.config}, {args.base} and {args.ref} dumps")
    print(f"config {args.config} vs {args.ref}; hops from {args.base}")
    print("\n".join(report(per_seq)))


if __name__ == "__main__":
    main()
