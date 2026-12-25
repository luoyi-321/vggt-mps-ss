#!/usr/bin/env python3
"""Pick sequences for the qualitative gallery from existing result JSONs.

Prints one sequence folder per line, ready for ``dump_qualitative.py --co3d-sequence`` or
``--scene-dir``. The choice is made from the per-sequence AUC@30 of the paper runs, so it needs no
GPU. Two modes:

* ``spread`` (default): sequences at evenly spaced quantiles of shared:k6 AUC@30 (best, median,
  worst, ...). The gallery then shows typical cases, not only the best ones, and the caption can
  say so.
* ``best``: the largest shared:k6 minus shifted-set gap among sequences where shared:k6 is close to
  dense. Use it for the main-text example only.

Sequences where dense VGGT itself fails (AUC@30 below ``--min-dense``) or that have fewer than
``--min-frames`` images are left out: they say nothing about the key sets.

If no JSON covers the category (e.g. a CO3D category that was never evaluated), the script falls
back to evenly spaced folders under ``--root`` that have at least ``--min-frames`` images.

Examples::

    # three CO3D hotdog sequences from the paper runs
    python scripts/figures/pick_sequences.py --json 'results/cosa_v2/*hotdog*.json' \\
        --root co3d-main/hotdog --n 3
    # three TartanAir clips at S=48
    python scripts/figures/pick_sequences.py --json results/cosa_v2/baselines/tartanair_shared.json \\
        --root ~/public/suvan_data/tartanair_seqs --n 3
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

IMG_EXT = {".jpg", ".jpeg", ".png"}


def auc(entry: dict, cfg: str) -> Optional[float]:
    r = entry.get("configurations", {}).get(cfg)
    if not r or r.get("status", "ok") != "ok" or r.get("auc30") is None:
        return None
    return float(r["auc30"])


def shifted_name(configs: List[str], m: int) -> Optional[str]:
    pre = f"shared:k{m}+anchor@"
    names = [c for c in configs if c.startswith(pre)]
    return names[0] if names else None


def resolve(root: Path, key: str) -> Optional[Path]:
    """Folder for a JSON sequence key: root/key, root/<last part>, or a unique match below root."""
    key = key.split("@S")[0]
    for cand in (root / key, root / Path(key).name):
        if cand.is_dir():
            return cand
    hits = [p for p in root.rglob(Path(key).name) if p.is_dir()]
    return hits[0] if len(hits) == 1 else None


def n_images(seq: Path) -> int:
    d = seq / "images" if (seq / "images").is_dir() else seq
    return sum(1 for p in d.iterdir() if p.suffix.lower() in IMG_EXT)


def from_json(files: List[str], root: Path, n: int, mode: str, m: int, max_gap: float,
              min_dense: float = 0.0, min_frames: int = 0) -> List[Path]:
    rows: Dict[str, dict] = {}
    for f in files:
        data = json.loads(Path(f).read_text())
        for key, entry in data.get("sequences", {}).items():
            cfgs = list(entry.get("configurations", {}))
            sh = auc(entry, f"shared:k{m}")
            if sh is None:
                continue
            row = rows.setdefault(key, {})
            row["shared"] = sh
            for name, cfg in (("dense", "dense"), ("shifted", shifted_name(cfgs, m))):
                v = auc(entry, cfg) if cfg else None
                if v is not None:
                    row[name] = v
    low = [k for k, r in rows.items() if r.get("dense", 1.0) < min_dense]
    if low:
        print(f"# left out, dense AUC@30 < {min_dense}: {len(low)} of {len(rows)}", file=sys.stderr)
    rows = {k: r for k, r in rows.items() if k not in low}
    if min_frames:  # drop sequences whose folder is missing or too short before choosing
        short = [k for k in rows if (lambda p: p is None or n_images(p) < min_frames)(resolve(root, k))]
        if short:
            print(f"# left out, missing or < {min_frames} images: {len(short)}", file=sys.stderr)
        rows = {k: r for k, r in rows.items() if k not in short}
    if not rows:
        return []
    keys = sorted(rows, key=lambda k: rows[k]["shared"], reverse=True)
    if mode == "best":
        def score(k):
            r = rows[k]
            gap = r.get("dense", r["shared"]) - r["shared"]
            return (gap <= max_gap, r["shared"] - r.get("shifted", r["shared"]))
        keys = sorted(keys, key=score, reverse=True)[: n * 3]
    else:  # spread over the quantiles of shared AUC@30
        if len(keys) > n:
            idx = [round(i * (len(keys) - 1) / max(n - 1, 1)) for i in range(n)]
            chosen = [keys[i] for i in dict.fromkeys(idx)]
            keys = chosen + [k for k in keys if k not in chosen]  # rest: back-ups if a folder is missing
    out = []
    for k in keys:
        p = resolve(root, k)
        if p is None:
            print(f"# not found under {root}: {k}", file=sys.stderr)
            continue
        r = rows[k]
        print(f"# {p.name}: dense {r.get('dense', float('nan')):.3f} shared {r['shared']:.3f} "
              f"shifted {r.get('shifted', float('nan')):.3f}", file=sys.stderr)
        out.append(p)
        if len(out) == n:
            break
    return out


def from_folders(root: Path, n: int, min_frames: int) -> List[Path]:
    seqs = sorted(p for p in root.iterdir() if p.is_dir() and n_images(p) >= min_frames)
    if len(seqs) <= n:
        return seqs
    idx = [round(i * (len(seqs) - 1) / max(n - 1, 1)) for i in range(n)]
    return [seqs[i] for i in dict.fromkeys(idx)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", default="", help="result JSON(s); a quoted glob is expanded here")
    parser.add_argument("--root", type=Path, required=True, help="folder that holds the sequence folders")
    parser.add_argument("--n", type=int, default=3)
    parser.add_argument("--mode", choices=("spread", "best"), default="spread")
    parser.add_argument("--m", type=int, default=6, help="shared-set size whose AUC ranks the sequences")
    parser.add_argument("--max-gap", type=float, default=0.05, help="best mode: dense - shared at most this")
    parser.add_argument("--min-frames", type=int, default=72, help="minimum images in a sequence folder")
    parser.add_argument("--min-dense", type=float, default=0.5,
                        help="leave out sequences where dense VGGT has AUC@30 below this (0 = keep all)")
    args = parser.parse_args()

    root = args.root.expanduser()
    if not root.is_dir():
        raise SystemExit(f"no folder {root}")
    files = sorted({f for pat in args.json.split(",") if pat for f in glob.glob(str(Path(pat).expanduser()))})
    picked = from_json(files, root, args.n, args.mode, args.m, args.max_gap,
                                args.min_dense, args.min_frames) if files else []
    if not picked:
        print(f"# no usable JSON for {root}; taking evenly spaced folders", file=sys.stderr)
        picked = from_folders(root, args.n, args.min_frames)
    for p in picked:
        print(p)


if __name__ == "__main__":
    main()
