#!/usr/bin/env python3
"""Make long scene clips (e.g. 1000 frames) in the ``images/ + poses.json`` layout of run_pose_scenes.py.

The S=48 clips of the paper were made by evenly spacing S frames over the whole recording.
This script does the same for a larger S, so run_long_sequences.py can subsample 200/500/1000
frames from one clip. Images are symlinked, not copied.

Raw layouts it reads:

* ``tum``       -- <root>/<sequence>/rgb.txt + groundtruth.txt (timestamp tx ty tz qx qy qz qw,
                   camera-to-world). RGB frames are matched to a GT pose within 0.02 s, as in
                   the paper.
* ``7scenes``   -- <root>/<scene>/seq-XX/frame-NNNNNN.color.png + frame-NNNNNN.pose.txt
                   (4x4 camera-to-world).
* ``tartanair`` -- any folder with image_left/ and pose_left.txt (tx ty tz qx qy qz qw,
                   camera-to-world, NED axes).

poses.json stores the raw camera-to-world R, t. Run with ``--pose-convention c2w`` (TUM and
7-Scenes) or ``c2w_ned`` (TartanAir), or ``auto``. Check the result against
``pose_convention.chosen`` in the S=48 JSONs. If they differ, use the S=48 choice and tell the
paper authors.

Example::

    python scripts/prepare_long_clips.py --dataset tum --root ~/public/suvan_data/tum_raw \\
        --num-frames 1000 --out ~/public/suvan_data/tum_long1000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np


def quat_to_R(qx, qy, qz, qw) -> np.ndarray:
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def read_table(path: Path) -> List[List[str]]:
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            rows.append(line.split())
    return rows


def tum_frames(seq: Path, max_dt: float = 0.02) -> List[Tuple[Path, np.ndarray, np.ndarray]]:
    rgb = [(float(r[0]), seq / r[1]) for r in read_table(seq / "rgb.txt")]
    gt = np.array([[float(v) for v in r[:8]] for r in read_table(seq / "groundtruth.txt")])
    out = []
    for ts, path in rgb:
        i = int(np.argmin(np.abs(gt[:, 0] - ts)))
        if abs(gt[i, 0] - ts) <= max_dt:
            tx, ty, tz, qx, qy, qz, qw = gt[i, 1:8]
            out.append((path, quat_to_R(qx, qy, qz, qw), np.array([tx, ty, tz])))
    return out


def sevenscenes_frames(seq: Path):
    out = []
    for img in sorted(seq.glob("frame-*.color.png")):
        pose = img.with_name(img.name.replace(".color.png", ".pose.txt"))
        if not pose.exists():
            continue
        T = np.loadtxt(pose)
        if not np.all(np.isfinite(T)):
            continue
        out.append((img, T[:3, :3], T[:3, 3]))
    return out


def tartanair_frames(seq: Path):
    imgs = sorted((seq / "image_left").glob("*.png"))
    poses = np.loadtxt(seq / "pose_left.txt")
    n = min(len(imgs), len(poses))
    return [(imgs[i], quat_to_R(*poses[i, 3:7]), poses[i, :3]) for i in range(n)]


def find_sequences(dataset: str, root: Path) -> List[Path]:
    if dataset == "tum":
        return sorted(p.parent for p in root.rglob("groundtruth.txt") if (p.parent / "rgb.txt").exists())
    if dataset == "7scenes":
        return sorted({p.parent for p in root.rglob("frame-*.pose.txt")})
    return sorted(p.parent for p in root.rglob("pose_left.txt") if (p.parent / "image_left").is_dir())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=("tum", "7scenes", "tartanair"), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--num-frames", type=int, default=1000)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-sequences", type=int, default=0)
    parser.add_argument("--allow-shorter", action="store_true",
                        help="keep sequences with fewer frames (all of them are used)")
    args = parser.parse_args()

    reader = {"tum": tum_frames, "7scenes": sevenscenes_frames, "tartanair": tartanair_frames}[args.dataset]
    root = args.root.expanduser()
    made, skipped = 0, []
    for seq in find_sequences(args.dataset, root):
        frames = reader(seq)
        if len(frames) < args.num_frames and not args.allow_shorter:
            skipped.append((str(seq.relative_to(root)), len(frames)))
            continue
        n = min(args.num_frames, len(frames))
        idx = np.unique(np.linspace(0, len(frames) - 1, n).round().astype(int))
        parts = seq.relative_to(root).parts
        # <out>/<environment>/<rest>: run_pose_scenes.find_sequences interleaves environments
        name = parts[0] if len(parts) == 1 else f"{parts[0]}/{'__'.join(parts[1:])}"
        dst = args.out.expanduser() / name
        (dst / "images").mkdir(parents=True, exist_ok=True)
        entries = []
        for k, i in enumerate(idx):
            path, R, t = frames[i]
            fname = f"frame_{k:04d}{path.suffix}"
            link = dst / "images" / fname
            if not link.exists():
                link.symlink_to(path.resolve())
            entries.append({"frame": fname, "R": R.tolist(), "t": t.tolist(), "source": path.name})
        (dst / "poses.json").write_text(json.dumps(entries))
        made += 1
        print(f"{name}: {len(idx)} of {len(frames)} frames")
        if args.max_sequences and made >= args.max_sequences:
            break
    print(f"\n{made} clips written to {args.out}")
    if skipped:
        print(f"{len(skipped)} sequences shorter than {args.num_frames} frames skipped:")
        for s, n in skipped:
            print(f"  {s}: {n}")


if __name__ == "__main__":
    main()
