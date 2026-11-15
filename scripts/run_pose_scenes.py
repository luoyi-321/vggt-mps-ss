#!/usr/bin/env python3
"""Camera-pose ablation of frame graphs on scene datasets (TUM, 7-Scenes, TartanAir, RE10K).

Each sequence is a folder with ``images/`` and ``poses.json`` (a list of
``{"frame": "frame_0000.jpg", "R": 3x3, "t": 3, ...}``).  These datasets have no
CO3D-style GT depth, so only pose metrics (RRA/RTA@15/30, AUC@30) are reported.

The pose file's convention (world-to-camera or camera-to-world, OpenCV or
OpenGL or NED axes) is not documented, so ``--pose-convention auto`` runs dense VGGT on
the first sequence, scores every reading and keeps the best one for the whole
dataset.  The scores are stored in the JSON so the choice can be checked.

Output has the same ``sequences -> configurations`` layout as
``run_ablations.py --multi-sequence``, so ``scripts/paired_stats.py`` works on it.
Finished sequences are skipped when the same ``--output`` is reused.

Example::

    python -u scripts/run_pose_scenes.py --dataset-dir ~/public/suvan_data/tum_seqs \\
        --name tum --max-sequences 20 \\
        --mask-types uniform,uniform+anchor,uniform+anchor@mid,covisibility,covisibility+anchor,random \\
        --output results/cosa_v2/scenes/tum.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for extra in (PROJECT_ROOT / "src", PROJECT_ROOT / "scripts", PROJECT_ROOT / "repo" / "vggt"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

CONVENTIONS = ("w2c", "c2w", "w2c_gl", "c2w_gl", "w2c_ned", "c2w_ned")
GL_FLIP = np.diag([1.0, -1.0, -1.0])
# TartanAir NED camera axes (x forward, y right, z down) -> OpenCV (x right, y down, z forward).
NED_TO_CV = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
CAMERA_AXES = {"": np.eye(3), "_gl": GL_FLIP, "_ned": NED_TO_CV}
MIN_DENSE_AUC30 = 0.3


def find_sequences(dataset_dir: Path) -> List[Path]:
    """Sequence folders (``images/`` + ``poses.json``), interleaved across top-level groups.

    TartanAir-style layouts (``env/trajectory``) would otherwise fill the first
    N slots from one environment; round-robin over groups spreads them out.
    """
    dataset_dir = Path(dataset_dir)
    found = sorted(p.parent for p in dataset_dir.rglob("poses.json") if (p.parent / "images").is_dir())
    groups: Dict[str, List[Path]] = {}
    for seq in found:
        rel = seq.relative_to(dataset_dir).parts
        groups.setdefault(rel[0] if len(rel) > 1 else "", []).append(seq)
    ordered = []
    for i in range(max((len(v) for v in groups.values()), default=0)):
        for key in sorted(groups):
            if i < len(groups[key]):
                ordered.append(groups[key][i])
    return ordered


def load_extrinsics(sequence_dir: Path, image_names: List[str], convention: str) -> Optional[np.ndarray]:
    """OpenCV world-to-camera ``[S, 3, 4]`` for ``image_names`` under a pose convention."""
    if convention not in CONVENTIONS:
        raise ValueError(f"unknown pose convention {convention!r}; expected one of {CONVENTIONS}")
    entries = {e["frame"]: e for e in json.loads((Path(sequence_dir) / "poses.json").read_text())}
    out = []
    for name in image_names:
        entry = entries.get(name)
        if entry is None:
            return None
        rotation = np.asarray(entry["R"], dtype=np.float64)
        translation = np.asarray(entry["t"], dtype=np.float64).reshape(3)
        if convention.startswith("c2w"):
            rotation, translation = rotation.T, -rotation.T @ translation
        axes = CAMERA_AXES[convention[3:]]
        rotation, translation = axes @ rotation, axes @ translation
        out.append(np.hstack([rotation, translation[:, None]]))
    return np.stack(out)


def choose_convention(model, sequence_dir: Path, max_images: int) -> Dict[str, Any]:
    """Score every convention with dense VGGT on one sequence and pick the best AUC@30."""
    from evaluate_vggt import evaluate, find_images
    from run_ablations import compute_pose_metrics

    image_dir = sequence_dir / "images"
    names = [p.name for p in find_images(image_dir, max_images)]
    m = evaluate(image_dir, mode="dense", max_images=max_images, model=model)
    scores = {}
    for convention in CONVENTIONS:
        gt = load_extrinsics(sequence_dir, names, convention)
        metrics = compute_pose_metrics(m.raw_pose_enc, gt) if gt is not None else {}
        scores[convention] = {k: metrics.get(k, -1.0) for k in ("rra30", "rta30", "auc30")}
    best = max(scores, key=lambda c: scores[c]["auc30"])
    if scores[best]["auc30"] < MIN_DENSE_AUC30:
        raise SystemExit(
            f"❌ Dense VGGT reaches only AUC30 {100 * scores[best]['auc30']:.1f} under every pose "
            f"convention on {sequence_dir}; poses.json is in an unknown format. Not running."
        )
    for convention, s in scores.items():
        mark = "  <- chosen" if convention == best else ""
        print(f"  {convention:7s} RRA30 {100 * s['rra30']:5.1f} RTA30 {100 * s['rta30']:5.1f} "
              f"AUC30 {100 * s['auc30']:5.1f}{mark}")
    return {"chosen": best, "scores": scores, "sequence": sequence_dir.name}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--name", type=str, default=None, help="dataset label stored in the JSON")
    parser.add_argument("--max-sequences", type=int, default=20)
    parser.add_argument("--num-views", type=int, default=0, help="frames per sequence (0 = all)")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--mask-types", type=str,
                        default="uniform,uniform+anchor,uniform+anchor@mid,covisibility,covisibility+anchor,random")
    parser.add_argument("--pose-convention", choices=("auto",) + CONVENTIONS, default="auto")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--dump-dir", type=Path, default=None,
                        help="save per-frame cameras and frame masks (.npz) for scripts/pose_error_by_hop.py")
    args = parser.parse_args()

    from evaluate_vggt import clear_memory, find_images, get_device, load_model
    from run_ablations import _run_graph_config, _write_multi_sequence
    from vggt_mps.cosa_baselines import normalize_graph_spec

    device = get_device()
    if device.type == "cpu" and not args.allow_cpu:
        print("❌ No GPU available. Refusing to run on CPU (use --allow-cpu to override).")
        sys.exit(2)

    sequences = find_sequences(args.dataset_dir.expanduser())
    if args.max_sequences > 0:
        sequences = sequences[: args.max_sequences]
    if not sequences:
        print(f"❌ No sequences with images/ and poses.json under {args.dataset_dir}")
        sys.exit(1)
    max_images = args.num_views if args.num_views > 0 else 10_000
    configs = [("dense", None)] + [
        (m.strip(), normalize_graph_spec(m.strip())) for m in args.mask_types.split(",") if m.strip()
    ]

    previous: Dict[str, Any] = {}
    if args.output.exists():
        previous = json.loads(args.output.read_text())
    done = previous.get("sequences", {})
    meta = {"dataset": args.name or args.dataset_dir.name, "k_nearest": args.k,
            "mask_types": [c for c, _ in configs[1:]]}

    model = load_model(device, mode="dense")
    convention = previous.get("pose_convention")
    if args.pose_convention != "auto":
        convention = {"chosen": args.pose_convention, "scores": None}
    if convention is None:
        print(f"\nChoosing pose convention on {sequences[0].name} (dense VGGT):")
        convention = choose_convention(model, sequences[0], max_images)
    meta["pose_convention"] = convention

    def save():
        aggregated = _write_multi_sequence(done, None)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({**meta, **aggregated}, indent=2))

    for index, seq in enumerate(sequences, 1):
        key = str(seq.relative_to(args.dataset_dir.expanduser()))
        if key in done:
            print(f"[{index}/{len(sequences)}] {key}: done, skipping")
            continue
        image_dir = seq / "images"
        names = [p.name for p in find_images(image_dir, max_images)]
        gt = load_extrinsics(seq, names, convention["chosen"])
        if gt is None:
            print(f"[{index}/{len(sequences)}] {key}: frames missing from poses.json, skipping")
            continue
        print(f"\n[{index}/{len(sequences)}] {key} ({len(names)} frames)")
        result = {"n_images": len(names), "configurations": {}}
        for label, graph in configs:
            print(f"--- {label} ---")
            dump = args.dump_dir / key / f"{label.replace('/', '_')}.npz" if args.dump_dir else None
            result["configurations"][label] = _run_graph_config(
                model, image_dir, max_images, graph, args.k, args.runs, None, gt, dump_path=dump
            )
        done[key] = result
        save()
        clear_memory()

    save()
    print(f"\n📄 Saved {len(done)} sequences to {args.output}")
    print(f"Summary: python scripts/paired_stats.py {args.output} "
          f"--pairs uniform+anchor/uniform,uniform+anchor/uniform+anchor@mid")


if __name__ == "__main__":
    main()
