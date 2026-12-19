#!/usr/bin/env python3
"""Pose accuracy, time and peak memory of key-set rules at many frames (S = 8 ... 1000).

This experiment answers two reviewer questions:
  1. Does the ranking (shared + frame 0 > per-query; evenly spaced ~ DPP; frame 0 essential)
     still hold at the sequence lengths that recent work uses (500-2000 frames)?
  2. How do run time and speedup grow with S? This feeds the scaling figure.

Two changes against the paper's float32 tables make 500 frames fit on one 48 GB GPU (~40 GB;
1000 frames need ~75 GB and do not fit):
  * ``--dtype bf16`` (default) runs the forward under bfloat16 autocast, as VGGT's own demo does.
  * The aggregator keeps only the layers the heads read (4, 11, 17, 23). Stock VGGT stores all
    24 layers, about 135 GB at S=500 in float32. The point and track heads are switched off. The
    outputs (camera, depth) are the same; ``--self-test`` checks this.
Report these runs as a separate table, and do not mix them with the float32 numbers.

The output JSON has the ``sequences -> configurations`` layout. Every (sequence, S) pair is one
entry named ``<seq>@S<S>``, where ``<seq>`` is the clip path under ``--dataset-dir`` (e.g.
``office2/Easy__P003``), so ``scripts/paired_stats.py`` and
``scripts/figures/plot_paired_deltas.py`` work on it unchanged. Finished entries are skipped
when the same --output is reused.

Examples::

    # long-sequence accuracy (clips from prepare_long_clips.py)
    python -u scripts/run_long_sequences.py --dataset-dir ~/public/suvan_data/tum_long500 \\
        --name tum --frames 200,500 --max-sequences 5 --pose-convention c2w \\
        --output results/long/tum.json

    # timing-only scaling curve in float32, comparable to the paper tables
    python -u scripts/run_long_sequences.py --dataset-dir ~/public/suvan_data/tum_long500 \\
        --name tum --frames 8,16,24,32,48,72,96,128 --max-sequences 2 --dtype fp32 \\
        --configs dense,uniform+anchor,shared:k6,blaze:k6 --output results/long/scaling_fp32.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import MethodType
from typing import Any, Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for extra in (PROJECT_ROOT / "src", PROJECT_ROOT / "scripts", PROJECT_ROOT / "repo" / "vggt"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

DEFAULT_CONFIGS = ("dense,uniform+anchor,shared:k6,shared:k16,shared:k32,"
                   "shared:k16+anchor@half,blaze:k16,blaze:k16+anchor@mid")
HEAD_LAYERS = (4, 11, 17, 23)


# --------------------------------------------------------------------------- memory-light VGGT
def install_light_aggregator(model, keep=HEAD_LAYERS) -> None:
    """Make the aggregator return only the layers the camera and depth heads read.

    A copy of ``Aggregator.forward`` in repo/vggt that stores ``None`` for every other layer.
    Install it before any sparse controller: the controllers wrap ``aggregator.forward``
    and restore whatever was installed before them.
    """
    import torch
    from vggt.models.aggregator import slice_expand_and_flatten

    keep = set(keep)

    def light_forward(self, images):
        B, S, C_in, H, W = images.shape
        images = (images - self._resnet_mean) / self._resnet_std
        images = images.view(B * S, C_in, H, W)
        patch_tokens = self.patch_embed(images)
        if isinstance(patch_tokens, dict):
            patch_tokens = patch_tokens["x_norm_patchtokens"]
        _, P, C = patch_tokens.shape
        camera_token = slice_expand_and_flatten(self.camera_token, B, S)
        register_token = slice_expand_and_flatten(self.register_token, B, S)
        tokens = torch.cat([camera_token, register_token, patch_tokens], dim=1)
        pos = None
        if self.rope is not None:
            pos = self.position_getter(B * S, H // self.patch_size, W // self.patch_size, device=images.device)
        if self.patch_start_idx > 0:
            pos = pos + 1
            pos_special = torch.zeros(B * S, self.patch_start_idx, 2).to(images.device).to(pos.dtype)
            pos = torch.cat([pos_special, pos], dim=1)
        _, P, C = tokens.shape
        frame_idx = global_idx = 0
        output_list: List[Any] = []
        for _ in range(self.aa_block_num):
            for attn_type in self.aa_order:
                if attn_type == "frame":
                    tokens, frame_idx, frame_inter = self._process_frame_attention(
                        tokens, B, S, P, C, frame_idx, pos=pos)
                elif attn_type == "global":
                    tokens, global_idx, global_inter = self._process_global_attention(
                        tokens, B, S, P, C, global_idx, pos=pos)
                else:
                    raise ValueError(f"Unknown attention type: {attn_type}")
            for i in range(len(frame_inter)):
                if len(output_list) in keep:
                    output_list.append(torch.cat([frame_inter[i], global_inter[i]], dim=-1))
                else:
                    output_list.append(None)
            del frame_inter, global_inter
        return output_list, self.patch_start_idx

    model.aggregator.forward = MethodType(light_forward, model.aggregator)
    model.point_head = None
    model.track_head = None


def self_test(model, images, autocast_ctx) -> None:
    """Stock vs. memory-light forward on a few frames: cameras and depth must match."""
    import copy

    import torch

    stock = copy.deepcopy(model)
    with torch.no_grad(), autocast_ctx():
        a = stock(images)
        install_light_aggregator(model)
        b = model(images)
    dp = (a["pose_enc"] - b["pose_enc"]).abs().max().item()
    dd = (a["depth"] - b["depth"]).abs().max().item()
    print(f"self-test: max |Δpose_enc| {dp:.2e}, max |Δdepth| {dd:.2e}")
    if dp > 1e-4 or dd > 1e-3:
        raise SystemExit("memory-light aggregator changes the output; do not use it")
    del stock


# --------------------------------------------------------------------------- run
def resolve_spec(spec: str, S: int) -> str:
    if spec.endswith("+anchor@half"):
        base = spec[: -len("+anchor@half")]
        m = int(base.split(":k")[1])
        return f"{base}+anchor@{S // (2 * m)}"
    return spec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--name", default=None)
    parser.add_argument("--frames", default="200,500", help="comma list of S")
    parser.add_argument("--configs", default=DEFAULT_CONFIGS,
                        help="'+anchor@half' = shared set shifted by half a spacing")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--max-sequences", type=int, default=5)
    parser.add_argument("--dense-max-frames", type=int, default=1000, help="skip dense above this S")
    parser.add_argument("--perquery-max-frames", type=int, default=1000, help="skip per-query graphs above this S")
    parser.add_argument("--pose-convention", default="auto",
                        help="w2c|c2w|w2c_gl|c2w_gl|w2c_ned|c2w_ned|auto (auto = run_pose_scenes choice)")
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--keep-all-layers", action="store_true", help="stock aggregator (needs far more memory)")
    parser.add_argument("--self-test", action="store_true", help="check the memory-light aggregator first")
    parser.add_argument("--timing-only", action="store_true", help="skip pose metrics (no GT needed)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import contextlib

    import torch
    from evaluate_vggt import clear_memory, find_images, get_device, load_model
    from run_ablations import compute_pose_metrics
    from run_pose_scenes import choose_convention, find_sequences, load_extrinsics
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt_mps.cosa_baselines import last_graph_statistics, make_vggt_frame_graph_sparse
    from vggt_mps.cosa_v2 import remove_vggt_cosa_v2

    device = get_device()
    if device.type != "cuda":
        raise SystemExit("needs a CUDA GPU")
    dtype = torch.bfloat16 if args.dtype == "bf16" else None

    def autocast_ctx():
        if dtype is None:
            return contextlib.nullcontext()
        return torch.autocast("cuda", dtype=dtype)

    frame_counts = [int(s) for s in args.frames.split(",")]
    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    sequences = find_sequences(args.dataset_dir.expanduser())[: args.max_sequences or None]
    if not sequences:
        raise SystemExit(f"no sequences under {args.dataset_dir}")

    model = load_model(device, mode="dense")
    if args.self_test:
        names = [p.name for p in find_images(sequences[0] / "images", 10_000)]
        idx = np.linspace(0, len(names) - 1, 8).round().astype(int)
        imgs = load_and_preprocess_images([str(sequences[0] / "images" / names[i]) for i in idx]).to(device)
        self_test(model, imgs, autocast_ctx)
    elif not args.keep_all_layers:
        install_light_aggregator(model)

    previous = json.loads(args.output.read_text()) if args.output.exists() else {}
    done: Dict[str, Any] = previous.get("sequences", {})
    meta = {"dataset": args.name or args.dataset_dir.name, "dtype": args.dtype,
            "light_aggregator": not args.keep_all_layers, "configs": configs,
            "frames": frame_counts, "gpu": torch.cuda.get_device_name(0)}
    convention = previous.get("pose_convention")
    if not args.timing_only:
        if args.pose_convention != "auto":
            convention = {"chosen": args.pose_convention, "scores": None}
        elif convention is None:
            convention = choose_convention(model, sequences[0], 48)
    meta["pose_convention"] = convention

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({**meta, "sequences": done}, indent=2))

    warmed = False
    root = args.dataset_dir.expanduser()
    for seq in sequences:
        all_names = [p.name for p in find_images(seq / "images", 100_000)]
        rel = seq.relative_to(root).as_posix()  # env/trajectory: basenames repeat across environments
        for S in frame_counts:
            key = f"{rel}@S{S}"
            legacy = f"{seq.name}@S{S}"
            if key not in done and legacy != key and legacy in done:
                # older runs keyed by basename only; the first sequence (in find order) with that
                # basename is the one that produced the entry, so it claims it
                done[key] = done.pop(legacy)
                print(f"{legacy} -> {key} (renamed)")
                save()
            if key in done:
                print(f"{key}: done, skipping")
                continue
            if len(all_names) < S:
                print(f"{key}: only {len(all_names)} frames, skipping")
                continue
            idx = np.linspace(0, len(all_names) - 1, S).round().astype(int)
            names = [all_names[i] for i in idx]
            gt = None if args.timing_only else load_extrinsics(seq, names, convention["chosen"])
            images = load_and_preprocess_images([str(seq / "images" / n) for n in names]).to(device)
            if not warmed:  # one small warm-up for CUDA init and kernel autotuning
                with torch.no_grad(), autocast_ctx():
                    model(images[:8])
                warmed = True
            entry = {"n_images": S, "configurations": {}}
            print(f"\n== {key} ==")
            for raw in configs:
                spec = resolve_spec(raw, S)
                if raw == "dense" and S > args.dense_max_frames:
                    entry["configurations"][raw] = {"status": "skipped"}
                    continue
                if raw.split(":")[0].split("+")[0] in ("uniform", "covisibility", "random", "temporal", "bridge") \
                        and S > args.perquery_max_frames:
                    entry["configurations"][raw] = {"status": "skipped"}
                    continue
                remove_vggt_cosa_v2(model)
                if raw != "dense":
                    make_vggt_frame_graph_sparse(model, graph=spec, k_nearest=args.k, seed=0)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                try:
                    with torch.no_grad(), autocast_ctx():
                        pred = model(images)
                    torch.cuda.synchronize()
                except torch.cuda.OutOfMemoryError:
                    print(f"  {raw}: OOM")
                    entry["configurations"][raw] = {"status": "oom"}
                    remove_vggt_cosa_v2(model)
                    clear_memory()
                    continue
                elapsed = (time.perf_counter() - t0) * 1000
                stats = last_graph_statistics(model) if raw != "dense" else None
                result = {
                    "status": "ok", "spec": spec, "time_ms": elapsed,
                    "memory_mb": torch.cuda.max_memory_allocated() / 2**20,
                    "kv_fraction": (stats or {}).get("kv_fraction", 1.0),
                }
                if gt is not None:
                    result.update(compute_pose_metrics(pred["pose_enc"].float().cpu().numpy(), gt))
                line = f"  {raw:24s} {elapsed / 1000:8.1f} s  mem {result['memory_mb'] / 1024:5.1f} GB" \
                       f"  rho {result['kv_fraction']:.3f}"
                if "auc30" in result:
                    line += f"  AUC30 {100 * result['auc30']:5.1f}"
                print(line)
                entry["configurations"][raw] = result
                del pred
                remove_vggt_cosa_v2(model)
                clear_memory()
            done[key] = entry
            save()
            del images
            clear_memory()
    save()
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
