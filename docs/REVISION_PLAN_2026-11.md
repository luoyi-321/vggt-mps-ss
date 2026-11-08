# CoSA Revision Plan (MVA, November 2026)

Status as of 2026-11-08. Supersedes the experiment sections of `PAPER_PLAN_v2.md`.

## 1. Where we stand

### Measured results (CO3D bottle, 5 sequences, S=72, fp32, A6000)

| Config (k=3) | Time | Speedup | KV fraction | AbsRel | delta1 |
|---|---|---|---|---|---|
| dense | 126.2 s | 1.0x | 1.000 | 0.0363 | 98.56 |
| covisibility (CoSA V2) | 23.6 s | 5.3x | 0.075 | 0.0397 | 98.26 |
| uniform | 23.9 s | 5.3x | 0.084 | 0.0389 | 98.60 |
| **bridge:2** (1 similar + 2 bridges) | CPU only so far | – | ~0.07 | **0.0381** | 98.6 |
| random | 27.2 s | 4.6x | 0.107 | 0.0415 | 98.43 |

- Speedup grows with frame count: 1.14x (8), 1.76x (16), 3.33x (32), 5.23x (64), 5.3x (72).
- Peak memory is identical for every config (26.0 GB at S=72). It is dominated by
  the 24 stored aggregator layers (~19.4 GB), not attention. **Do not claim memory savings from CoSA.**
- bridge:2 vs covisibility per sequence: -0.0009, -0.0041, -0.0040, +0.0001, +0.0006
  (3/5 wins, worst loss +0.0006; paired t ~ -1.65, p ~ 0.17 -> not yet significant).
- Small graph diameter alone does not help: random (diameter 4.3) and mmr:1.0 (4.6) are worst.
  mmr:1.0 (diverse in appearance) fails; bridge (spread along the trajectory) works.

### Novelty after the literature check

Closest prior work that must be cited and discussed:

- Block-Sparse Global Attention, arXiv 2509.07120 (CVPR 2026): token-block sparsity chosen from pooled Q/K per layer.
- AVGGT, arXiv 2512.02541 (CVPR 2026): early global layers -> frame attention; K/V subsampling.
- SAF3R, arXiv 2607.03612: dynamic per-head sparsity; DINO top-K patch indices.
- FlashVGGT, arXiv 2512.01540 (CVPR 2026): compressed per-frame descriptor K/V.
- GPA-VGGT, arXiv 2610.37000; RegimeVGGT, arXiv 2606.18439 (NeurIPS 2026);
  TurboVGGT, arXiv 2605.14315 (NeurIPS 2026, trained gating).
- Diversity-aware View Partitioning, arXiv 2607.01885 (ECCV 2026): redundant views hurt VGGT.
- FastVGGT (VGGT* = drop unused intermediate layers), HTTM, LiteVGGT.

Not found, do not cite until verified: "VASC" (2610.01013), "Sparse Cross-View Attention" (EPFL).

**Candidate contribution:** a training-free, frame-level attention graph computed once from
VGGT's own DINOv2 CLS tokens that mixes *local covisibility* with *long-range viewpoint
coverage* (bridge edges), plus the finding that coverage along the trajectory, not
connectivity or appearance diversity, is what sparse VGGT needs.

## 2. Work items

### A. Code (local, then copy to server)

- [x] `bridge` and `mmr` graph types, inline specs (`bridge:2`, `mmr:0.5`).
- [x] Graph topology statistics (components, diameter, spectral gap, index distance).
- [x] Multi-sequence runs save after every sequence and resume after a crash.
- [x] **Abort when no GPU is found** (unless `--allow-cpu`). Two days were lost to a silent CPU fallback.
- [x] **Camera pose metrics** from CO3D GT (`viewpoint` R, T in `frame_annotations.jgz`):
      RRA@15/30, RTA@15/30, AUC@30 over all frame pairs.
- [x] **`--shuffle-frames SEED`**: random frame order, to test whether bridge depends on sequence order.
      Note: VGGT uses frame 0 as the world reference, so compare against dense *under the same shuffle*.
- [ ] Order-free bridge variant (bridges chosen without the frame index). Deferred until the shuffle ablation shows whether order matters.
- [x] Commit.
- [ ] Verify the PyTorch3D -> OpenCV camera conversion on real CO3D: dense RRA@30 should be > 0.9.

### B. Experiments (server, inside tmux, `python -u`)

1. GPU timing rerun of covisibility / uniform / bridge:1 / bridge:2 (last run fell back to CPU).
2. Scale up: bottle `--max-sequences 20`, graphs `covisibility,uniform,bridge:2,random`, k=3 and k=5.
3. Shuffle ablation: same as 2 with `--shuffle-frames`.
4. Pose metrics for every config above.
5. More categories if they can be downloaded (paper's original: hotdog, skateboard, tv).
6. Larger S (150 / 300) with VGGT*-style layer pruning + bf16 for memory, applied to dense and sparse alike.

### C. Optional downstream: 3DGS

- 3-5 scenes; initialise 3DGS (gsplat or InstantSplat) from dense / CoSA / bridge:2 poses + points.
- Report PSNR / SSIM / LPIPS on held-out views and total time (VGGT + 3DGS).
- Only after A and B are done.

### D. Manuscript

- Replace every number in `paper_draft/manuscript_v2.tex` (old numbers come from the flawed evaluation,
  including "5/8 sequences bit-identical").
- New related work (section 1 list), new contribution statement, honest memory section.
- Report speed and FLOP ratio (KV fraction); memory only for the system with layer pruning + bf16,
  compared against dense with the same optimisations.
- Paired statistical tests over 20+ sequences.

## 3. Server notes

- `ssh -p 23001 ubuntu@192.168.213.102`, container `suvan_2204` (Portainer host A6000), project `~/suvan/vggt-cosa`.
- The container loses the GPU (`Failed to initialize NVML: Unknown Error`) after host `systemctl daemon-reload`.
  Fix for now: restart the container. Permanent fix (host admin): `"exec-opts": ["native.cgroupdriver=cgroupfs"]`
  in `/etc/docker/daemon.json`.
- Copy changed files with `COPYFILE_DISABLE=1 tar cf - <files> | ssh -p 23001 ubuntu@192.168.213.102 "cd ~/suvan/vggt-cosa && tar xf -"`.
