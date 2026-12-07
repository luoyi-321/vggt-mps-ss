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

### 20-sequence result (bottle, S=72, k=3, GPU) - pose collapses under every sparse graph

n=19 sequences with pose GT. Paired sign-flip permutation tests.

| Config | Time | KV | AbsRel | RRA@30 | RTA@30 | AUC@30 |
|---|---|---|---|---|---|---|
| dense | 141.2 s | 1.000 | 0.0216 | 100.0 | 96.9 | 84.8 |
| uniform | 24.5 s | 0.073 | 0.0257 | 46.5 | 50.8 | 14.8 |
| bridge:2 | 24.5 s | 0.068 | 0.0265 | 40.3 | 42.9 | 10.6 |
| random | 29.2 s | 0.104 | 0.0267 | 62.2 | 62.2 | 19.2 |
| covisibility | 25.1 s | 0.073 | 0.0268 | 34.7 | 28.7 | 4.6 |
| bridge:1 | 25.0 s | 0.073 | 0.0268 | 39.0 | 37.1 | 8.1 |

- Dense AUC@30 84.8 matches the VGGT paper range, so the pose metric is validated.
- Depth: graph choice does not matter (all within 0.001, p > 0.1 vs covisibility); all are ~0.005 worse than dense.
- Pose: every sparse graph collapses (AUC@30 5-19 vs 85). Covisibility is the *worst*; every
  alternative beats it on 16-19/19 sequences (p < 0.001). Long-range edges help pose.
- Hypothesis: VGGT expresses all cameras in frame 0's coordinates, but in a k=3 graph most frames
  never attend to frame 0. Test: `+anchor` (every frame <-> frame 0, ~2/S extra KV).
- **Anchor result (20 seq, runs=1):** AUC@30 vs dense: uniform+anchor -8.9, bridge:2+anchor -10.4,
  covisibility+anchor -20.9, random -63.0.
  Paired vs no anchor (n=19): AUC@30 +60.9 (uniform), +63.5 (bridge:2), +58.5 (covisibility), all 19/19,
  p < 0.001; depth unchanged (p > 0.7). uniform+anchor vs random (similar KV ~0.10): AUC@30 +53.9, 20/20.
  uniform+anchor reaches RRA@30 97.3 / RTA@30 90.7 / AUC@30 72.3 (dense 99.0 / 94.3 / 81.2) at 5.1x speed.
- **Hub-position control (20 seq):** same KV, hub at frame S/2 instead of reference frame 0.

  | Graph (uniform base) | RRA@30 | RTA@30 | AUC@30 |
  |---|---|---|---|
  | no hub | 46.5 | 50.8 | 14.8 |
  | hub @ mid frame | 86.5 | 79.9 | 45.0 |
  | hub @ reference frame 0 | 97.3 | 90.7 | 72.3 |
  | dense | 99.0 | 94.3 | 81.2 |

  @0 vs @mid: AUC@30 +27.3 (uniform, 20/20) and +27.8 (bridge:2, 19/20), p < 0.001; depth unchanged.
  **Both effects are real:** a hub (2-hop connectivity) gives ~+30 AUC@30, and placing it on VGGT's
  reference frame gives another ~+27. Candidate main contribution: reference-anchored sparse attention.
- **Shuffle control (`--shuffle-frames 0`, 20 seq):** frame 0 and the @mid hub are now both random orbit
  frames, so @0 vs @mid isolates the reference role. dense 82.0 / uniform 10.6 / uniform+anchor@mid 48.5 /
  uniform+anchor 63.1 AUC@30. @0 vs @mid: +14.6 (17/20, p < 0.001). Anchor vs none: +52.5 (20/20) and
  AbsRel -0.0017 (p = 0.013). The reference effect holds without temporal order; the ordered +27 also
  included hub placement (S/2 is the far side of the orbit), so +15 is the cleaner estimate.
- **Shuffle control (20 seq, `--shuffle-frames 0`, verified: per-sequence uniform AbsRel differs from the
  unshuffled run on 20/20).** Frame 0 is now a random frame of the orbit and the index-based graphs lose
  temporal locality.

  | Graph (shuffled) | AbsRel | RRA@30 | RTA@30 | AUC@30 |
  |---|---|---|---|---|
  | uniform | 0.0257 | 37.7 | 40.3 | 10.6 |
  | uniform+anchor@mid | 0.0258 | 85.2 | 79.7 | 48.5 |
  | uniform+anchor (@0) | 0.0240 | 93.9 | 87.7 | 63.1 |
  | dense | 0.0216 | 98.8 | 94.6 | 82.0 |

  anchor vs no anchor: AUC@30 +52.5 (20/20, p < 0.001), AbsRel -0.0017 (13/20, p = 0.013).
  @0 vs @mid: AUC@30 +14.6 (17/20, p < 0.001). The reference-frame effect survives shuffling, so it is
  VGGT's coordinate frame, not the first frame in time. The gap to dense grows (-18.9 vs -8.9 ordered):
  the index-based base graph helps only when the input is ordered. Next: order-free base
  (`covisibility+anchor`) under shuffle.
- **Base graph under shuffle (20 seq, all with anchor @0, KV 0.096-0.100):**

  | Graph (shuffled) | AbsRel | RRA@30 | RTA@30 | AUC@30 |
  |---|---|---|---|---|
  | covisibility+anchor (k similar) | 0.0296 | 90.5 | 86.7 | 56.1 |
  | uniform+anchor (k spread) | **0.0240** | 93.9 | 87.7 | 63.1 |
  | bridge:2+anchor (1 similar + 2 spread) | 0.0252 | **95.7** | **89.3** | **67.9** |
  | dense | 0.0216 | 98.8 | 94.6 | 82.0 |

  covisibility+anchor vs uniform+anchor: AbsRel +0.0056 (1/20), AUC@30 -7.1 (4/20), both p < 0.001.
  bridge:2+anchor vs uniform+anchor: AUC@30 +4.8 (13/20, p = 0.001), AbsRel +0.0012 (5/20, p = 0.014).
  **Choosing all neighbours by appearance similarity is harmful even when it is the only order-free
  rule.** One similar neighbour plus spread neighbours gives the best pose; all-spread gives the best depth.
  Consequence for the paper: "covisibility top-k" can no longer be the core of the method; the
  contribution is the reference anchor plus diverse (non-redundant) neighbours.
- Earlier 5-sequence claim "bridge:2 beats covisibility on depth" did not hold at n=19 (-0.0003, p=0.55).

### Scene datasets (pose only, k=3, 48 frames; RE10K 24 frames)

AUC@30 (paired permutation tests, all p <= 0.004 except where noted):

| Dataset (n) | dense | uniform | uniform+anchor@mid | **uniform+anchor** | covisibility | covisibility+anchor | random |
|---|---|---|---|---|---|---|---|
| TUM (9) | 90.8 | 10.4 | 25.3 | **62.9** | 6.0 | 44.3 | 15.2 |
| 7-Scenes (20) | 82.1 | 17.0 | 42.2 | **67.7** | 6.4 | 56.4 | 17.8 |
| RE10K (20) | 72.2 | 49.4 | 56.9 | **66.2** | 24.1 | 57.2 | 39.3 |
| TartanAir (20) | 69.1 | 12.9 | 24.0 | **36.3** | 6.6 | 18.7 | 10.0 |
| CO3D bottle (20, S=72) | 81.2 | 14.8 | 45.0 | **72.3** | 4.6 | 60.3 | 18.4 |

- Anchor @0 beats @mid on every dataset: TUM 9/9, 7-Scenes 20/20, RE10K 15/20 (p = 0.001), TartanAir 17/20, bottle 20/20.
- TartanAir (rerun with NED support): same ordering, but the largest gap to dense (36.3 vs 69.1).
- Pose conventions (dense AUC@30, chosen vs best alternative): TUM w2c 94.4 vs 1.3, 7-Scenes w2c 88.9 vs 3.1,
  RE10K w2c 86.8 vs 61.2, TartanAir w2c_ned 64.0 vs 1.1 (first run lacked NED and was discarded).
- Speed: 3.4x at S=48 (41.8 s -> 12.4 s); 1.7x at S=24 (RE10K). Gap to dense is largest on TUM (-28).

### Excess pose error by graph hop (2026-11-16, TartanAir n=20, TUM n=9, S=48, k=3)

`scripts/pose_error_by_hop.py`, excess = err(uniform+anchor) - err(dense) per pair, hops from `uniform`.

| | TartanAir | TUM |
|---|---|---|
| excess, pairs linked in uniform (1 hop) | +14.4 [10.0, 18.9] | +14.7 [3.9, 29.7] |
| excess, pairs not linked | +22.0 [17.0, 27.8] | +17.5 [8.2, 30.2] |
| direct K/V edge minus none | -8.1 deg, p<0.001 | -4.8 deg, p=0.004 |
| unlinked pairs with short gap (<=9 frames) | +25.2 | +20.3 |

- **`uniform` is disconnected.** Offsets floor(jS/(k+1)) are multiples of S/4, so the graph splits into S/4
  components of 4 frames (12 at S=48, 18 at S=72). Pairs are either 1 hop or unreachable, so no hop
  gradient can be measured. Part of the pose collapse of plain `uniform` is this disconnection. The
  anchor-role claim still stands: `@mid` is connected too and is 15-27 AUC@30 worse than `@0`. `random`
  (connected with high probability) also collapses. The paper must state the components for every graph.
- Directly linked pairs already lose ~14 deg. The error is not only propagation over hops, so local
  geometry matters (by the pre-registered rule, the oracle step is worth trying).
- Temporally adjacent frames that are not linked are the worst pairs: `uniform` links only far frames.
Follow-up with connected base graphs (same sequences, AUC@30; KV fraction in brackets):

| | TartanAir | TUM |
|---|---|---|
| uniform+anchor (0.122) | 36.3 | 62.9 |
| random+anchor (0.180) | 38.5 (+2.1, 11/20, p=0.20) | 65.6 (+2.8, 7/9, p=0.09) |
| temporal+anchor (0.141) | 18.5 (-17.8, 3/20, p<0.001) | 46.4 (-16.5, 2/9, p=0.03) |
| anchor gain on random / temporal | +28.5 / +12.7 | +50.5 / +42.0 |
| excess per extra hop (random base, gap+rot controlled) | +2.4 deg [1.7, 3.1], 19/20 | +1.1 deg [0.5, 1.7], 8/9 |
| excess at 1 hop | +16.2 deg | +11.8 deg |

- Once the anchor is present, the disconnected `uniform` base costs little: a connected random graph
  with 48% more K/V gains only ~2-3 AUC (not significant).
- Propagation over hops is real but small (+1-2.4 deg per hop); most of the excess is already there at
  1 hop. Coordinate propagation is not the main remaining cause.
- Local neighbours hurt: `temporal+anchor` has more K/V than `uniform+anchor` but is 17 AUC worse on both
  datasets. With covisibility being worst too, long-range spread matters more than local overlap. This
  lowers the prior for the triplet/co-observation oracle, which tends to pick local clusters.

### Baselines on the same protocol (2026-11-18, scene datasets, pose AUC@30)

BlazeVGGT is our re-implementation (shared K/V set chosen per global block by greedy DPP on camera
tokens). FastVGGT is the authors' code; its runs are bf16 and are compared with the bf16 dense of the
same file (dense in brackets). KV for FastVGGT is not meaningful (it merges tokens, not frames). Wall
clock is only comparable inside one file (fp32 runs: dense 41.8 s at S=48; bf16 runs: 5.2 s).

| Dataset (n) | dense | uniform+anchor | blaze:k6 | blaze:k6+anchor@mid | blaze (eps 0.2, KV) | fastvggt 0.9 | fastvggt 0.5 |
|---|---|---|---|---|---|---|---|
| TartanAir (20) | 69.1 | 36.3 | **44.4** | 26.0 | 65.2 (0.47) | 64.3 (69.1) | 68.7 |
| TUM (9) | 90.8 | 62.9 | **74.8** | 51.1 | 87.4 (0.49) | 86.7 (90.7) | 89.7 |
| 7-Scenes (20) | 82.1 | 67.7 | **76.0** | 47.7 | 82.1 (0.44) | 80.9 (82.1) | 81.5 |
| RE10K (20, S=24) | 72.2 | 66.2 | **71.4** | 66.1 | 70.1 (0.42) | 70.4 (71.5) | 71.5 |

- At about the same K/V budget (6 frames of 48), `blaze:k6` beats `uniform+anchor` on all four datasets
  (+8.1, +11.9, +8.3, +5.2). Our graph is not the best sparse method; the paper must be an analysis paper.
- Starting the DPP from the middle frame instead of frame 0 costs 18-28 AUC on TartanAir, TUM and
  7-Scenes (5 on RE10K). The reference-frame effect holds for a second sparsity mechanism.
- Open: is `blaze:k6` better because of the DPP choice or because every query shares the same K/V set
  (all frames registered against the same frames)? Control needed: a shared, fixed set of 6 evenly
  spaced frames including frame 0.

### Shared K/V control (2026-11-29): the DPP adds nothing, the shared set and frame 0 do

`shared:k6` = one fixed K/V set of 6 evenly spaced frames {0, S/6, ...} for every query and block (no
DPP). `+anchor@4` (`@2` on RE10K) shifts the set so it no longer contains frame 0. Pose AUC@30; paired
tests are within the same sequences (uniform+anchor comes from an earlier run, so no paired p).

| Dataset (n) | dense | uniform+anchor | blaze:k6 | shared:k6 | shared:k6 vs blaze:k6 | shared, no frame 0 | vs shared:k6 |
|---|---|---|---|---|---|---|---|
| TartanAir (20) | 69.1 | 36.3 | 44.4 | **51.6** | +7.3, 15/20, p=0.038 | 41.4 | -10.2, p=0.002 |
| TUM (9) | 90.8 | 62.9 | 74.8 | 74.6 | -0.2, p=0.96 | 44.8 | -29.8, p=0.004 |
| 7-Scenes (20) | 82.1 | 67.7 | 76.0 | **78.4** | +2.4, p=0.23 | 42.6 | -35.8, p<0.001 |
| RE10K (20, S=24) | 72.2 | 66.2 | 71.4 | 71.1 | -0.3, p=0.67 | 53.7 | -17.4, p<0.001 |

- Content-adaptive DPP selection is no better than evenly spaced frames (better on none, worse on
  TartanAir). BlazeVGGT's gain over our per-query graph comes from the shared K/V structure.
- At the same budget a shared set beats per-query graphs (uniform+anchor) by +5 to +15 AUC.
- Frame 0 inside the shared set is worth 10-36 AUC: the third mechanism where the reference frame matters.
- Wall clock of this run is about 2x the earlier one for every config (dense 78 s vs 41.8 s), so the GPU
  was shared; compare times only within a run. shared:k6 and blaze:k6 have the same K/V cost.
- Candidate claims for the analysis paper: (1) the reference frame must be in K/V; (2) one K/V set shared
  by all queries beats per-query neighbourhoods; (3) which other frames are chosen matters little.
- Budget sweep (2026-11-30, AUC@30 shared / blaze; time at S=48, dense 42.0 s):
  k3 10.0 s: TA 32.8/24.7 (p=0.037), TUM 58.3/53.8, 7S 72.1/70.2, RE10K 66.5/68.8 (p=0.18);
  k4 10.7 s: 34.4/31.5, 65.1/68.0 (p=0.86), 74.9/74.6, 69.4/69.1;
  k8 13.4 s: 56.4/49.2 (p=0.034), 76.6/75.5, 80.0/78.7, 71.6/70.3;
  k12 16.2 s: 60.6/56.4 (p=0.016), 85.1/82.1, 81.6/80.9, 72.3/71.2.
  Shared >= blaze in 14/16, significant 3x (TartanAir), never significantly worse.
- Old next-steps line (sweep done): CO3D bottle with depth (AbsRel); a paired
  test shared:k6 vs uniform+anchor with the earlier result files.

### Novelty re-check (2026-11-15): reference anchoring is NOT new

- FastVGGT (arXiv 2509.02560, ICLR 2026): first-frame tokens are kept as merge destinations because VGGT's
  world frame is frame 0; its ablation shows large gains.
- RegimeVGGT (arXiv 2606.18439): keeps a full-density frame-0 anchor and dense camera/register tokens, and
  argues pose lives in the cross-frame attention between those tokens and patches.
- AVGGT (2512.02541) also keeps anchor tokens; Block-Sparse (2509.07120) keeps special tokens dense.
- BlazeVGGT (arXiv 2610.29454, Oct 2026): training-free *frame-level* K/V sparsification, views picked per
  layer by greedy DPP over camera-token similarity, all queries kept. Closest to our frame-graph setting.

So `+anchor` must be presented as a known design choice (cite FastVGGT/RegimeVGGT), not as our method.
What may still be ours (verify against the full papers before claiming):
1. Depth/pose dissociation: frame-graph sparsity keeps depth (AbsRel +0.005) but collapses pose
   (AUC@30 81 -> 5-19); depth-only evaluation hides it.
2. Controlled decomposition across 5 datasets: hub connectivity vs reference role (KV-matched @mid hub,
   frame shuffle, KV-matched random), with paired tests.
3. Negative result: appearance covisibility (DINOv2 top-k) is the worst graph for pose on every dataset;
   coverage along the trajectory matters more.
Needed for review: compare against FastVGGT and BlazeVGGT (public code) on the same protocol.

Full-text check (2026-11-15, HTML versions):
- FastVGGT Table 6 (ScanNet-50, 500 frames): uniform 0.637 CD / 0.722 ATE -> uniform+reference 0.431 / 0.149.
  It credits the gain to the global reference; there is no hub vs reference test and no shuffle.
- RegimeVGGT Table 9 (T&T pose, all frames still partly visible): no anchor 0.913, two anchors 0.918,
  rotating anchor 0.911, frame-0 anchor 0.919 AUC@30, so the anchor is a <1 point effect there. Separately,
  skipping deep global attention collapses pose (0.916 -> 0.633) while reconstruction "held" (no numbers).
  There is no frame-level sparsity, no fixed non-first anchor and no shuffle.
- BlazeVGGT always keeps frame 0 (Algorithm 1 starts from {0}), with no ablation on it and no
  random/uniform/similarity selection comparison offline. It reports ATE/ARE/RPE only, with no AUC; pose
  worsens as selection gets stricter (ATE 0.092 -> 0.103) and is worse than VGGT at 2000 frames.
- Result: claims 1-3 above are not made by these papers. Our anchor effect (+50-60 AUC@30 under frame-graph
  sparsity) is far larger than RegimeVGGT's (+0.6), because there a frame is never fully cut off.
  Claim 1 must cite RegimeVGGT's deep-skip observation as related (a layer skip, not frame sparsity).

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
- [x] `+anchor` graph suffix (`uniform+anchor`, `bridge:2+anchor`): every frame linked to reference frame 0.
- [x] Verify the PyTorch3D -> OpenCV camera conversion on real CO3D. Checked on bottle
      `219_23132_48844` (16 frames): the current conversion (F R^T, F T) is far better than the
      alternatives (RRA@30 73 vs <= 20), and GT angles from frame 0 are smooth and close the orbit loop.
      Dense VGGT reaches only RRA@30 73 / AUC@30 10.6 here: one 65 deg symmetry flip plus a steady
      15-20 deg error. This is VGGT's own error on a rotationally symmetric object, not a metric bug.
      Use the pose metrics to compare sparse vs dense; do not compare absolute values with the VGGT paper.

### B. Experiments (server, inside tmux, `python -u`)

Next, in order (all with `+anchor` variants):
1. [x] Shuffle control: done, the reference-frame effect holds (see section 1).
   Follow-up: `covisibility+anchor` / `bridge:2+anchor` under the same shuffle (order-free base graph).
2. Other CO3D categories (generalisation beyond the symmetric bottle).
3. Close the remaining gap (AUC@30 72 vs 81): k=5, or reference + mid hubs.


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

### CO3D bottle shared sets with depth (2026-12-01, S=72, 20 seq, `shared20_bottle.json`)

| Config | Time | KV | AbsRel | AUC@30 |
|---|---|---|---|---|
| dense | 135.9 s | 1.000 | 0.0218 | 81.2 |
| uniform+anchor | 27.4 s | 0.099 | 0.0255 | 72.3 |
| blaze:k6 | 25.5 s | 0.090 | 0.0230 | 79.4 |
| shared:k6 | 25.5 s | 0.090 | 0.0229 | 79.1 |
| shared:k6+anchor@6 (no frame 0) | 25.5 s | 0.090 | 0.0255 | 25.5 |
| blaze:k9 / shared:k9 | 30.7 s | 0.135 | 0.0224 | 80.0 / 79.9 |

- shared:k6 vs uniform+anchor: AUC +6.9 (20/20), AbsRel -0.0026 (16/20), both p<0.001.
- shared vs blaze: no difference (p >= 0.77) in pose and depth.
- No frame 0: AUC -53.7 (0/20), AbsRel +0.0026 (p=0.009).
- shared:k6 is 5.3x faster than dense, -2.0 AUC, +0.0011 AbsRel.

### More CO3D categories (2026-12-07, S=72, `--min-frames 72`, `shared20m_<cat>.json`)

The first 20 hotdog/tv sequences in sorted order include 5-27 frame sequences (mean S about 24,
rho 0.25), so the runs use `--min-frames 72`. The earlier `shared20_hotdog/tv.json` runs are not
used: short sequences, and some ran while a second job shared the GPU (OOM skips).
skateboard is not on the server.

hotdog (20 seq, all 72 frames):

| Config | Time | AbsRel | AUC@30 |
|---|---|---|---|
| dense | 111.9 s | 0.0096 | 73.8 |
| uniform+anchor | 22.3 s | 0.0106 | 67.0 |
| blaze:k6 | 21.2 s | 0.0100 | 71.9 |
| shared:k6 | 21.1 s | 0.0099 | 72.5 |
| shared:k6+anchor@6 (no frame 0) | 21.1 s | 0.0133 | 25.9 |

- shared:k6 vs uniform+anchor: AbsRel -0.0007 (15/20, p=0.001), AUC +5.5 (18/20, p<0.001).
- shared:k6 vs blaze:k6: -0.0001 (p=0.47), +0.6 (p=0.19).
- shared:k6 vs no frame 0: -0.0033 (19/20), +46.5 (18/20), both p<0.001.
- shared:k6 vs dense: +0.0003 (p=0.20), -1.3 AUC (p<0.001). 5.3x faster.

tv (20 seq, all 72 frames):

| Config | Time | AbsRel | AUC@30 |
|---|---|---|---|
| dense | 119.2 s | 0.0230 | 83.0 |
| uniform+anchor | 23.7 s | 0.0282 | 75.3 |
| blaze:k6 | 22.4 s | 0.0260 | 79.5 |
| shared:k6 | 23.0 s | 0.0259 | 80.3 |
| shared:k6+anchor@6 (no frame 0) | 22.7 s | 0.0329 | 27.0 |

- shared:k6 vs uniform+anchor: AbsRel -0.0022 (17/20, p=0.003), AUC +5.0 (17/20, p<0.001).
- shared:k6 vs blaze:k6: -0.0001 (p=0.93), +0.8 (p=0.23).
- shared:k6 vs no frame 0: -0.0070 (18/20), +53.3 (19/20), both p<0.001.
- shared:k6 vs dense: +0.0029 (p=0.001), -2.7 AUC (p<0.001). 5.2x faster.
