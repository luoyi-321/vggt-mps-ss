# GPU runs for the new figures and the long-sequence experiment

## Status (20 Dec 2026)

- [x] Qualitative figures (trajectories, CO3D depth and points): done, in `figures/`.
- [x] Paired per-sequence plots: done; TartanAir shared:k6 vs DPP = 15/20, p = 0.038, as in Table 8.
- [x] Long run, first pass (S = 200, 500): done, but with too few sequences (TUM 5, TartanAir 3,
      7-Scenes 1) and a key collision in TartanAir. Fixed in `run_long_sequences.py`.
- [ ] **Long run, second pass** (about 4–5 h). The fixed runner renames the old TartanAir and
      7-Scenes entries to `<env>/<trajectory>@S<S>` and resumes, so nothing finished is redone:
  1. Copy the updated `scripts/run_long_sequences.py`, `scripts/run_figure_jobs.sh`,
     `scripts/figures/plot_scaling.py` and `scripts/figures/plot_co3d_qualitative.py` to the server.
  2. Extract more 7-Scenes sequences (only `chess/seq-01` is extracted now):
     `find ~/public/suvan_data/7scenes -name "*.zip"`, then unzip each `seq-XX.zip` in its folder.
  3. `bash scripts/run_figure_jobs.sh long 2>&1 | tee long2.log` (the clip step adds the new
     sequences; existing clips are kept)
     (now 9 TUM, 10 TartanAir, 7 7-Scenes sequences; n ≥ 6 is needed for p < 0.05).
- [ ] Speed vs. S in float32: `bash scripts/run_figure_jobs.sh scaling` (about 3 h), not run yet.

The original plan follows.

Owner: Sulixay. The runs go on the A6000 server, started from the repo root. The scripts are
written but have **not been run yet**. They were only syntax-checked, and the plotting scripts
were tested on synthetic data. Expect small fixes on the first real run.

All commands are in `scripts/run_figure_jobs.sh`. Edit its variables first.

## 0. Before anything (about 15 min)

- [ ] `git pull` on the server so it has `scripts/dump_qualitative.py`, `scripts/run_long_sequences.py`,
      `scripts/prepare_long_clips.py`, `scripts/figures/*` and `scripts/run_figure_jobs.sh`.
- [ ] Find the result JSONs behind each paper table, which live under `results/cosa_v2/` on the
      server. Write their real paths into the `paired` block of `run_figure_jobs.sh`; the
      current names are guesses.
- [ ] Read the pose convention of each scene dataset from its S=48 JSON:
      `python -c "import json;print(json.load(open('FILE'))['pose_convention']['chosen'])"`
      and set `POSE_TUM`, `POSE_7S`, `POSE_TARTAN`.
- [ ] Choose the sequences for the qualitative figures (`TARTAN_SEQ`, `TUM_SEQ`, `CO3D_SEQ`).
      Pick ones where per-query clearly fails and shared:k6 is close to dense. The per-sequence
      `auc30` in the result JSONs shows which these are. For CO3D use hotdog or tv, not bottle,
      because the bottle is rotationally symmetric.
- [ ] `bash scripts/run_figure_jobs.sh check`

## 1. Qualitative figures (about 1 h of GPU)

- [ ] `bash scripts/run_figure_jobs.sh qualitative`
- [ ] Check `fig_traj_*.png`: the dense trajectory should lie on GT, per-query should be wrong,
      and shared:k6 should be close to dense.
- [ ] Check `fig_co3d_qualitative_depth.png`: the error maps should look alike for all
      configurations, because depth survives.
- [ ] Check `fig_co3d_qualitative_points.png`: per-query and shifted should show doubled or
      smeared geometry, because their poses are wrong.
- [ ] If a panel looks wrong, check the pose convention first, then the Sim(3) alignment in
      `plot_trajectories.py`.

## 2. Paired per-sequence plots (no GPU, 10 min)

- [ ] `bash scripts/run_figure_jobs.sh paired`
- [ ] The wins/n and p printed in each panel must equal Tables 4 and 5 of the paper. If they do
      not, the plot is reading the wrong JSON.
- [ ] The shifted-set config has a different name per S (`+anchor@4` at S=48, `@2` for
      RealEstate10K, `@6` at S=72). Use the `--alias` flags to map them.

## 3. Speed vs. number of frames, float32 (about 3 h)

- [ ] `bash scripts/run_figure_jobs.sh scaling`. It needs the clips from step 4a, or point
      `--dataset-dir` at any folder of 128+ images (no GT is needed because it is timing-only).
- [ ] This replaces the old 1.14× (8) … 5.3× (72) numbers, which came from the old CoSA config.

## 4. Long sequences: 200 / 500 / 1000 frames (1–2 days)

**Scope:** 200 and 500 frames (1000 does not fit on 48 GB, see 4b).

**Why:** BlazeVGGT (2,000 frames), Good Token Hunting (500) and Eco3R (500+) all test long
sequences. With S≤72 a reviewer will ask whether the findings still hold at the lengths where
sparsification matters.

a. Clips
- [ ] Find or download the raw TUM RGB-D, 7-Scenes and TartanAir data on the server.
      If the scripts that made the S=48 clips are on the server, it is better to rerun them with
      S=1000, so that the frame selection is identical.
- [ ] `python scripts/prepare_long_clips.py ...` (see the `long` block; clips of 500 frames). Sequences with fewer
      than 1000 frames are skipped and listed. Many 7-Scenes sequences have only 500 frames;
      for those use `--num-frames 500` or `--allow-shorter`.

b. Checks before the long run
- [ ] `--self-test` on the first call compares the memory-light aggregator with stock VGGT on
      8 frames, and it must pass.
- [ ] Run one sequence at S=200 with every config and look at the log:
  - blaze under bf16: if the DPP or Cholesky step fails, cast the camera tokens to float32
    inside `greedy_dpp_select` (`src/vggt_mps/blaze_baseline.py`).
  - per-query (`uniform+anchor`) at S=1000 runs 1000 SDPA calls per layer. It is slow but
    should work; skip it above 500 with `--perquery-max-frames 500` if it takes too long.
- [ ] Memory (estimate scaled from the measured 26.0 GB at S=72 fp32, of which 19.4 GB were the
      24 stored layers): the aggregator's residual stream stays float32 under bf16 autocast, so
      the four kept layers take about 4.5 GB per 100 frames. At S=500 the total is about
      5 GB weights + 22.5 GB kept layers + ~11 GB activations + 1.6 GB images, about 40 GB, which
      fits the 48 GB A6000. **S=1000 does not fit** (about 75 GB). It would need the kept layers
      offloaded to CPU and the global-block MLP run in chunks, so the default run stops at 500.
      Measure one sequence at S=500 first, and check `memory_mb` in the JSON.

c. Run
- [ ] `bash scripts/run_figure_jobs.sh long`. My rough estimate is that dense in bf16 takes about
      8 min per sequence at S=500, and that sparse configs are much faster. The GPU showed 36%
      use with no process of ours, so another job may share it: check `nvidia-smi` before
      timing runs. It can resume: rerunning skips finished entries.
- [ ] Send me `results/long/*.json` and the `paired_stats` output for each S.

d. What the results answer (for the paper text)
- Does shared:k16 stay ahead of uniform+anchor, and is it at least as good as blaze:k16?
- Does the shifted set, without frame 0, still lose a lot?
- Does a fixed m stay good as S grows, or does m have to grow with S (k6 vs k16 vs k32)?
- Speedup at 500 and 1000 frames.

## 5. Optional, if time allows

- [ ] Compare with Eco3R (arXiv:2611.18099): check whether its code is public, and if so run it
      on the same long clips. It is the closest prior work.
- [ ] Combine shared:k6 with FastVGGT merging. Limitations currently says this was not tried.
