---
title: "Revision package for VGGT-TVCG-Manuscript-v2"
subtitle: "Text corrections, new references, new figures and pending experiments"
date: "19 December 2026"
geometry: margin=2cm
fontsize: 10pt
colorlinks: true
---

# 1. What this package is

This package holds the corrections, references and figures for the next version of
*What Does Sparse Global Attention in VGGT Need? A Shared, Reference-Anchored Key Set*
(`VGGT-TVCG-Manuscript-v2.pdf`). Every number below was checked against the project source
`docs/paper_draft/manuscript_2026-12.tex` (commit `72c4c81`) and the experiment notes in
`docs/REVISION_PLAN_2026-11.md`. They were **not** re-derived from the raw result JSONs.

All paths are relative to the root of the `vggt-mps` repository.

| What | Path |
|---|---|
| This document | `release_work/handoff_2026-12-19/HANDOFF.pdf` (source `HANDOFF.md`) |
| Ready figures (PDF + PNG) | `release_work/handoff_2026-12-19/figures/` |
| Script for the ready figures | `scripts/figures/make_figures_from_tables.py`, `scripts/figures/style.py` |
| Scripts for the pending figures | `scripts/dump_qualitative.py`, `scripts/figures/plot_*.py` |
| Long-sequence experiment | `scripts/prepare_long_clips.py`, `scripts/run_long_sequences.py` |
| GPU job list | `scripts/run_figure_jobs.sh`, `release_work/handoff_2026-12-19/TODO_RUNS.md` |
| New references (IEEE style) | `release_work/references/NEW_REFERENCES_2026-12.md` |
| Reference PDFs | `release_work/references/01_…pdf` to `32_…pdf` |
| Latest LaTeX source | `docs/paper_draft/manuscript_2026-12.tex` |

The v2 PDF was made from a version of the source that is older than commit `72c4c81`, because
reference [4] still has its old title. Start from the current `.tex`.

# 2. Text corrections

## 2.1 Errors or inconsistencies in v2

| # | Location in v2 | Problem | Fix |
|---|---|---|---|
| 1 | Ref. [4] | Old title "Faster VGGT with block-sparse global attention" | "Block-sparse global attention for efficient multi-view geometry transformers," arXiv:2509.07120 |
| 2 | Table 3 | Caption says 20 sequences, but the "No hub" row (46.5 / 50.8 / 14.8) is the 19-sequence run (dense 84.8), while the Dense row (81.2) is the 20-sequence run | Take "No hub" from the 20-sequence run, or state in the caption that its rows come from two runs |
| 3 | Sec. 5.6 | "5.1× for uniform+anchor" | In Table 7, 135.9/27.4 = **5.0×**. The 5.1× used dense 141.2 s from another run, which breaks the "times only within one run" rule |
| 4 | Sec. 5.6 vs. Table 8 | Dense at S=48 is 41.8 s in the text and 42.0 s in Table 8 | Use one run, or say that they are two runs |
| 5 | Sec. 5.5 | FastVGGT 0.9 "loses 1.2–4.8" | RealEstate10K: 71.5 − 70.4 = 1.1, so write **1.1–4.8** |
| 6 | Sec. 5.5 | Adaptive Blaze "within 0–3.8" | TartanAir: 69.1 − 65.2 = 3.9 from the rounded table. Use 3.9, or quote the unrounded value |
| 7 | Sec. 5.2, shuffled test | "and the anchor now also improves depth (AbsRel −0.0017)" sits in the @0 vs. @mid sentence, but the number is anchor vs. no anchor | Make it its own sentence: "Compared with no hub, the frame-0 hub also lowers AbsRel by 0.0017 (p = 0.013)." |
| 8 | Fig. 2(a) caption | The CO3D row uses ρ = 0.090 (S≤72), while the other rows use 0.125 or 0.25 | Say so in the caption (the new figure has this footnote) |
| 9 | Tables 2, 3, 4 | The bottle numbers mix the 19-sequence run (dense 84.8) and the 20-sequence run (dense 81.2) | Add one sentence in Sec. 4: "One bottle sequence has no pose annotation in the first run…" or rerun everything on the same 20 sequences |

## 2.2 Places where v2 is better than our `.tex` (keep them)

v2 already fixed these four errors in the `.tex`:

* Abstract: depth better on **16/20** sequences, not "20 of 20".
* Sec. 3.1: VGGT's **point maps are in frame 0's coordinates**. Only depth is per camera.
* Sec. 3.5: with a fixed shared set, frames outside A never supply keys or values, so they do
  not exchange information "through the set over two layers".
* Finding 3: "never significantly worse than DPP, sometimes better". Not "match or exceed at
  every budget", because DPP is ahead at m=3 on RE10K and m=4 on TUM.

# 3. Novelty and related work (most important)

**Concurrent work already uses a shared, anchored key set.** The paper must cite it and
reposition itself, or a reviewer will likely reject it for lack of novelty.

* **Eco3R** (arXiv:2611.18099; file 23): every frame attends to a *pinned key set of 31
  uniformly sampled frames that always contains the first frame*. Its Table S12 shows that
  uniform pinning beats random pinning, and that farthest-point sampling on MegaLoc
  descriptors does not help.
* **Good Token Hunting** (NeurIPS 2026; file 30): one frame set for all queries, chosen by
  diversity, with the first frame forced in.
* **DA-VGGT** (ECCV 2026; file 31): chunks of diverse views that share one anchor frame.
* **Spark3R** (arXiv:2605.06270; file 32): keeps keys of about 40 frames at a temporal stride.

Suggested paragraph for Sec. 2.2 (check it against the papers):

> Several concurrent methods also let all frames read one set of keys. Eco3R pins the keys of
> uniformly sampled frames, always including the first frame, and finds uniform sampling
> better than random and no worse than descriptor-based farthest-point sampling. Good Token
> Hunting selects one diverse frame set for all queries and forces the first frame into it,
> and DA-VGGT groups views into chunks that share an anchor frame. These methods adopt a
> shared, anchored key set as a design choice. We ask *why* it works: we compare per-query and
> shared sets at matched, measured budgets; separate the identity of the hub from its
> connectivity with mid-frame and shuffled-order controls; and compare evenly spaced with DPP
> selection on five datasets with paired tests.

The introduction and the conclusion should then present the contribution as a **controlled
analysis**, not as a new configuration. The abstract and title can stay.

Should also be cited (file numbers in `release_work/references/`): SAF3R (25), HeSS (26),
HTTM (27), LMSA (24), VGGT-Ω (29). Add **Pi3 / π³** (28) to the Discussion or Limitations: it has no
reference frame, so our reference-frame findings apply to reference-frame models such as VGGT.

No VGGT paper was found in an IEEE *journal* (TVCG, TPAMI, TIP, RA-L). The IEEE Xplore papers
are all IEEE/CVF CVPR proceedings.

# 4. Figures

Colours have one meaning in every figure: orange = reference frame 0; grey or open = the same
rule without frame 0; blue = evenly spaced shared set; teal = DPP set; purple = per-query
graph; black = dense. In v2, orange meant frame 0 in Fig. 1, the shifted set in Fig. 2(a) and
TUM in Fig. 2(b). Please keep the new scheme.

All ready figures come from `python scripts/figures/make_figures_from_tables.py`. The numbers
are copied from the tables, at the top of the script. Edit there if a table changes.

## 4.1 Ready: replacement Fig. 1 (`fig1_attention_patterns`)

![](figures/fig1_attention_patterns.pdf){width=100%}

Adds panel (c), per-query + anchor, which is the main per-query comparison in the paper.
Suggested caption: *Frame-level key sets for S = 8. Rows are query frames and columns are
key/value frames; frame 0 (orange, dashed) defines VGGT's output coordinates. (b) per-query
graph (uniform, k = 1); (c) the same graph with frame 0 linked to every frame; (d) one shared
set containing frame 0; (e) the same set shifted by half a spacing, so that it excludes
frame 0. At S = 8 the anchor adds 2/S of budget, hence ρ = 0.44 in (c); at S = 48 it adds
about 0.04.*

## 4.2 Ready, new: VGGT overview (`fig_vggt_overview`) for Sec. 3.1

![](figures/fig_vggt_overview.pdf){width=100%}

Shows where the mask acts, why frame 0 is special (its own camera and register tokens), and
why pose needs frame 0 while depth does not. Polish it in a vector tool if you like, but keep
the content.

## 4.3 Ready: replacement Fig. 2(a) (`fig_reference_ablation`)

![](figures/fig_reference_ablation.pdf){width=100%}

Now shows the frame-0 effect in **all three mechanisms** (per-query hub, evenly spaced set,
DPP start), which is the evidence that Sec. 6.1 cites ("the reference frame matters in three
different sparsity mechanisms"). The data come from Tables 4 and 5. The DPP start-mid value was
not run for CO3D, and the figure says "not run".

## 4.4 Ready: replacement Fig. 2(b) (`fig_budget_sweep`)

![](figures/fig_budget_sweep.pdf){width=100%}

Adds the DPP curve, so Finding 3 is visible, plus RealEstate10K, and uses an evenly spaced
m-axis. Asterisks mark shared better with p < 0.05 (the bold entries in Table 8).

## 4.5 Pending GPU runs (Sulixay runs them; files arrive later)

* **Camera trajectories**: `fig_traj_tartanair`, `fig_traj_tum`, `fig_traj_co3d_hotdog`.
  Scripts: `dump_qualitative.py` and `plot_trajectories.py`. Goes in Sec. 5.1–5.4. Shows the
  pose collapse, the anchor fix and the shifted-set failure.
* **CO3D depth error maps**: `fig_co3d_qualitative_depth`, made by `plot_co3d_qualitative.py`.
  Goes in Sec. 5.1. Shows that depth survives sparsification.
* **CO3D fused point clouds**: `fig_co3d_qualitative_points`, made by the same script. Goes in
  Sec. 5.1 / 5.4. A wrong pose gives doubled geometry.
* **Per-sequence paired differences**: `fig_paired_shared` and `fig_paired_anchor`, made by
  `plot_paired_deltas.py`. Goes in Sec. 5.2 / 5.4 or the supplement. Shows the permutation tests.
* **Speed vs. S (float32)**: `fig_scaling_fp32`, made by `run_long_sequences.py` and
  `plot_scaling.py`. Goes in Sec. 5.6 and replaces the speedup numbers in the text.
* **Long sequences**: `fig_scaling_long` plus a new table, made by the same scripts. Goes in a
  new Sec. 5.7 with results at 200 and 500 frames.

Recommended final figure set (TVCG reviewers expect qualitative results; v2 has none):
Fig. 1 patterns, Fig. 2 overview, Fig. 3 reference ablation, Fig. 4 budget sweep,
Fig. 5 trajectories, Fig. 6 CO3D depth and points, Fig. 7 scaling. The paired plots go to the
supplement.

# 5. New experiment: long sequences

Recent work tests 500–2,000 frames (BlazeVGGT, Good Token Hunting, Eco3R); our longest is 72.
The new run uses S = 200 and 500 on TUM, 7-Scenes and TartanAir (5 sequences each). It
compares dense, uniform+anchor, shared:k6/k16/k32, the shifted shared:k16, blaze:k16 and
blaze:k16 start-mid. It runs under **bfloat16**, and the aggregator keeps only the four layers
that the heads read, so that 500 frames fit on the 48 GB A6000 (about 40 GB). 1000 frames do not fit on this GPU. Report it as a **separate table**, and
do not mix it with the float32 tables. Prepare a placeholder Sec. 5.7 ("Long sequences") with
one table and `fig_scaling_long`; the numbers will follow.

# 6. IEEE / TVCG format

* Replace the Springer-style *Declarations* (consent, ethics…) with an IEEE **Acknowledgment**,
  and put the AI-use statement in it as IEEE policy asks.
* Add author biographies (and photos if the template asks for them).
* References: write "IEEE/CVF" consistently. Check the venues of [5], [6], [8] (ICLR 2026,
  NeurIPS 2026, CVPR 2026) against the published versions.
* Venue fit: the paper is 3D vision and acceleration with no visualization component. TVCG may
  find it out of scope, and the qualitative figures in Sec. 4.5 help with that. Discuss with
  the authors whether TIP, TCSVT or RA-L fit better.

# 7. Checklist for the next version

1. Start from `docs/paper_draft/manuscript_2026-12.tex` and keep the four v2 fixes (Sec. 2.2).
2. Apply corrections 1–9 (Sec. 2.1).
3. Add the related-work paragraph and the new references, and reposition the contribution (Sec. 3).
4. Replace Fig. 1 and Fig. 2, and add the overview figure (Sec. 4.1–4.4).
5. Leave placeholders for trajectories, CO3D qualitative, scaling and long sequences (Sec. 4.5, 5).
6. Convert the declarations and finish the IEEE front and back matter (Sec. 6).
