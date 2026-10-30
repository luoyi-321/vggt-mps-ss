# REVIEW — CoSA: Covisibility-Guided Sparse Attention for Scalable Multi-View 3D Reconstruction

**Target Venue:** Machine Vision and Applications (MVA) 2025 — Short Paper (4 pages + references), Double-blind
**Reviewer Expertise:** Efficient Vision Transformers, Sparse Attention, Multi-View 3D Reconstruction, Depth Estimation
**Review Date:** 2026-05-24
**Version Reviewed:** `cosa_mva.tex` (extended MVA submission, 1710 lines)

---

## 1. Paper Summary

This paper presents CoSA (Covisibility-guided Sparse Attention), a training-free inference-time plug-in for the VGGT multi-view 3D reconstruction model. VGGT's global attention block applies full self-attention across all $S \times P$ tokens (where $P = 1{,}374$ patches per frame), yielding $\mathcal{O}(S^2 P^2)$ complexity that becomes prohibitive at $S \gtrsim 100$ on a 48 GB GPU. CoSA addresses this by constructing a $k$-nearest-neighbor covisibility graph from DINOv2 CLS token cosine similarities and injecting a block-sparse $-\infty$ bias mask into all 24 global attention blocks at inference time, restricting each frame's attention to its $k$ most visually similar (and thus geometrically co-visible) neighbors. No model weights are modified.

The central empirical finding is that at $S=72$, $k=3$, CoSA achieves 95.8% attention sparsity while *improving* depth AbsRel from 0.2584 to 0.2577 (−0.27%) over dense VGGT on CO3D object sequences. This "covisibility regularization" effect — whereby removing non-co-visible attention connections improves reconstruction quality — is the paper's theoretical centerpiece. However, despite achieving a theoretical $23.7\times$ FLOPs reduction, CoSA is actually 6% *slower* than dense VGGT at large $S$ due to gather-induced memory traffic overhead in PyTorch's sparse attention implementation. The paper identifies a fused Triton kernel as the path to converting theoretical savings into wall-clock speedup, but does not implement it.

The paper is ambitious in scope, covering theoretical complexity analysis, graph-theoretic properties, an attention weight analysis, ablations over $k$ and graph construction strategy, sparsity scaling, timing/memory profiling, and composability with other efficiency methods. The honest reporting of the wall-clock failure and root-cause analysis is scientifically commendable.

---

## 2. Main Contributions

The paper claims five contributions:

**C1. CoSA framework (training-free, input-adaptive sparse attention).** This is genuine and well-implemented. The use of DINOv2 CLS features — already computed inside VGGT's encoder — as a zero-overhead covisibility proxy is an elegant design choice. Credibility: **High**. Novelty: **Moderate** — block-sparse additive masking is standard; the contribution is the specific application to inter-frame covisibility in VGGT.

**C2. Quality improvement (AbsRel −0.27%, MAE −14 at $S=72$, $k=3$).** This is the paper's most surprising claim. The evidence from three CO3D categories and the graph ablation (Table 6) supporting DINOv2-guided selection over random/temporal/uniform alternatives is real. However, the improvement is statistically fragile: n=5 sequences per category, no standard deviation, no confidence intervals, and a 0.27% change in AbsRel is well within the noise of CO3D's depth annotation quality. Credibility: **Marginal**. Novelty: **High** if confirmed.

**C3. Closed-form sparsity ($\rho = 1 - k/(S-1)$).** The formula is straightforward but useful. However, **it is mathematically incorrect as stated** for $k \geq S-1$, yielding negative values. The correct expression requires clamping (see Weakness W5). Credibility: **Conditional**. Novelty: **Low**.

**C4. Bottleneck analysis (12.2 GB gather buffer).** The root-cause identification of gather memory traffic as the bottleneck is a practical contribution. However, there is an internal inconsistency: the paper's own calculation yields 7.6 GB (Eq. after \ref{eq:gather}), while the text simultaneously states 12.2 GB (Section 6.2). Furthermore, the gather uses $k_\text{max} = 64$ (the worst case in the implementation) rather than the actual $k = 3$, which appears to be a fixable implementation bug rather than an inherent property of CoSA (see Weakness W10). Credibility: **Partially undermined**. Novelty: **Moderate**.

**C5. Covisibility regularization hypothesis.** The hypothesis that non-co-visible pairs inject geometric noise at large $S$ is intuitive and the supporting evidence (quality improvement monotone in $S$, absent at small $S$, consistent across $k$) is circumstantial but coherent. No direct mechanistic evidence (attention weight visualization, activation statistics, ablation of the value aggregation) is provided. Credibility: **Speculative but plausible**.

---

## 3. Strengths

**S1. Scientific honesty.** The authors transparently report that CoSA is 6% *slower* than dense VGGT at large $S$, correctly identify the root cause, and refrain from overstating their results. This is rare and admirable in an efficiency paper.

**S2. Graph construction ablation (Table 6).** The comparison of DINOv2 $k$-NN vs. temporal $k$-NN vs. random $k$-NN vs. uniform $k$-NN at matched sparsity is the strongest experiment in the paper. It directly demonstrates that covisibility-guided selection (not arbitrary sparsity) is responsible for the quality benefit, since random $k$-NN *hurts* quality (+0.08%) while DINOv2 $k$-NN improves it (−0.27%). This ablation cleanly isolates the contribution of the covisibility proxy.

**S3. Per-category cross-validation (Table 3).** Reporting results across three CO3D categories (hotdog, skateboard, tv) with consistent quality improvement — largest for hotdog (highest viewpoint diversity) and smallest for tv (most frontal/planar) — lends empirical support to the covisibility regularization hypothesis and demonstrates generalization across object types.

**S4. Graph structure analysis (Table 5).** The statistics of the constructed covisibility graph (average degree 5.1, diameter 4.2, always-connected, large DINOv2 similarity gap between retained and masked edges: 0.82 vs. 0.31) are informative and support the theoretical claims about connectivity and proxy quality.

**S5. Attention weight analysis.** The finding that the top-3 DINOv2-similar pairs carry approximately 62% of total inter-frame attention weight — despite constituting only 4.2% of all pairs — provides strong empirical motivation for the method. (However, this is stated as a prose result without a supporting figure or table; see Weakness W9.)

**S6. Composability analysis.** The discussion of CoSA's orthogonality to token-level methods (FastVGGT, LiteVGGT) and LLM-inspired techniques (GQA, FlashAttention, H2O-style eviction) is well-structured and opens concrete avenues for compounded efficiency gains.

---

## 4. Weaknesses

### W1 — CRITICAL: No Wall-Clock Speedup Demonstrated

The paper's title includes "Scalable" and the abstract uses "efficient" — both claims are directly contradicted by Table 7, which shows that CoSA is **6.0% slower** than dense VGGT at $S=72$ (24,715 ms vs. 23,309 ms) and 6.2% slower at $S=64$. The claimed $23.7\times$ FLOPs reduction is theoretical and contingent on a fused Triton kernel that is not part of this submission. A paper describing an efficiency method that is measurably *slower* than its baseline cannot claim to solve the scalability problem it identifies. The abstract's claim that CoSA achieves "a theoretical $23.7\times$ FLOPs reduction" is accurate but misleadingly positioned without the caveat that this does not translate to any actual speedup. **Fix:** Revise the title to remove "Scalable" or qualify it (e.g., "Toward Scalable..."), and rewrite the abstract and introduction to position CoSA as a quality improvement with a roadmap to efficiency, not as a current efficiency contribution.

### W2 — CRITICAL: Inconsistency Between the Two Submitted Versions

There are two LaTeX files: `cosa_mva.tex` (MVA extended format) and `cosa_paper.tex` (IEEE Transactions format). The $k$-ablation table results are **contradictory** between versions:

- In `cosa_mva.tex` (Table 4): AbsRel varies monotonically with $k$ (0.2577 at $k=3$, 0.2579 at $k=5$, 0.2581 at $k=10$, 0.2582 at $k=20$, vs. dense 0.2584).
- In `cosa_paper.tex` (Table 4): MAE is **identical** (4540.0) for dense VGGT and all $k \in \{3,5,10,20,30\}$. No quality difference whatsoever.

Additionally, the inference time in the IEEE version at $S=72$ (17,857 ms dense) differs substantially from the MVA version (23,309 ms dense). These inconsistencies suggest the two tables report results from different experimental runs, different datasets, or different hardware configurations. This is a serious reproducibility concern. **Fix:** Ensure all result tables across versions are internally consistent and sourced from the same experimental runs.

### W3 — CRITICAL: Statistical Evidence Is Insufficient

The quality improvement claim rests on 5 sequences per CO3D category. No standard deviation, confidence interval, effect size, or statistical significance test of any kind is reported. A 0.27% AbsRel improvement at $n=5$ sequences is not distinguishable from measurement noise given: (a) CO3D depth annotations are LiDAR-derived with known measurement errors; (b) the scale alignment procedure (median ratio) introduces its own variance; (c) evaluation at $S=72$ requires selecting 72 frames from each sequence, introducing a sampling dependency across repeated runs. **Fix:** Report mean ± standard deviation across the 5 sequences per category. Ideally, evaluate on 20+ sequences and report a paired t-test or Wilcoxon signed-rank test for the dense vs. CoSA comparison.

### W4 — CRITICAL: Memory Measurement Contradiction

Section 5.6 states that the gather buffer $\mathbf{K}_\text{sp}$ is approximately **7.6 GB** at $S=64$ (from the inline calculation). Section 6.2 ("Path to Wall-Clock Speedup") refers to a **12.2 GB** gather buffer. These figures are inconsistent within the same paper. Moreover, Table 7 shows peak GPU memory increasing by only **0.7 MB** (5183.9 → 5184.6 MB) under CoSA at $S=72$, while the text implies a multi-GB gather tensor is being allocated. It is physically impossible to allocate a tensor of several GB while peak memory rises by less than 1 MB unless: (a) the gather is never actually materialized at full size; (b) the memory measurement method captures only a subset of allocations; or (c) the 12.2/7.6 GB figure is a theoretical maximum that is never actually allocated. The paper does not clarify which scenario holds. **Fix:** Reconcile the 7.6 GB / 12.2 GB discrepancy, clarify what `torch.cuda.max_memory_allocated()` captures vs. temporary allocations, and explain why peak memory barely increases if a multi-GB gather is occurring.

### W5 — SERIOUS: Sparsity Formula Is Incorrect for Small $k$

Equation (4), $\rho = 1 - k_\text{eff}/(S-1)$, yields **negative values** when $k \geq S-1$. For example, at $S=8$, $k=10$: $\rho = 1 - 10/7 = -0.43$. Table 2 correctly reports 0.0% for this case, meaning the implementation silently clips, but the formula as published is incorrect in this regime. The correct closed-form requires a max: $\rho = \max(0,\ 1 - \min(k, S-1)/(S-1))$. The implicit assumption "$k \ll S$" is never stated. **Fix:** Replace Eq. (4) with the correct clamped expression or explicitly state the domain of validity.

### W6 — SERIOUS: Implementation Bottleneck May Be a Fixable Bug

Section 5.6 attributes the gather overhead to $k_\text{max} = 64$ (the full worst-case value used in the current PyTorch implementation) rather than the actual $k = 3$ being requested. If the implementation gathers KV for all 64 possible neighbors regardless of $k$, then the slowdown is caused by a **fixable implementation inefficiency** — not an inherent property of block-sparse attention in PyTorch. The paper presents this as a fundamental bottleneck requiring a custom Triton kernel, when a corrected PyTorch implementation using only the actual $k=3$ neighbors could already provide partial speedup. **Fix:** Profile and report the gather cost using the actual $k$ (not $k_\text{max}$), and compare to the current implementation. If the bug is fixable, fix it and rerun timing experiments before submission.

### W7 — SERIOUS: Limited Dataset Scope

All experiments are conducted on a single dataset (CO3D) with only three object categories. CO3D is not a standard benchmark for depth estimation or multi-view reconstruction — the community uses ScanNet (indoor), DTU, ETH3D, Tanks and Temples, or MegaDepth. The object-centric, 360° capture geometry of CO3D specifically favors CoSA's covisibility structure (many non-co-visible far-side pairs). The method has not been evaluated on: indoor SLAM-like sequences (where temporal locality dominates, potentially making temporal $k$-NN competitive), outdoor forward-facing captures, scenes with repetitive or textureless appearance, or any dataset beyond $S=72$ frames. **Fix:** Evaluate on at least ScanNet (using the standard VGGT evaluation protocol) and report whether the quality improvement persists.

### W8 — SERIOUS: Missing AbsRel at Small $S$

Table 1 reports "---" for AbsRel at $S=8$ and $S=16$ without any explanation. Possible reasons — ground-truth depth unavailable at those frame selections, scale alignment failure, or values identical to dense — are never stated. In a venue that values reproducibility, silently dropping a primary evaluation metric from the main results table is not acceptable. **Fix:** Either report the values or add a table footnote explaining their absence.

### W9 — MODERATE: Attention Weight Analysis Is Prose-Only

The paper's claim that "the top-$k=3$ pairs by DINOv2 similarity account for approximately 62% of the total inter-frame attention weight" is stated in Section 4.4 as prose without any supporting figure, table, or appendix. This is the most direct piece of evidence for the covisibility regularization hypothesis and deserves at minimum a cumulative-weight-vs.-rank curve figure. **Fix:** Add a figure showing cumulative attention weight as a function of DINOv2 similarity rank, across multiple layers and sequences.

### W10 — MODERATE: Duplicate Bibliography Entries

The bibliography in `cosa_mva.tex` contains **two duplicate entries**:
- `\bibitem{mildenhall2020nerf}` appears at lines 1586 and 1671.
- `\bibitem{kerbl2023gaussian}` appears at lines 1593 and 1676.

This is a LaTeX compilation error that will generate undefined-reference warnings and may corrupt citation numbering. **Fix:** Remove the duplicate entries.

### W11 — MODERATE: Reference Misattributions

The paper cites `\cite{mast3r2024}` in the body as "MASt3R" but the bibliography entry is titled "MASt3R-SLAM" by Murai et al. — these are distinct papers. The actual MASt3R paper (metric scale estimation and feature matching) is by Leroy et al. Similarly, `\cite{fast3r2025}` is cited in-text as "Fast3R" but the bibliography entry is "Flash3R" by Stayanowitch et al. — Fast3R was proposed by Elflein et al. These misattributions in the related work section undermine the reliability of the comparative positioning. **Fix:** Verify and correct all bibliography entries against their actual papers.

### W12 — MODERATE: Projection Table Is Unvalidated Speculation

Table 8 projects peak memory and speedup for $S \in \{72, 150, 300, 500\}$ under a hypothetical "CoSA $k=3$ + Triton kernel + GQA ($G=4$)" system. This system does not exist and has not been implemented. The projected "~0.05 GB" memory for $S=72$ and "$166\times$" speedup for $S=500$ are derived from theoretical scaling formulae applied to an unimplemented stack. Presenting such projections in a results table without clearly marking them as speculative is misleading. **Fix:** Move Table 8 to the Discussion section and add a clear "Projected (unvalidated)" label. Add explicit caveats about the assumptions underlying the projections.

### W13 — MINOR: $\delta_1$ Defined but Never Reported

Section 4.2 lists $\delta_1$ (percentage of pixels with depth within 1.25× of ground truth) as an evaluation metric. No table reports this value. **Fix:** Either remove $\delta_1$ from the evaluation metrics list or add it to Table 1.

---

## 5. Technical Soundness

**Equations:**
- Eq. (1) (cosine similarity): Correct.
- Eq. (2) (k-NN): Correct.
- Eq. (3) (symmetric closure): Correct, though symmetric closure raises effective degree above $k$, which is noted but not propagated to the sparsity formula.
- Eq. (4) (sparsity formula): **Incorrect for $k \geq S-1$** (see W5).
- Eq. (5) (additive bias mask): Standard and correct.
- Gather buffer size calculation: Derives 7.6 GB but refers to 12.2 GB elsewhere (see W4).
- FLOPs reduction formula ($S-1)/k$: Arithmetically correct for attention compute in isolation; does not account for graph construction or gather overhead.

**Training-free verification:** The three checks (no gradient, zero parameter delta, no additional model) are well-formulated and provide genuine reproducibility assurance.

**Covisibility regularization hypothesis (Section 6.1):** The formal decomposition $\mathbf{A} = \mathbf{A}_\text{cov} + \mathbf{A}_\text{ncov}$ and the argument that $\mathbf{A}_\text{ncov}\mathbf{V}$ introduces geometric noise is intuitive. However, VGGT's weights are optimized under dense attention. Setting $\mathbf{A}_\text{ncov} = 0$ at inference time introduces a distributional shift that is not analyzed. The paper provides no activation statistics, no attention weight visualizations, and no layer-wise analysis to substantiate the mechanistic claim. The evidence is entirely circumstantial (quality improves monotonically with $S$, which is consistent with the hypothesis but does not prove it). The hypothesis is presented with more confidence than the evidence warrants.

**Graph-theoretic analysis:** The discussion of connectivity, diameter, and field-of-view overlap (Section 4.2) is qualitatively sound and enriches the paper, though the claim about $k \geq \lceil \log_2 S \rceil$ for connectivity of random geometric graphs needs a citation.

---

## 6. Writing Quality

**Title and abstract:** The term "Scalable" in the title and "efficient" in the abstract are directly contradicted by the results. These must be corrected.

**Clarity:** The paper is well-organized for its length and the technical exposition is clear. Figures are referenced appropriately and the algorithm box (Algorithm 1) provides a useful implementation summary.

**Table 7 (comparison table):** Lists CoSA's speedup as "$1\times^\dagger$" (with footnote attributing $23.7\times$ to a pending kernel). The measured speedup is $0.94\times$ — a slowdown. Presenting $1\times$ in the table body misrepresents the actual result.

**Bold emphasis:** Used heavily throughout, occasionally substituting for evidence (e.g., "**training-free and quality-improving**" in Table 7 — but quality improvement is marginal and efficiency improvement is absent).

**Section length imbalance:** Section 6 (Discussion) is longer than the Experiments section. For a 4-page conference paper (the intended MVA format), this is unusual and may suggest the paper is submitting the extended arXiv version to a venue expecting a shorter format.

**Duplicate bibliography:** Two reference entries appear twice in `cosa_mva.tex` (see W10). This must be fixed before any submission.

---

## 7. Missing Experiments

**E1. Statistical significance (blocking).** Report mean ± std across sequences; run a paired test for dense vs. CoSA at $S \geq 64$. Without this, the quality improvement claim cannot be accepted.

**E2. Corrected timing with actual $k$ (blocking).** If $k_\text{max} = 64$ is indeed a bug (W6), fix it and rerun timing experiments. Report how much of the gather overhead is eliminated by using actual $k=3$ neighbors.

**E3. Evaluation beyond CO3D (strongly recommended).** Test on ScanNet at $S \in \{32, 64, 72\}$ using VGGT's standard evaluation protocol. Report whether the quality improvement persists in an indoor, scene-level setting where temporal locality dominates.

**E4. Attention weight visualization (strongly recommended).** Show the cumulative inter-frame attention weight as a function of DINOv2 similarity rank (the "62%" claim needs a figure). Show this across multiple layers to test whether early vs. late layers differ in their covisibility-attention alignment.

**E5. Layer-wise ablation (recommended).** Apply CoSA to only a subset of the 24 global attention blocks (e.g., last 12, last 6, all 24). Report the effect on quality and timing. This tests whether uniform masking across all layers is optimal and whether early layers require broader context.

**E6. Evaluation at $S > 72$ (recommended).** The stated motivation is sequences of hundreds of frames. Testing at $S = 128$ or $S = 150$ — even if memory-constrained on A40 — would demonstrate that CoSA enables sequences that dense VGGT cannot run, which would be the paper's strongest practical argument.

**E7. Graph construction time added to timing (required for correctness).** Table 7 reports total inference time, but the graph construction (DINOv2 similarity matrix + k-NN) time appears not to be included. Verify and clarify whether graph construction time is included, and if not, add it.

---

## 8. Comparison With Prior Work

The related work section is thorough and well-cited. However:

**FastVGGT and LiteVGGT** are compared in Table 7 based on claims from their respective papers, not direct re-evaluation on the same CO3D sequences used in this work. Speedup figures (4× for FastVGGT, 10× for LiteVGGT) cannot be directly compared to CoSA's timing results without running all three methods on the same hardware with the same sequences.

**MASt3R and Fast3R references are misattributed** (see W11) — the related work narrative is affected by this, as the claimed properties of those methods may not accurately reflect the cited papers.

**No comparison to SpargeAttention** ([zhang2025sparge], cited in Sec. 2.3) on VGGT: given that the paper cites SpargeAttention as validating the block-sparse roadmap, it would be informative to test whether SpargeAttention's existing kernels can be directly applied to VGGT's global attention blocks, potentially providing an off-the-shelf path to speedup without custom Triton development.

---

## 9. Acceptance Recommendation

**Score: 4 / 10**
**Reviewer Confidence: High**
**Recommendation: Weak Reject**

**Justification:**

CoSA identifies a legitimate and underexplored direction — inter-frame covisibility-guided sparsity in multi-view transformers — and the paper demonstrates commendable scientific honesty in reporting results that do not favor its central efficiency claim. The graph construction ablation (Table 6) is the paper's strongest contribution, cleanly demonstrating that DINOv2-guided selection outperforms random, temporal, and uniform alternatives at matched sparsity. The per-category analysis and graph structure statistics also strengthen the paper.

However, the submission in its current form has **four blocking issues** that prevent acceptance:

1. The core efficiency claim is not demonstrated. CoSA is slower than dense VGGT at large $S$. A paper framed as addressing VGGT's "scalability problem" that makes the model slower cannot be accepted as an efficiency contribution, regardless of the roadmap to future kernels.

2. The quality improvement rests on n=5 sequences per category with no statistical testing. A 0.27% AbsRel improvement is scientifically uncertain without confidence intervals.

3. There are irreconcilable internal inconsistencies: the gather buffer size (7.6 GB vs. 12.2 GB), the k-ablation results between the two submitted LaTeX files, and the memory measurement paradox (multi-GB tensor vs. 0.7 MB peak increase).

4. The evaluation is limited to three CO3D categories. Standard multi-view reconstruction benchmarks (ScanNet, DTU) are absent.

**Path to acceptance:** The authors should (1) implement the corrected gather (using actual $k$ rather than $k_\text{max}$) and rerun timing — if this yields speedup at small-to-medium $S$, the efficiency narrative becomes valid; (2) expand evaluation to ScanNet; (3) add statistical analysis; (4) fix the internal inconsistencies. If these are addressed, this work has genuine potential as a **Weak Accept to Accept** at MVA or a similar venue. The covisibility regularization hypothesis, if supported by attention weight visualizations and broader evaluation, could anchor a compelling contribution.

---

## 10. Questions for the Authors

**Q1 (Blocking — Memory Contradiction).** You report a gather buffer of 7.6 GB (from your inline calculation at $S=64$) and separately refer to a 12.2 GB gather buffer. Table 7 shows peak GPU memory increasing by only 0.7 MB under CoSA at $S=72$. If a tensor of several GB is being allocated, why does peak memory not reflect this? Please clarify: (a) what measurement does `torch.cuda.max_memory_allocated()` capture vs. temporary buffers that are immediately freed; (b) is the gather tensor ever fully materialized on GPU, or is it streamed; (c) which figure (7.6 GB or 12.2 GB) is correct, and how was it derived?

**Q2 (Blocking — k_max Implementation).** Your gather buffer uses $k_\text{max} = 64$ (the full worst-case neighbor count) rather than the actual $k = 3$ requested at inference time. Is this a fixed parameter in your implementation, or an artifact of pre-allocating for the maximum possible $k$? If you were to implement the gather using only the actual $k$ neighbors, how much of the overhead would be eliminated? Have you profiled this?

**Q3 (Blocking — Inconsistent k-Ablation Results).** Your MVA version (Table 4) shows monotone AbsRel improvement over dense VGGT as $k$ decreases (from 0.2577 at $k=3$ to 0.2582 at $k=20$). Your IEEE version (Table 4) shows **identical MAE of 4540.0** for dense VGGT and all $k \in \{3, 5, 10, 20, 30\}$. These tables cannot both be correct for the same experiment. Were they generated from different experimental runs, different dataset splits, or different sequence selections? Please reconcile.

**Q4 (Quality).** The covisibility regularization hypothesis predicts that $\mathbf{A}_\text{ncov}\mathbf{V}$ introduces geometric noise. VGGT's weights were optimized under dense attention and are calibrated to the full $\mathbf{A}\mathbf{V}$ distribution. Why does removing $\mathbf{A}_\text{ncov}$ *systematically improve* quality rather than simply degrading it in an unpredictable direction? Is there evidence that VGGT already internally suppresses non-co-visible attention (i.e., $\mathbf{A}_\text{ncov}$ is already near-zero before masking)?

**Q5 (Benchmark).** All experiments are on CO3D, which has object-centric 360° capture geometry that maximally benefits CoSA's inter-frame sparsity. How do you expect results to transfer to indoor scene reconstruction (ScanNet), where: (a) temporal neighbors are typically co-visible due to slow camera motion; (b) the "opposite side" problem does not arise because scenes are open; and (c) textureless walls might produce similar DINOv2 CLS features for geometrically unrelated frames?

---

## 11. Final Suggestions for Authors

### Blocking Issues (Must Fix)

1. **Resolve the memory contradiction** (W4, Q1): Clarify the gather buffer size and the peak memory measurement methodology. If the gather is not fully materializing, explain the actual memory behavior.

2. **Fix or profile the $k_\text{max}$ issue** (W6, Q2): Determine whether $k_\text{max} = S$ is a bug. If so, fix it and rerun timing. If not, explain why $k_\text{max}$ must equal the worst case.

3. **Reconcile the k-ablation tables** (W2, Q3): Ensure the two versions report consistent results from a single set of experiments.

4. **Add statistical significance analysis** (W3): Report mean ± std; run paired tests for the quality improvement claim.

5. **Correct the sparsity formula** (W5): Replace Eq. (4) with the clamped version or state its domain of validity.

6. **Fix the title and abstract** (W1): Remove "Scalable" and "efficient" claims that are contradicted by measured results, or qualify them as aspirational.

### Strongly Recommended

7. **Evaluate on ScanNet** (W7, Q5): At minimum, one experiment showing whether quality improvement persists outside CO3D's object-centric geometry.

8. **Add attention weight visualization** (W9): Show cumulative attention weight vs. DINOv2 similarity rank to substantiate the 62% claim and the covisibility regularization hypothesis.

9. **Fix duplicate bibliography entries** (W10): Remove the second occurrences of `mildenhall2020nerf` and `kerbl2023gaussian`.

10. **Correct reference misattributions** (W11): Verify MASt3R vs. MASt3R-SLAM and Fast3R vs. Flash3R.

11. **Report AbsRel at $S=8$ and $S=16$** (W8): Or add a footnote explaining the missing values.

### Optional Enhancements

12. Add a layer-wise ablation (E5) to investigate whether uniform $k$ across all 24 blocks is optimal.
13. Test at $S > 72$ — even if memory-limited — to validate the primary motivating use case.
14. Move Table 8 (memory/speedup projections) to Discussion with explicit "projected / unvalidated" labeling.
15. Consider using SpargeAttention's existing block-sparse kernels as an intermediate step toward the full Triton implementation.

---

*[End of Review — MVA Peer Review, 2026-05-24]*
