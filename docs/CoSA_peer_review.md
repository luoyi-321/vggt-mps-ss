# Peer Review — Machine Vision and Applications (MVA)

**Manuscript Title:** CoSA: Covisibility-Guided Sparse Attention for Efficient Multi-View 3D Reconstruction
**Submission Format:** MVA 2025 Short Paper (4 pages + references), Double-blind

---

## 1. Summary

This paper presents CoSA (Covisibility-guided Sparse Attention), a training-free plug-in for VGGT that constructs a k-nearest-neighbor frame graph from DINOv2 cosine similarity scores to restrict global self-attention to semantically co-visible frame pairs. At S=72, k=3, the method achieves 95.8% attention mask sparsity and reports a marginal AbsRel improvement of 0.27% over dense VGGT. However, the central efficiency claim is not realized in practice — CoSA is approximately 6% *slower* than dense VGGT at large S due to an unresolved gather-induced memory bottleneck. The paper is best characterized as a conceptual analysis and partial failure report rather than a complete, deployable efficiency contribution.

---

## 2. Strengths

**Conceptual Positioning**
Operating on the inter-frame (frame-dimension) axis, CoSA is geometrically orthogonal to token-merging approaches such as FastVGGT and LiteVGGT. This framing is well-motivated and opens a legitimate research direction.

**Scientific Honesty**
The authors transparently report that wall-clock speed does not improve, and they identify the root cause (non-contiguous gather memory traffic). This candor is commendable and distinguishes the paper from work that conceals unfavorable results.

**Bottleneck Analysis and Roadmap**
The decomposition of inference cost and the proposed path toward a Triton block-sparse fused kernel provide actionable guidance for follow-up work by the community.

**Training-Free Applicability**
Because no model weights are modified, CoSA is immediately applicable to any existing VGGT checkpoint without retraining or fine-tuning overhead.

---

## 3. Weaknesses

### ⚠️ CRITICAL — No Actual Wall-Clock Speedup

**[Reviewer Concern #1]** The paper's title ("Efficient Multi-View 3D Reconstruction") and abstract ("efficient") constitute a direct overclaim. At S=72, CoSA requires 24,715 ms versus 23,309 ms for dense VGGT — a 6.0% *slowdown*, not a speedup. At S=64, the slowdown is 6.2%. The claimed 23.7× FLOPs reduction exists only in theory and is contingent on future kernel development that is not part of this submission. No version of this manuscript should describe CoSA as an efficiency method unless wall-clock speedup is demonstrated.

### ⚠️ CRITICAL — Marginal Quality Improvement on Insufficient Data

**[Reviewer Concern #2]** The reported AbsRel improvement of 0.0007 (0.2584 → 0.2577) is evaluated on exactly 5 sequences from a single CO3D category ("hotdog"). No standard deviation, confidence interval, or statistical significance test of any kind is reported. At n=5, this improvement is statistically indistinguishable from measurement noise. The authors' conclusion that "structured sparsity acts as an implicit regularizer" is not supported by evidence of this scale.

### ⚠️ CRITICAL — Memory Measurement Contradiction

**[Reviewer Concern #3]** The authors state that the gathered key-value buffer K_sp is approximately 12.2 GB at S=64, yet Table 3 shows peak memory increasing by only 0.7 MB (5141.9 → 5142.6 MB) under CoSA at the same setting. It is physically impossible to allocate a 12.2 GB tensor while peak memory rises by less than 1 MB. The authors must clarify what memory metric was used (`torch.cuda.max_memory_allocated()` vs. `memory_reserved()`), how the 12.2 GB figure was derived, and where that tensor resides. This contradiction undermines the credibility of the experimental section.

### ⚠️ SERIOUS — Missing Metric Values Without Explanation

**[Reviewer Concern #4]** Table 1 reports "---" for AbsRel at S=8 and S=16 with no explanation. It is unclear whether ground-truth depth was unavailable, whether scale alignment failed, or whether the values were simply omitted because they were identical. Silently dropping a primary metric from the main results table is a reproducibility concern that must be addressed.

### ⚠️ SERIOUS — Broken Sparsity Formula for Small S

**[Reviewer Concern #5]** Equation (4), ρ = 1 − k/(S−1), yields negative values when k ≥ S−1. For example, at S=8, k=10: ρ = 1 − 10/7 = −0.43. Table 2 correctly reports 0.0% for this case, but the reported value is silently clipped rather than derived from the stated formula. The correct general formula requires clamping: ρ = max(0, 1 − min(k, S−1)/(S−1)). The formula as written is only valid under the implicit assumption k ≪ S, which is never stated.

### ⚠️ SERIOUS — Evaluation Benchmark Scope Is Inadequate

**[Reviewer Concern #6]** The paper evaluates exclusively on CO3D with three object categories and five sequences per category, reporting results from only one category (hotdog) in Table 1. Standard benchmarks for multi-view 3D reconstruction and depth estimation — ScanNet, ETH3D, DTU, Tanks and Temples — are entirely absent. CO3D is not a community-accepted standard for depth evaluation, and results on this dataset alone cannot support general claims about reconstruction quality.

### ⚠️ SERIOUS — Reference Accuracy Issues

**[Reviewer Concern #7]** Several bibliography entries appear to be misattributed:

- `[mast3r2024]` is cited in the body as "MASt3R" but the reference list gives the entry as "MASt3R-SLAM" by Murai et al., which is a different paper. The actual MASt3R paper is by Leroy et al.
- `[fast3r2025]` is cited as "Fast3R" but the bibliography entry is titled "Flash3R" by Stayanowitch et al. The actual Fast3R paper is by Elflein et al. These are distinct works.
- FastVGGT (arXiv:2509.02560) and LiteVGGT (arXiv:2512.04939) could not be independently verified by this reviewer.

Misidentified references in related work undermine the validity of the comparative positioning.

### ⚠️ MODERATE — No Layer-wise Ablation

**[Reviewer Concern #8]** It is not stated whether CoSA's sparsity mask is applied uniformly to all 24 global attention blocks in VGGT, or selectively to a subset. Early layers likely require broader cross-frame connectivity for low-level feature aggregation, while later layers may tolerate or benefit from higher sparsity. No ablation study explores per-layer k schedules or selective application, leaving the design choice unjustified.

### ⚠️ MODERATE — No Comparison Against Alternative Sparse Attention Strategies

Longformer and BigBird are cited in related work but not used as baselines. A window-based or random sparse attention mask applied at the frame level would constitute a natural ablation that isolates the contribution of covisibility-guided selection from general sparsity. Without this comparison, it is impossible to determine whether the (marginal) quality benefit stems from DINOv2-guided selection specifically or from sparsity in general.

### ⚠️ MODERATE — δ₁ Metric Defined but Never Reported

Section 4.1 defines three evaluation metrics: MAE, AbsRel, and δ₁. Table 1 contains no δ₁ column. A metric that appears in the experimental setup and is then silently omitted from all result tables must be either reported or explicitly removed from the setup description.

---

## 4. Novelty Evaluation

**Assessment: Incremental Improvement**

The core idea — using semantic frame similarity to structure inter-frame attention sparsity in a multi-view transformer — is intuitive and well-motivated. However, each individual technical component is either well-established or straightforward:

| Comparison Axis | Assessment |
|---|---|
| vs. VGGT | CoSA is an inference-time wrapper; no architectural change |
| vs. Longformer / BigBird | Distinguished by input-adaptive graph, but sparse attention masking via additive −∞ bias is standard |
| vs. DINOv2-based frame retrieval | Using CLS cosine similarity for nearest-neighbor frame selection is a direct engineering application |
| vs. geometric covisibility methods | Simple cosine similarity is a weak proxy compared to photometric overlap or optical-flow-based covisibility estimation |

The combination of these elements is reasonable, but none introduces a principled theoretical or algorithmic advance. Given that the primary claimed contribution (wall-clock efficiency) is not delivered, the residual contribution reduces to: (a) a covisibility-sparsity analysis on VGGT, and (b) a characterization of the gather bottleneck. This is below the threshold for a standalone conference/journal paper on efficiency in multi-view reconstruction.

---

## 5. Technical Soundness

**Equations:**
- Eq. (1) — Cosine similarity: correct.
- Eq. (2) — k-NN with symmetric closure: correct in principle, but symmetric closure increases actual per-node degree beyond k, making the effective sparsity lower than the formula predicts. This discrepancy is not discussed.
- Eq. (3) — Additive attention bias: correct; this is standard attention masking.
- Eq. (4) — Sparsity formula: **incorrect for k ≥ S−1** (see Reviewer Concern #5).

**FLOPs Claim:**
The 23.7× figure equals (S−1)/k = 71/3 = 23.67, which is arithmetically correct for the attention computation in isolation. However, this calculation ignores the cost of DINOv2 graph construction, the gather operation, and the additive bias injection. Presenting this as "23.7× FLOPs reduction" without qualification misleads the reader into interpreting it as a total inference speedup.

**Training Stability Assumption:**
VGGT's weights were optimized under dense attention. Applying a sparse mask at inference time introduces a distribution shift in the attention inputs to each layer. The authors claim this incidentally improves quality, but provide no mechanistic analysis (e.g., attention weight visualization, layer-wise activation statistics) to support the regularization hypothesis.

---

## 6. Experimental Evaluation

| Criterion | Assessment |
|---|---|
| Dataset selection | **Insufficient** — CO3D only; ScanNet, DTU, ETH3D absent |
| Metric completeness | **Incomplete** — δ₁ defined but not reported; no camera pose error reported |
| Comparison fairness | **Questionable** — FastVGGT/LiteVGGT not re-evaluated on the same CO3D sequences |
| Statistical rigor | **Absent** — n=5, no standard deviation, no confidence intervals |
| Ablation coverage | **Insufficient** — no layer-wise ablation, no similarity metric ablation, no comparison to non-semantic sparsity |
| Generalization | **Unknown** — no outdoor scenes, no textureless objects, no large-scale sequences |
| Compute reporting | **Incomplete** — DINOv2 graph construction time excluded from inference timing |

**Experiments that must be added for acceptance:**

1. Evaluation on ScanNet (standard indoor depth benchmark) and at minimum one outdoor or geometric benchmark
2. Statistical reporting: mean ± standard deviation over multiple sequences and/or random seeds
3. Layer-wise ablation: apply CoSA to subsets of VGGT's global attention blocks
4. Covisibility metric ablation: DINOv2 CLS vs. patch-mean vs. optical flow overlap vs. random graph
5. Cross-category results in Table 1 (hotdog, skateboard, tv as stated in setup, not just hotdog)
6. Graph construction time added to reported wall-clock measurements
7. Testing at S > 72 (e.g., S=128, S=256), which is the motivating use case for efficiency work
8. Attention weight visualization to support or refute the "cross-view noise" regularization hypothesis

---

## 7. Writing and Presentation

**Title and abstract** both use the term "efficient," which is directly contradicted by the experimental results. This must be corrected regardless of other revisions.

**Table 1 caption** states "CO3D (5 sequences, hotdog)" while the experimental setup describes three categories. It is unclear whether the table covers one category or all three.

**Table 4** reports CoSA speedup as "1×†" with a footnote attributing the theoretical 23.7× to a pending fused kernel. The actual measured speedup is 0.94× (a slowdown). Presenting 1× in the table body is misleading and should be replaced with the measured value.

The writing quality in English is generally acceptable. However, bold emphasis is used heavily throughout, and in several instances appears to substitute for substantive evidence (e.g., **"improved"**, **"Yes"**, **"training-free and improves quality"** in Table 4).

Terminology is consistent. Figures appear clear, though they could not be fully evaluated in this review format.

---

## 8. Questions for Authors

1. **(Memory Contradiction)** You state that the gather buffer K_sp is approximately 12.2 GB at S=64, yet Table 3 shows peak memory increasing by only 0.7 MB under CoSA. Please explain in detail how memory was measured and where the 12.2 GB tensor resides during inference. If this tensor was never actually allocated at full size, how was the 12.2 GB figure computed?

2. **(Sparsity Formula)** Equation (4) is undefined for k ≥ S−1, yet Table 2 reports valid sparsity values in this regime. Was the formula silently clipped in the implementation? If so, the formula as published is incorrect. Please provide the accurate general expression.

3. **(Symmetric Closure)** Symmetric closure in Eq. (2) means that the actual number of attended frames per node can exceed k. How does the authors' sparsity calculation account for this? Is the reported ρ computed from the mask directly, or derived from the formula?

4. **(Missing AbsRel)** Why is AbsRel reported as "---" at S=8 and S=16? Was ground-truth depth unavailable for these sequence lengths? Was scale alignment numerically unstable? Or were values simply identical across methods? Please either report the values or provide a precise explanation for their absence.

5. **(Benchmark Generalization)** Given that CO3D was captured under controlled object-centric conditions, how do the authors expect these results to transfer to indoor scenes (ScanNet), object-free environments (ETH3D), or large outdoor scenes (Tanks and Temples)? What evidence supports that the covisibility graph and quality improvements would persist in these settings?

6. **(Regularization Hypothesis)** The claim that "sparse attention acts as an implicit regularizer" requires a mechanistic explanation. If VGGT was trained with dense attention, its weights are specifically calibrated for dense cross-frame information flow. Why would sparse masking at inference time systematically improve rather than degrade output? Please provide attention weight visualizations, ablation over sequence length, or a formal argument supporting this claim.

7. **(DINOv2 Failure Cases)** DINOv2 CLS similarity measures semantic similarity, not geometric covisibility. In scenes with repetitive textures, homogeneous surfaces, or strong viewpoint-dependent appearance changes, semantically similar frames may be geometrically unrelated. Did the authors encounter any such failure cases? What fraction of CO3D sequences exhibit these characteristics?

8. **(Layer Uniformity)** Is the same k-NN mask applied uniformly across all global attention blocks in VGGT? If so, what is the justification for this design? Did the authors experiment with block-specific k values or applying CoSA only to a subset of layers?

9. **(Hardware Sensitivity)** All timing results were collected on a single NVIDIA A40 via a cloud provider. The gather bottleneck is fundamentally a memory-bandwidth problem. On an H100 (which offers substantially higher HBM bandwidth), would the gather overhead decrease sufficiently to yield a net speedup even without a fused kernel? Has this been tested?

10. **(Table 4 Accuracy)** Table 4 lists CoSA's speedup as "1×" with a footnote. The measured speedup is 0.94× at S=72 (a slowdown). Do the authors agree that presenting this as "1×" is misleading? How would they revise the comparison table to accurately reflect the current state of the method?

---

## 9. Final Recommendation

### **Weak Reject**

CoSA identifies a meaningful and underexplored direction — inter-frame sparsity via covisibility structure — and the authors demonstrate commendable honesty in reporting results that do not favor their method. However, the submission in its current form is not ready for publication in MVA for the following reasons:

The central efficiency claim is not demonstrated. A paper titled and framed around efficient reconstruction that is measurably slower than its baseline cannot be accepted as an efficiency contribution. The quality improvement claim rests on five sequences with no statistical testing. The evaluation covers a single dataset and one category, far below the standard expected for a computer vision venue. There are unresolved technical inconsistencies in the memory analysis and sparsity formula, and at least two reference entries appear to be misattributed.

**Path to acceptance:** If the authors implement a fused sparse kernel and demonstrate actual wall-clock speedup, expand evaluation to at least ScanNet and one additional benchmark, add statistical significance analysis, and resolve the technical inconsistencies identified above, this work has potential for acceptance at Weak Accept to Accept level. The conceptual contribution and honest failure analysis provide a solid foundation.

---

## 10. Reviewer Confidence

### **High**

The reviewer has direct expertise in Vision Transformers, sparse attention mechanisms, multi-view 3D reconstruction, and efficient neural network inference, and has independently reviewed the VGGT architecture and DINOv2 documentation to verify the technical claims in this manuscript.

---

*[End of Review — MVA Peer Review System]*
