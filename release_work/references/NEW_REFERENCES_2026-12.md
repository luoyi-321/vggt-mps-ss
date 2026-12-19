# References added 2026-12-19 (not yet in VGGT-TVCG-Manuscript-v2)

IEEE style, ready to paste. Files 23–32 in this folder. Venues were taken from each paper's
first page or its arXiv comment field. Check them again before submission.

## Must cite (they overlap with our main claims)

- **[23] Eco3R** (`23_eco3r2026.pdf`):
  H. Cao, S. Yuan, M. Jaber, and A. Sayed, "Eco3R: Pinned-key inference for efficient and
  streamable feed-forward 3D reconstruction from long videos," 2026, arXiv:2611.18099.
  *Overlap:* every frame attends to one pinned key set of 31 uniformly sampled frames, and that
  set always contains the first frame. Their Table S12 shows that uniform sampling beats random
  sampling, and that farthest-point sampling on MegaLoc descriptors is no better. This is close
  to our shared:km finding.
- **[30] Good Token Hunting** (`30_goodtokenhunting2026.pdf`):
  S. Zheng, M. Oechsle, E. Sandström, M.-J. Rakotosaona, F. Tombari, and I. Gilitschenski,
  "Good token hunting: A hitchhiker's guide to token selection for visual geometry
  transformers," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2026, arXiv:2605.23892.
  *Overlap:* it picks one frame set for all queries by diversity, and it forces the first frame
  into that set.
- **[31] DA-VGGT** (`31_davggt2026.pdf`):
  J. Park, D. Choi, A. Seo, M. Cho, and J. Son, "Diversity-aware view partitioning for scalable
  VGGT," in *Proc. Eur. Conf. Comput. Vis. (ECCV)*, 2026, arXiv:2607.01885.
  *Overlap:* the chunks share one anchor frame.
- **[32] Spark3R** (`32_spark3r2026.pdf`):
  Z. Tang, J. Fu, Q. Gao, H. Li, Y. Wu, J. Zhang, S. Ma, and J. Zhang, "Spark3R: Asymmetric token
  reduction makes fast feed-forward 3D reconstruction," 2026, arXiv:2605.06270.
  *Overlap:* it keeps the keys of about 40 frames at a temporal stride.

## Should cite (training-free VGGT acceleration, same period)

- **[25] SAF3R**: J. Deng, Y. Li, J. Wang, S. Wang, T. Chen, H. Yang, and J. Hu, "SAF3R: Dynamic
  sparse attention for feed-forward 3D reconstruction transformers," in *Proc. ECCV*, 2026,
  arXiv:2607.03612.
- **[26] HeSS**: Y. Kim, W. Song, J. Lew, H. Hwangbo, J. Lee, and S. Yoon, "HeSS: Head sensitivity
  score for sparsity redistribution in VGGT," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern
  Recognit. (CVPR)*, 2026, arXiv:2603.25336.
- **[27] HTTM**: W. Wang, L. Meiner, R. Shubham, C. De La Parra, and A. Kumar, "HTTM: Head-wise
  temporal token merging for faster VGGT," in *Proc. IEEE/CVF CVPR*, 2026, pp. 26379–26388,
  arXiv:2511.21317. (The page numbers came from a citing paper. Check them on IEEE Xplore.)
- **[24] LMSA**: S. Mahdi, F. B. Salim, K. M. J. Sami, and R. B. Rabbani, "Layer-matched sparse
  attention for low-redundancy 3D reconstruction," 2026, arXiv:2611.23554. (In some layers it
  uses shared hub keys.)

## Should cite (reference frame and the VGGT family)

- **[28] π³**: Y. Wang, J. Zhou, H. Zhu, W. Chang, Y. Zhou, Z. Li, J. Chen, J. Pang, C. Shen, and
  T. He, "π³: Permutation-equivariant visual geometry learning," in *Proc. Int. Conf. Learn.
  Represent. (ICLR)*, 2026, arXiv:2507.13347. This model has no reference frame. Reviewers will
  ask whether our findings carry over to it.
- **[29] VGGT-Ω**: J. Wang, M. Chen, J. Schönberger, S. Zhang, P. Labatut, et al., "VGGT-Ω," in
  *Proc. IEEE/CVF CVPR*, 2026, pp. 21486–21499. (Complete the author list from the PDF.)

## IEEE journal papers on VGGT

The search on 2026-12-19 found no paper on VGGT in an IEEE journal (TVCG, TPAMI, TIP, RA-L).
The VGGT papers on IEEE Xplore are all IEEE/CVF CVPR proceedings: VGGT 2025, VGGT-Ω, HTTM,
HeSS and LiteVGGT 2026.
