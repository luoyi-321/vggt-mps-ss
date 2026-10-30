#!/bin/bash
# =============================================================================
# CoSA V2 experiments on CO3D (CUDA server, e.g. RunPod)
# =============================================================================
# Uses the paper-aligned implementation (vggt_mps.cosa_v2): DINOv2 CLS top-k
# graph, all 24 global layers, measured sparsity, CUDA peak memory, and
# CO3D GT depth decoded as float16 x scale_adjustment with VGGT crop alignment.
#
# Usage:
#   bash scripts/run_cosa_v2_experiments.sh
#   CATEGORIES="tv hotdog" NUM_VIEWS=32 RUNS=3 bash scripts/run_cosa_v2_experiments.sh
#
# Expects co3d-main/<category>/frame_annotations.jgz and sequence folders with
# images/, depths/ and depth_masks/.
# =============================================================================

set -e

CATEGORIES="${CATEGORIES:-skateboard tv hotdog}"
NUM_VIEWS="${NUM_VIEWS:-24}"         # must be > k + 1 or the graph is dense
MAX_SEQUENCES="${MAX_SEQUENCES:-5}"
RUNS="${RUNS:-3}"
K_VALUES="${K_VALUES:-1,2,3,5,8}"
MASK_K="${MASK_K:-3}"
OUT="${OUT:-results/cosa_v2}"

mkdir -p "$OUT"
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print(torch.cuda.get_device_name())"

for CAT in $CATEGORIES; do
    echo "=== $CAT: k-nearest sweep ==="
    python scripts/run_ablations.py --ablation k_nearest \
        --co3d-category "$CAT" --multi-sequence --max-sequences "$MAX_SEQUENCES" \
        --num-views "$NUM_VIEWS" --runs "$RUNS" --k-values "$K_VALUES" \
        --output "$OUT/k_nearest_${CAT}.json"

    echo "=== $CAT: graph baselines at k=$MASK_K ==="
    python scripts/run_ablations.py --ablation mask_type \
        --co3d-category "$CAT" --multi-sequence --max-sequences "$MAX_SEQUENCES" \
        --num-views "$NUM_VIEWS" --runs "$RUNS" --k-values "$MASK_K" \
        --mask-types covisibility,random,sliding_window,uniform \
        --output "$OUT/mask_type_${CAT}.json"
done

echo "=== Scaling (time / peak memory vs number of frames) ==="
FIRST_CAT=$(echo $CATEGORIES | awk '{print $1}')
FIRST_SEQ=$(ls -d co3d-main/"$FIRST_CAT"/*/images | head -1 | xargs dirname)
python scripts/evaluate_vggt.py --scaling --image-dir "$FIRST_SEQ/images" \
    --max-images 8,16,32,64 --k-values 3 --runs "$RUNS" --hardware-info \
    --output "$OUT/scaling.json"

echo "Done. Results in $OUT/"
