#!/usr/bin/env bash
# GPU jobs for the new paper figures and the long-sequence experiment (see
# release_work/handoff_2026-12-19/TODO_RUNS.md). Run on the A6000 server from the repo root:
#
#   bash scripts/run_figure_jobs.sh check        # show what will run, run nothing
#   bash scripts/run_figure_jobs.sh qualitative  # Fig. trajectories + CO3D depth/points (~1 h)
#   bash scripts/run_figure_jobs.sh configs      # list config names in the result JSONs
#   bash scripts/run_figure_jobs.sh paired       # per-sequence paired plots (no GPU)
#   bash scripts/run_figure_jobs.sh scaling      # fp32 speed vs S curve (~3 h)
#   bash scripts/run_figure_jobs.sh long         # 200/500-frame accuracy (~1 day); 1000 does not fit in 48 GB
#
# Edit the paths below first. POSE_* must equal "pose_convention.chosen" in each
# dataset's S=48 result JSON (python -c "import json;print(json.load(open(F))['pose_convention'])").
set -euo pipefail
cd "$(dirname "$0")/.."

DATA=${DATA:-$HOME/public/suvan_data}
RES=${RES:-results/cosa_v2}               # where the S=48 / CO3D JSONs of the paper are
OUT_FIG=${OUT_FIG:-release_work/handoff_2026-12-19/figures}

TARTAN_SEQ=${TARTAN_SEQ:-$DATA/tartanair_seqs/CHANGE_ME}   # one 48-frame clip with a visible failure
TUM_SEQ=${TUM_SEQ:-$DATA/tum_seqs/tum/CHANGE_ME}
CO3D_SEQ=${CO3D_SEQ:-co3d-main/hotdog/CHANGE_ME}          # hotdog is not rotationally symmetric
# conventions of the existing S=48 clips (from results/cosa_v2/scenes/*.json)
POSE_TARTAN=${POSE_TARTAN:-w2c_ned}
POSE_TUM=${POSE_TUM:-w2c}
POSE_7S=${POSE_7S:-w2c}
# the long clips from prepare_long_clips.py store raw camera-to-world poses: let dense VGGT pick
POSE_LONG=${POSE_LONG:-auto}
# name of the shifted six-frame set in the S=48 shared JSONs (check with the "configs" command)
SHIFT48=${SHIFT48:-shared:k6+anchor@4}

# raw datasets for the long clips
TUM_RAW=${TUM_RAW:-$DATA/tum}
SEVEN_RAW=${SEVEN_RAW:-$DATA/7scenes}
TARTAN_RAW=${TARTAN_RAW:-$DATA/tartanair_raw}   # extracted *_Easy_image_left.zip

MODE=${1:-check}

case "$MODE" in
check)
    for p in "$TARTAN_SEQ" "$TUM_SEQ" "$CO3D_SEQ" "$TUM_RAW" "$SEVEN_RAW" "$TARTAN_RAW"; do
        [ -e "$p" ] && echo "ok       $p" || echo "MISSING  $p"
    done
    ls "$RES" 2>/dev/null | head -50 || echo "MISSING  $RES"
    ;;

qualitative)
    python -u scripts/dump_qualitative.py --scene-dir "$TARTAN_SEQ" --pose-convention "$POSE_TARTAN" \
        --out results/qualitative/tartanair
    python -u scripts/dump_qualitative.py --scene-dir "$TUM_SEQ" --pose-convention "$POSE_TUM" \
        --out results/qualitative/tum
    python -u scripts/dump_qualitative.py --co3d-sequence "$CO3D_SEQ" --num-views 72 \
        --out results/qualitative/co3d_hotdog
    for d in tartanair tum co3d_hotdog; do
        python scripts/figures/plot_trajectories.py results/qualitative/$d --out "$OUT_FIG" \
            --name fig_traj_$d --configs dense,uniform,uniform+anchor,shared:k6,shared:k6+anchor@half
    done
    python scripts/figures/plot_co3d_qualitative.py results/qualitative/co3d_hotdog --out "$OUT_FIG" \
        --configs dense,uniform,uniform+anchor,shared:k6,shared:k6+anchor@half
    ;;

paired)
    # S=48 shared/DPP/per-query runs were separate runs on the same sequences: merge them.
    S="$RES/baselines"; G="$RES/scenes"
    python scripts/figures/plot_paired_deltas.py \
        --dataset "TartanAir=$S/tartanair_shared.json+$S/tartanair_blaze.json+$G/tartanair.json" \
        --dataset "TUM=$S/tum_shared.json+$S/tum_blaze.json+$G/tum.json" \
        --dataset "7-Scenes=$S/sevenscenes_shared.json+$S/sevenscenes_blaze.json+$G/sevenscenes.json" \
        --dataset "RealEstate10K=$S/re10k_shared.json+$S/re10k_blaze.json+$G/re10k.json" \
        --dataset "CO3D bottle=$RES/shared20_bottle.json" \
        --pairs "shared:k6/uniform+anchor,shared:k6/blaze:k6,shared:k6/$SHIFT48" \
        --alias "RealEstate10K:$SHIFT48=shared:k6+anchor@2" \
        --alias "CO3D bottle:$SHIFT48=shared:k6+anchor@6" \
        --metric auc30 --out "$OUT_FIG" --name fig_paired_shared
    python scripts/figures/plot_paired_deltas.py \
        --dataset "TartanAir=$G/tartanair.json" --dataset "TUM=$G/tum.json" \
        --dataset "7-Scenes=$G/sevenscenes.json" --dataset "RealEstate10K=$G/re10k.json" \
        --dataset "CO3D bottle=$RES/anchor20_bottle.json+$RES/anchormid20_bottle.json+$RES/graphs20_bottle.json" \
        --pairs "uniform+anchor/uniform,uniform+anchor/uniform+anchor@mid" \
        --metric auc30 --out "$OUT_FIG" --name fig_paired_anchor
    ;;

configs)
    # config names inside each result JSON (to check SHIFT48 and the aliases)
    for f in $RES/baselines/*_shared.json $RES/shared20_bottle.json $RES/scenes/*.json; do
        python -c "import json,sys;d=json.load(open(sys.argv[1]));s=next(iter(d['sequences'].values()));print(sys.argv[1], sorted(s['configurations']))" "$f"
    done
    ;;

scaling)
    python -u scripts/run_long_sequences.py --dataset-dir "$DATA/tum_long500" --name tum \
        --frames 8,16,24,32,48,72,96,128 --max-sequences 2 --dtype fp32 --keep-all-layers \
        --timing-only --configs dense,uniform+anchor,shared:k6,blaze:k6 \
        --output results/long/scaling_fp32.json
    python scripts/figures/plot_scaling.py results/long/scaling_fp32.json --out "$OUT_FIG" \
        --configs dense,uniform+anchor,shared:k6,blaze:k6 --name fig_scaling_fp32
    ;;

long)
    python scripts/prepare_long_clips.py --dataset tum --root "$TUM_RAW" --num-frames 500 --out "$DATA/tum_long500"
    python scripts/prepare_long_clips.py --dataset 7scenes --root "$SEVEN_RAW" --num-frames 500 --out "$DATA/7scenes_long500" || true
    python scripts/prepare_long_clips.py --dataset tartanair --root "$TARTAN_RAW" --num-frames 500 --out "$DATA/tartanair_long500" || true
    python -u scripts/run_long_sequences.py --dataset-dir "$DATA/tum_long500" --name tum --self-test \
        --frames 200,500 --max-sequences 9 --pose-convention "$POSE_LONG" --output results/long/tum.json
    python -u scripts/run_long_sequences.py --dataset-dir "$DATA/7scenes_long500" --name 7scenes \
        --frames 200,500 --max-sequences 7 --pose-convention "$POSE_LONG" --output results/long/7scenes.json || echo "skip 7scenes: no long clips"
    python -u scripts/run_long_sequences.py --dataset-dir "$DATA/tartanair_long500" --name tartanair \
        --frames 200,500 --max-sequences 10 --pose-convention "$POSE_LONG" --output results/long/tartanair.json || echo "skip tartanair: no long clips"
    # paired tests per frame count: split each JSON into one file per S first
    for f in tum 7scenes tartanair; do
        python - "$f" <<'PY'
import json, sys
f = sys.argv[1]
d = json.load(open(f"results/long/{f}.json"))
for S in d["frames"]:
    seqs = {k: v for k, v in d["sequences"].items() if v["n_images"] == S}
    json.dump({**d, "sequences": seqs}, open(f"results/long/{f}_S{S}.json", "w"))
PY
        for S in 200 500; do
            echo "== $f S=$S"
            python scripts/paired_stats.py results/long/${f}_S$S.json --pairs \
                "shared:k16/blaze:k16,shared:k16/shared:k16+anchor@half,shared:k16/uniform+anchor,blaze:k16/blaze:k16+anchor@mid,shared:k32/dense" || true
        done
    done
    python scripts/figures/plot_scaling.py results/long/tum.json results/long/7scenes.json results/long/tartanair.json \
        --out "$OUT_FIG" --name fig_scaling_long
    ;;

*)
    echo "unknown mode $MODE"; exit 1 ;;
esac
