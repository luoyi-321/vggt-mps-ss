#!/usr/bin/env bash
# Run the frame-graph / anchor ablation on several CO3D categories.
#
# Categories are looked up under DATA_ROOTS (a category is a folder that holds
# frame_annotations.jgz plus sequence folders with images/), symlinked into
# co3d-main/, and run one after another. Each category writes its own JSON, and
# rerunning skips finished sequences, so the script can be restarted after a crash.
#
#   bash scripts/run_categories.sh check            # list usable categories, run nothing
#   bash scripts/run_categories.sh run              # run every usable category
#   CATEGORIES="hydrant teddybear" bash scripts/run_categories.sh run
#
# Environment overrides: DATA_ROOTS, CATEGORIES, MAX_SEQUENCES (10), NUM_VIEWS (72),
# MASK_TYPES, OUT_DIR (results/cosa_v2/categories), SKIP (bottle).
set -euo pipefail

cd "$(dirname "$0")/.."
DATA_ROOTS=${DATA_ROOTS:-"$HOME/public/suvan_data/co3d $HOME/public/suvan_data/co3d_g5"}
MAX_SEQUENCES=${MAX_SEQUENCES:-10}
NUM_VIEWS=${NUM_VIEWS:-72}
MASK_TYPES=${MASK_TYPES:-"uniform,uniform+anchor,uniform+anchor@mid,covisibility,covisibility+anchor,random"}
OUT_DIR=${OUT_DIR:-results/cosa_v2/categories}
SKIP=${SKIP:-"bottle"}
MODE=${1:-check}

# Print "category<TAB>path<TAB>sequences" for every usable category (first root wins).
discover() {
    local seen=" "
    for root in $DATA_ROOTS; do
        [ -d "$root" ] || continue
        while IFS= read -r ann; do
            dir=$(dirname "$ann")
            cat=$(basename "$dir")
            case "$seen" in *" $cat "*) continue ;; esac
            n=$(find -L "$dir" -mindepth 2 -maxdepth 2 -type d -name images | wc -l)
            d=$(find -L "$dir" -mindepth 2 -maxdepth 2 -type d -name depths | wc -l)
            [ "$n" -gt 0 ] || continue
            seen="$seen$cat "
            printf '%s\t%s\t%s\t%s\n' "$cat" "$dir" "$n" "$d"
        done < <(find -L "$root" -maxdepth 3 -name frame_annotations.jgz 2>/dev/null | sort)
    done
}

FOUND=()
while IFS= read -r row; do FOUND+=("$row"); done < <(discover)
if [ ${#FOUND[@]} -eq 0 ]; then
    echo "No CO3D categories found under: $DATA_ROOTS" >&2
    echo "Show the layout with: find $DATA_ROOTS -maxdepth 3 | head -50" >&2
    exit 1
fi

printf '%-16s %6s %6s  %s\n' category seqs depths path
for row in "${FOUND[@]}"; do
    IFS=$'\t' read -r cat dir n d <<< "$row"
    printf '%-16s %6s %6s  %s\n' "$cat" "$n" "$d" "$dir"
done
[ "$MODE" = run ] || { echo; echo "Check only. Start with: bash scripts/run_categories.sh run"; exit 0; }

python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" \
    || { echo "No GPU visible (restart the container if nvidia-smi fails)." >&2; exit 2; }

mkdir -p co3d-main "$OUT_DIR"
for row in "${FOUND[@]}"; do
    IFS=$'\t' read -r cat dir n d <<< "$row"
    if [ -n "${CATEGORIES:-}" ] && [[ " $CATEGORIES " != *" $cat "* ]]; then continue; fi
    if [[ " $SKIP " == *" $cat "* ]]; then continue; fi
    if [ "$d" -eq 0 ]; then echo "skip $cat: no depths/ folders (no GT depth)"; continue; fi
    if [ ! -e "co3d-main/$cat" ]; then
        ln -s "$dir" "co3d-main/$cat"
    elif [ ! -L "co3d-main/$cat" ]; then
        echo "note: co3d-main/$cat already exists as a real folder; using it"
    fi
    echo "════ $cat ($n sequences, using up to $MAX_SEQUENCES) ════"
    python -u scripts/run_ablations.py --ablation mask_type --co3d-category "$cat" \
        --multi-sequence --max-sequences "$MAX_SEQUENCES" --num-views "$NUM_VIEWS" \
        --runs 1 --k-values 3 --mask-types "$MASK_TYPES" \
        --output "$OUT_DIR/${cat}.json" 2>&1 | tee -a "$OUT_DIR/${cat}.log" \
        || echo "⚠️  $cat failed (see $OUT_DIR/${cat}.log); continuing"
done

echo
echo "All categories done. Summary per category:"
for f in "$OUT_DIR"/*.json; do
    [ -e "$f" ] || continue
    echo "──── $(basename "$f" .json)"
    python scripts/paired_stats.py "$f" --ref "" \
        --pairs "uniform+anchor/uniform,uniform+anchor/uniform+anchor@mid,covisibility+anchor/covisibility,uniform+anchor/dense"
done
