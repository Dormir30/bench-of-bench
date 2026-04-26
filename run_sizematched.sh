#!/usr/bin/env bash
# Mid-cost replication: size-matched 3 families × 5 seeds.
#
# Prerequisites:
#   1. Pick a working 3rd family via:
#        python probe_models.py --size-matched
#   2. Edit config_sizematched.yaml F_C.model to an OK slug
#   3. Re-run `python probe_models.py --only-config --config config_sizematched.yaml`
#      to verify all three are OK.
#
# Then this script does the full replication.
set -euo pipefail

CONFIG="${1:-config_sizematched.yaml}"
OUT_ROOT="${2:-results}"
SEEDS=(0 1 2 3 4)

if [[ -z "${OPENROUTER_API_KEY:-}" ]]; then
    echo "ERR: OPENROUTER_API_KEY not set" >&2
    exit 2
fi

if [[ ! -f "$CONFIG" ]]; then
    echo "ERR: config not found: $CONFIG" >&2
    exit 2
fi

# Sanity-check all models in the config actually respond, before burning cost
echo "[sizematched] verifying all 3 family endpoints..."
python probe_models.py --only-config --config "$CONFIG" || {
    echo "ERR: at least one model in $CONFIG is unreachable. Fix it before running."
    exit 2
}

echo "[sizematched] config = $CONFIG"
echo "[sizematched] seeds  = ${SEEDS[*]}"
echo "[sizematched] output = $OUT_ROOT/sizematched_s{seed}/"

for S in "${SEEDS[@]}"; do
    OUT="$OUT_ROOT/sizematched_s${S}"
    if [[ -s "$OUT/ranking_agg.csv" ]]; then
        echo "[sizematched] seed=$S already has ranking_agg.csv, skipping"
        continue
    fi
    echo "=========================================="
    echo "[sizematched] seed=$S  ->  $OUT"
    echo "=========================================="
    python run_pilot.py \
        --config "$CONFIG" \
        --out-dir "$OUT" \
        --seed "$S" \
        --verbose
done

echo
echo "[sizematched] aggregating across seeds ..."
python aggregate_seeds.py \
    --in-glob "$OUT_ROOT/sizematched_s*" \
    --out-dir "$OUT_ROOT/sizematched_agg"

echo
echo "[sizematched] -> $OUT_ROOT/sizematched_agg/"
echo "[sizematched] done."
