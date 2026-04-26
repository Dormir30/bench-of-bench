#!/usr/bin/env bash
# Minimum-cost replication: 5 seeds of the default (current) config.
#
# Produces:
#   results/real_pilot_s0/   ...   results/real_pilot_s4/
#
# Then aggregate_seeds.py combines them into bootstrap-CI arm-level metrics.
#
# Cost: ~USD 25-100, ~2.5-7.5 wall-hours (5 × one pilot run).
# Any seed can be restarted independently on failure — outputs are seed-isolated.
set -euo pipefail

CONFIG="${1:-config.yaml}"
OUT_ROOT="${2:-results}"
SEEDS=(0 1 2 3 4)

if [[ -z "${OPENROUTER_API_KEY:-}" ]]; then
    echo "ERR: OPENROUTER_API_KEY not set" >&2
    exit 2
fi

echo "[replicates] config = $CONFIG"
echo "[replicates] seeds  = ${SEEDS[*]}"
echo "[replicates] output = $OUT_ROOT/real_pilot_s{seed}/"

for S in "${SEEDS[@]}"; do
    OUT="$OUT_ROOT/real_pilot_s${S}"
    if [[ -s "$OUT/ranking_agg.csv" ]]; then
        echo "[replicates] seed=$S already has ranking_agg.csv, skipping"
        continue
    fi
    echo "=========================================="
    echo "[replicates] seed=$S  ->  $OUT"
    echo "=========================================="
    python run_pilot.py \
        --config "$CONFIG" \
        --out-dir "$OUT" \
        --seed "$S" \
        --verbose
done

echo
echo "[replicates] all seeds done. aggregating ..."
python aggregate_seeds.py \
    --in-glob "$OUT_ROOT/real_pilot_s*" \
    --out-dir "$OUT_ROOT/real_pilot_agg"

echo
echo "[replicates] aggregation -> $OUT_ROOT/real_pilot_agg/"
echo "[replicates] done."
