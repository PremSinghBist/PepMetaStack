#!/usr/bin/env bash

set -uo pipefail

ENDPOINTS=(ecoli saureus paeruginosa hc50)

LOG_DIR="logs/qmap_aggregation"
mkdir -p "$LOG_DIR"

SUMMARY="$LOG_DIR/summary.tsv"
printf "Fold\tEndpoint\tStatus\n" > "$SUMMARY"

FAILED=0

for fold in 0 1 2 3 4; do
    for endpoint in "${ENDPOINTS[@]}"; do

        OUTPUT="results/qmap_aggregation/${endpoint}/fold_${fold}"

        METRICS="$OUTPUT/comparison_metrics.json"
        PREDICTIONS="$OUTPUT/test_predictions.csv"
        WEIGHTS="$OUTPUT/aggregation_weights.json"

        if [[ -s "$METRICS" && -s "$PREDICTIONS" && -s "$WEIGHTS" ]]; then
            echo "SKIPPED: Fold $fold $endpoint"
            printf "%s\t%s\tSKIPPED\n" "$fold" "$endpoint" >> "$SUMMARY"
            continue
        fi

        echo
        echo "=========================================="
        echo "Fold $fold | $endpoint"
        echo "=========================================="

        LOG="$LOG_DIR/fold_${fold}_${endpoint}.log"

        if python -u qmap_aggregation_comparison.py \
            --fold "$fold" \
            --endpoint "$endpoint" 2>&1 | tee "$LOG"
        then
            if [[ -s "$METRICS" && -s "$PREDICTIONS" && -s "$WEIGHTS" ]]; then
                echo "COMPLETED: Fold $fold $endpoint"
                printf "%s\t%s\tCOMPLETED\n" "$fold" "$endpoint" >> "$SUMMARY"
            else
                echo "FAILED: Missing output files."
                printf "%s\t%s\tFAILED_VALIDATION\n" "$fold" "$endpoint" >> "$SUMMARY"
                FAILED=$((FAILED + 1))
            fi
        else
            echo "FAILED: Fold $fold $endpoint"
            printf "%s\t%s\tFAILED_EXECUTION\n" "$fold" "$endpoint" >> "$SUMMARY"
            FAILED=$((FAILED + 1))
        fi

    done
done

echo
echo "=========================================="
echo "AGGREGATION COMPARISON SUMMARY"
echo "=========================================="

cat "$SUMMARY"

echo "Failed evaluations: $FAILED"

if [[ "$FAILED" -gt 0 ]]; then
    exit 1
fi

echo "All aggregation comparisons completed."
