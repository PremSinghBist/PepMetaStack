#!/usr/bin/env bash

set -uo pipefail

cd "$(dirname "$0")"

PYTHON="${PYTHON:-python}"
EVALUATION_SCRIPT="qmap_fold_evaluation.py"

if [[ ! -f "$EVALUATION_SCRIPT" ]]; then
    echo "ERROR: $EVALUATION_SCRIPT not found."
    exit 1
fi

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="logs/qmap_batch/${TIMESTAMP}"

mkdir -p "$LOG_DIR"

SUMMARY="${LOG_DIR}/summary.tsv"

printf "Fold\tEndpoint\tStatus\n" > "$SUMMARY"

ENDPOINTS=(
    ecoli
    saureus
    paeruginosa
    hc50
)

TOTAL=0
COMPLETED=0
SKIPPED=0
FAILED=0

declare -a FAILED_RUNS=()

validate_results() {
    "$PYTHON" - "$1" "$2" "$3" "$4" <<'PY'
import json
import csv
import math
import sys

metrics_path, predictions_path, fold, endpoint = sys.argv[1:]

with open(metrics_path) as f:
    result = json.load(f)

assert result["fold"] == int(fold)
assert result["endpoint"] == endpoint

required = [
    "Pearson_R",
    "Spearman_R",
    "Kendall_Tau",
    "RMSE",
    "MAE",
    "R2"
]

for split in ["validation", "test"]:
    metrics = result[split]

    for key in required:
        assert key in metrics
        assert math.isfinite(float(metrics[key]))

assert math.isfinite(float(result["ridge_alpha"]))

with open(predictions_path) as f:
    reader = csv.DictReader(f)
    assert reader.fieldnames is not None
    assert len(list(reader)) > 0
PY
}


echo "======================================================"
echo "       QMAP COMPLETE BENCHMARK EXECUTION"
echo "======================================================"
echo "Endpoints: ${ENDPOINTS[*]}"
echo "Folds: 0-4"
echo "Execution: Sequential"
echo "Logs: $LOG_DIR"
echo "======================================================"

for fold in 0 1 2 3 4; do

    for endpoint in "${ENDPOINTS[@]}"; do

        TOTAL=$((TOTAL + 1))

        OUTPUT="results/qmap/${endpoint}/fold_${fold}"

        METRICS="${OUTPUT}/metrics.json"
        PREDICTIONS="${OUTPUT}/test_predictions.csv"

        echo
        echo "======================================================"
        echo "Fold ${fold} | ${endpoint}"
        echo "Progress: ${TOTAL}/20"
        echo "======================================================"

        # Skip previously completed and validated experiments.
        if [[ -s "$METRICS" && -s "$PREDICTIONS" ]] &&
           validate_results "$METRICS" "$PREDICTIONS" "$fold" "$endpoint"
        then
            echo "SKIPPED: Existing results validated."

            SKIPPED=$((SKIPPED + 1))
            printf "%s\t%s\tSKIPPED\n" \
                "$fold" "$endpoint" >> "$SUMMARY"

            continue
        fi

        RUN_LOG="${LOG_DIR}/fold_${fold}_${endpoint}.log"

        echo "Starting evaluation..."
        echo "Log: $RUN_LOG"

        # Runs synchronously. The next experiment starts only
        # after the current experiment finishes.

        if "$PYTHON" "$EVALUATION_SCRIPT" \
            --fold "$fold" \
            --endpoint "$endpoint" \
            2>&1 | tee "$RUN_LOG"
        then

            if validate_results \
                "$METRICS" "$PREDICTIONS" "$fold" "$endpoint"
            then
                echo "SUCCESS: Results validated."

                COMPLETED=$((COMPLETED + 1))

                printf "%s\t%s\tCOMPLETED\n" \
                    "$fold" "$endpoint" >> "$SUMMARY"

            else
                echo "FAILED: Output validation unsuccessful."

                FAILED=$((FAILED + 1))
                FAILED_RUNS+=("Fold ${fold} ${endpoint}")

                printf "%s\t%s\tFAILED_VALIDATION\n" \
                    "$fold" "$endpoint" >> "$SUMMARY"
            fi

        else

            echo "FAILED: Evaluation process returned an error."

            FAILED=$((FAILED + 1))
            FAILED_RUNS+=("Fold ${fold} ${endpoint}")

            printf "%s\t%s\tFAILED_EXECUTION\n" \
                "$fold" "$endpoint" >> "$SUMMARY"

        fi

    done

done

echo
echo "======================================================"
echo "          QMAP BENCHMARK EXECUTION SUMMARY"
echo "======================================================"

echo "Total combinations : $TOTAL"
echo "Newly completed    : $COMPLETED"
echo "Previously complete: $SKIPPED"
echo "Failed             : $FAILED"

echo
echo "Execution summary:"
cat "$SUMMARY"

if [[ ${#FAILED_RUNS[@]} -gt 0 ]]; then

    echo
    echo "Failed experiments:"

    for item in "${FAILED_RUNS[@]}"; do
        echo "  - $item"
    done

    echo
    echo "Please rerun the script after resolving failures."
    exit 1
fi

echo
echo "ALL 20 QMAP EVALUATIONS ARE COMPLETE."
echo "All result files passed validation."
echo "Logs saved under: $LOG_DIR"
