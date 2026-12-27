import numpy as np
import pandas as pd
from pathlib import Path

from qmap import QMAPBenchmark

ROOT = Path("external/QMAP/eval_prev_works")
OUTPUT = Path("results/qmap_baseline_comparison")

OUTPUT.mkdir(parents=True, exist_ok=True)

BASELINES = {
    "E. coli": {
        "BERT-AmPEP60": ROOT / "AMP_regression_EC_SA/results/full.csv",
        "Witten": ROOT / "Antimicrobial-Peptides/results/full.csv",
        "ESM2 Linear": ROOT / "Linear/results/full.csv",
    },
    "HC50": {
        "ESM2 HemoLinear": ROOT / "HemoLinear/results/full.csv",
    }
}

METRICS = {
    "Pearson_R": "pearson",
    "Spearman_R": "spearman",
    "Kendall_Tau": "kendalls_tau",
    "RMSE": "rmse",
    "MAE": "mae",
    "R2": "r2",
    "MSE": "mse",
}

results = []

for endpoint in ["E. coli", "HC50"]:

    for fold in range(5):

        print(f"\n{'='*65}")
        print(f"Endpoint: {endpoint} | Fold: {fold}")
        print(f"{'='*65}")

        # Reconstruct the exact QMAP baseline filtering.
        benchmark = QMAPBenchmark(split=fold)

        if endpoint == "E. coli":
            benchmark = benchmark.with_bacterial_targets(
                ["Escherichia coli"]
            )
            property_name = "Escherichia coli"
            pep_endpoint = "ecoli"
            prediction_column = "y_pred_log10"
        else:
            benchmark = benchmark.with_hc50()
            property_name = "hc50"
            pep_endpoint = "hc50"
            prediction_column = "y_pred_log10"

        benchmark = (
            benchmark
            .with_canonical_only()
            .with_l_aa_only()
            .with_terminal_modification(False, False)
            .with_length_range(None, 100)
        )

        # Load full QMAP PepMetaStack predictions.
        pred_path = (
            Path("results/qmap")
            / pep_endpoint
            / f"fold_{fold}"
            / "test_predictions.csv"
        )

        predictions_df = pd.read_csv(
            pred_path,
            dtype={"id": str, "sequence": str}
        )

        assert predictions_df["id"].is_unique

        pred_map = dict(zip(
            predictions_df["id"],
            predictions_df[prediction_column]
        ))

        sequence_map = dict(zip(
            predictions_df["id"],
            predictions_df["sequence"]
        ))

        official_predictions = []

        for sample in benchmark.samples:

            sid = str(sample.id)

            assert sid in pred_map, (
                f"Missing PepMetaStack prediction: {sid}"
            )

            assert sequence_map[sid] == sample.sequence, (
                f"Sequence mismatch: {sid}"
            )

            key = (
                "Escherichia coli"
                if endpoint == "E. coli"
                else "hc50"
            )

            official_predictions.append({
                key: float(pred_map[sid])
            })

        # Evaluate PepMetaStack using official QMAP metrics.
        pep_metrics = benchmark.compute_metrics(
            official_predictions,
            log=True,
            mean_metrics=False
        )[property_name]

        n = len(benchmark)

        print("Matched official test samples:", n)
        print("PepMetaStack: VERIFIED")

        results.append({
            "Endpoint": endpoint,
            "Fold": fold,
            "Method": "PepMetaStack",
            "Samples": n,
            **{
                metric: float(getattr(pep_metrics, attr))
                for metric, attr in METRICS.items()
            }
        })

        # Load existing official QMAP baseline metrics.
        for method, path in BASELINES[endpoint].items():

            baseline_df = pd.read_csv(path)

            assert len(baseline_df) == 5

            row = baseline_df.iloc[fold]

            assert int(row["n"]) == n, (
                f"Sample count mismatch: {method}, fold {fold}"
            )

            results.append({
                "Endpoint": endpoint,
                "Fold": fold,
                "Method": method,
                "Samples": n,
                **{
                    metric: float(row[attr])
                    for metric, attr in METRICS.items()
                }
            })

            print(f"{method}: sample coverage VERIFIED")

# Save fold-level results.
result_df = pd.DataFrame(results)

result_df.to_csv(
    OUTPUT / "matched_fold_results.csv",
    index=False
)

# Five-fold mean and sample SD.
summary = (
    result_df
    .groupby(["Endpoint", "Method"])[list(METRICS)]
    .agg(["mean", "std"])
)

summary.to_csv(
    OUTPUT / "matched_fivefold_summary.csv"
)

print("\n" + "="*65)
print("MATCHED BASELINE COMPARISON COMPLETED")
print("="*65)

print(result_df.to_string(index=False))

print("\nFive-fold summary:")
print(summary.to_string())

print("\nSaved:")
print(OUTPUT / "matched_fold_results.csv")
print(OUTPUT / "matched_fivefold_summary.csv")
