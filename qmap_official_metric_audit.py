import json
from pathlib import Path

import numpy as np
import pandas as pd

from qmap import QMAPBenchmark

ROOT = Path("results/qmap")

ENDPOINTS = {
    "ecoli": "Escherichia coli",
    "saureus": "Staphylococcus aureus",
    "paeruginosa": "Pseudomonas aeruginosa",
    "hc50": "hc50"
}

METRIC_MAPPING = {
    "Pearson_R": "pearson",
    "Spearman_R": "spearman",
    "Kendall_Tau": "kendalls_tau",
    "RMSE": "rmse",
    "MAE": "mae",
    "R2": "r2"
}

results = []

for fold in range(5):

    print(f"\n{'='*65}")
    print(f"OFFICIAL QMAP EVALUATION: FOLD {fold}")
    print(f"{'='*65}")

    benchmark = QMAPBenchmark(split=fold)

    samples = benchmark.samples

    sample_index = {
        str(sample.id): i
        for i, sample in enumerate(samples)
    }

    assert len(sample_index) == len(samples)

    for endpoint, property_name in ENDPOINTS.items():

        print(f"\nEndpoint: {endpoint}")

        folder = ROOT / endpoint / f"fold_{fold}"

        prediction_file = folder / "test_predictions.csv"
        metrics_file = folder / "metrics.json"

        assert prediction_file.exists()
        assert metrics_file.exists()

        df = pd.read_csv(
            prediction_file,
            dtype={"id": str, "sequence": str}
        )

        assert df["id"].is_unique
        assert np.isfinite(
            df["y_pred_log10"].to_numpy(dtype=float)
        ).all()

        # Identify official samples with an available target.
        expected_ids = set()

        for sample in samples:

            if endpoint == "hc50":
                target = sample.hc50
            else:
                target = sample.targets.get(property_name)

            if target is None:
                continue

            if np.isfinite(float(target.consensus)):
                expected_ids.add(str(sample.id))

        actual_ids = set(df["id"])

        # Verify exact annotation coverage.
        assert actual_ids == expected_ids, (
            f"ID mismatch for fold {fold}, {endpoint}: "
            f"missing={len(expected_ids - actual_ids)}, "
            f"extra={len(actual_ids - expected_ids)}"
        )

        # Reconstruct predictions in official benchmark order.
        predictions = [{} for _ in samples]

        for row in df.itertuples(index=False):

            idx = sample_index[row.id]
            sample = samples[idx]

            assert sample.sequence == row.sequence, (
                f"Sequence mismatch for ID {row.id}"
            )

            predictions[idx][property_name] = float(
                row.y_pred_log10
            )

        # Official QMAP evaluation.
        official = benchmark.compute_metrics(
            predictions,
            log=True,
            mean_metrics=False
        )

        assert property_name in official

        official_metric = official[property_name]

        with open(metrics_file) as f:
            local = json.load(f)["test"]

        row = {
            "Fold": fold,
            "Endpoint": endpoint,
            "Samples": len(df)
        }

        print("Official samples:", len(df))

        for local_name, official_name in METRIC_MAPPING.items():

            official_value = float(
                getattr(official_metric, official_name)
            )

            local_value = float(local[local_name])

            difference = abs(official_value - local_value)

            assert np.isclose(
                official_value,
                local_value,
                rtol=1e-9,
                atol=1e-10
            ), (
                f"Metric mismatch: {endpoint}, fold {fold}, "
                f"{local_name}: local={local_value}, "
                f"official={official_value}"
            )

            row[local_name] = official_value

        results.append(row)

        print("Official QMAP metrics: VERIFIED")

# Save consolidated audit
output = ROOT / "official_metric_audit.csv"

result_df = pd.DataFrame(results)

result_df.to_csv(output, index=False)

assert len(result_df) == 20

print("\n" + "="*65)
print("OFFICIAL QMAP METRIC AUDIT COMPLETED")
print("="*65)

print("Evaluations verified:", len(result_df))
print("Failed evaluations: 0")
print("Saved:", output)

print("\nOfficial QMAP test results:")
print(result_df.to_string(index=False))
