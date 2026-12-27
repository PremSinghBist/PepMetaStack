import json
from pathlib import Path

import numpy as np
import pandas as pd

from qmap import QMAPBenchmark

ROOT = Path("results/qmap_aggregation")

ENDPOINTS = {
    "ecoli": "Escherichia coli",
    "saureus": "Staphylococcus aureus",
    "paeruginosa": "Pseudomonas aeruginosa",
    "hc50": "hc50"
}

METHODS = {
    "svr": "pred_svr",
    "extra_trees": "pred_extra_trees",
    "hist_gb": "pred_hist_gb",
    "knn": "pred_knn",
    "mlp": "pred_mlp",
    "Uniform average": "pred_uniform_average",
    "Optimized weighted average": "pred_weighted_average",
    "PepMetaStack (Ridge)": "pred_pepmetastack"
}

METRICS = {
    "Pearson_R": "pearson",
    "Spearman_R": "spearman",
    "Kendall_Tau": "kendalls_tau",
    "RMSE": "rmse",
    "MAE": "mae",
    "R2": "r2"
}

audit = []

for fold in range(5):

    print(f"\n{'='*65}")
    print(f"OFFICIAL AGGREGATION AUDIT: FOLD {fold}")
    print(f"{'='*65}")

    benchmark = QMAPBenchmark(split=fold)
    samples = benchmark.samples

    sample_index = {
        str(s.id): i for i, s in enumerate(samples)
    }

    assert len(sample_index) == len(samples)

    for endpoint, property_name in ENDPOINTS.items():

        folder = ROOT / endpoint / f"fold_{fold}"

        prediction_file = folder / "test_predictions.csv"
        metrics_file = folder / "comparison_metrics.json"

        df = pd.read_csv(
            prediction_file,
            dtype={"id": str, "sequence": str}
        )

        with open(metrics_file) as f:
            saved = json.load(f)

        assert df["id"].is_unique

        expected_ids = set()

        for sample in samples:

            target = (
                sample.hc50 if endpoint == "hc50"
                else sample.targets.get(property_name)
            )

            if target is not None:
                if np.isfinite(float(target.consensus)):
                    expected_ids.add(str(sample.id))

        assert set(df["id"]) == expected_ids, (
            f"ID coverage mismatch: fold={fold}, "
            f"endpoint={endpoint}"
        )

        for row in df.itertuples(index=False):

            idx = sample_index[row.id]

            assert samples[idx].sequence == row.sequence

        for method, column in METHODS.items():

            assert column in df.columns

            predictions = [{} for _ in samples]

            for row in df.itertuples(index=False):

                idx = sample_index[row.id]

                predictions[idx][property_name] = float(
                    getattr(row, column)
                )

            official = benchmark.compute_metrics(
                predictions,
                log=True,
                mean_metrics=False
            )[property_name]

            local = saved["test"][method]

            for metric, official_name in METRICS.items():

                official_value = float(
                    getattr(official, official_name)
                )

                tolerance = (
                    1e-5
                    if metric in {"Spearman_R", "Kendall_Tau"}
                    else 1e-10
                )

                assert np.isclose(
                    official_value,
                    float(local[metric]),
                    rtol=1e-9,
                    atol=tolerance
                ), (
                    f"Mismatch: {fold}, {endpoint}, "
                    f"{method}, {metric}"
                )

            audit.append({
                "Fold": fold,
                "Endpoint": endpoint,
                "Method": method,
                "Samples": len(df),
                **{
                    metric: float(
                        getattr(official, official_name)
                    )
                    for metric, official_name in METRICS.items()
                }
            })

            print(f"{endpoint:<14} {method:<30} VERIFIED")

result = pd.DataFrame(audit)

assert len(result) == 160

output = Path("results/qmap_aggregation")
result.to_csv(
    output / "official_aggregation_audit.csv",
    index=False
)

print("\n" + "="*65)
print("OFFICIAL AGGREGATION AUDIT COMPLETED")
print("="*65)
print("Verified evaluations:", len(result))
print("Failed comparisons: 0")
print("Saved:", output / "official_aggregation_audit.csv")
