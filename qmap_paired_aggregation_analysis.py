import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path("results/qmap_aggregation")

df = pd.read_csv(
    ROOT / "official_aggregation_audit.csv"
)

ENDPOINTS = [
    "ecoli",
    "saureus",
    "paeruginosa",
    "hc50"
]

BASELINES = [
    "Uniform average",
    "Optimized weighted average"
]

METHOD = "PepMetaStack (Ridge)"

fold_results = []
summary = []

for endpoint in ENDPOINTS:

    subset = df[df["Endpoint"] == endpoint]

    ridge = (
        subset[subset["Method"] == METHOD]
        .set_index("Fold")["RMSE"]
        .sort_index()
    )

    assert len(ridge) == 5

    for baseline in BASELINES:

        reference = (
            subset[subset["Method"] == baseline]
            .set_index("Fold")["RMSE"]
            .sort_index()
        )

        assert len(reference) == 5

        # Positive means Ridge has lower RMSE.
        improvement = reference - ridge

        wins = int((improvement > 1e-12).sum())
        losses = int((improvement < -1e-12).sum())
        ties = 5 - wins - losses

        for fold in range(5):

            fold_results.append({
                "Endpoint": endpoint,
                "Fold": fold,
                "Baseline": baseline,
                "Baseline_RMSE": reference.loc[fold],
                "Ridge_RMSE": ridge.loc[fold],
                "RMSE_improvement": improvement.loc[fold]
            })

        summary.append({
            "Endpoint": endpoint,
            "Comparison": baseline,
            "Ridge_wins": wins,
            "Ridge_losses": losses,
            "Ties": ties,
            "Mean_RMSE_improvement": improvement.mean(),
            "SD_RMSE_improvement": improvement.std(ddof=1)
        })

fold_df = pd.DataFrame(fold_results)
summary_df = pd.DataFrame(summary)

fold_df.to_csv(
    ROOT / "paired_rmse_fold_results.csv",
    index=False
)

summary_df.to_csv(
    ROOT / "paired_rmse_summary.csv",
    index=False
)

print("\nFOLD-WISE PAIRED RMSE DIFFERENCES")
print(fold_df.to_string(index=False, float_format="%.6f"))

print("\nSUMMARY: POSITIVE VALUES FAVOR PEPMETASTACK")
print(summary_df.to_string(index=False, float_format="%.6f"))

print("\nSaved:")
print(ROOT / "paired_rmse_fold_results.csv")
print(ROOT / "paired_rmse_summary.csv")

print("\nPaired RMSE analysis completed.")
