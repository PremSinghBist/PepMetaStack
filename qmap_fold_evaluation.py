import json
from pathlib import Path

import numpy as np
import pandas as pd

from qmap_data_loader import load_partition
from qmap_train import (
    fit_qmap_stacker,
    predict_qmap_stacker
)
from metrics import Metric

SEED = 42


def evaluate(y_true, predictions):
    return {
        k: float(v)
        for k, v in Metric("RegressionMetrics").compute_metrics(
            y_true, predictions
        ).items()
    }


def run_fold(fold, endpoint):

    print(f"\nQMAP Fold {fold}: {endpoint}")

    train = load_partition(fold, "train", endpoint)
    val = load_partition(fold, "validation", endpoint)
    dev = load_partition(fold, "development", endpoint)
    test = load_partition(fold, "test", endpoint)

    # Verify partition independence
    assert not set(train["groups"]) & set(val["groups"])
    assert not set(dev["groups"]) & set(test["groups"])

    # 1. Development validation
    print("\nTraining on training partition...")

    validation_model = fit_qmap_stacker(
        train["X"], train["y"], train["groups"], SEED
    )

    val_pred = predict_qmap_stacker(
        validation_model, val["X"]
    )

    val_metrics = evaluate(val["y"], val_pred)

    # 2. Final fit on complete development set
    print("\nTraining final development model...")

    final_model = fit_qmap_stacker(
        dev["X"], dev["y"], dev["groups"], SEED
    )

    # 3. Official test evaluation
    print("\nEvaluating official QMAP test set...")

    test_pred = predict_qmap_stacker(
        final_model, test["X"]
    )

    test_metrics = evaluate(test["y"], test_pred)

    # 4. Save results
    output = (
        Path("results/qmap")
        / endpoint
        / f"fold_{fold}"
    )

    output.mkdir(parents=True, exist_ok=True)

    with open(output / "metrics.json", "w") as f:
        json.dump({
            "fold": fold,
            "endpoint": endpoint,
            "validation": val_metrics,
            "test": test_metrics,
            "ridge_alpha": float(
                final_model["meta_learner"].alpha
            )
        }, f, indent=4)

    pd.DataFrame({
        "id": test["ids"],
        "sequence": test["sequences"],
        "y_true_log10": test["y"],
        "y_pred_log10": test_pred
    }).to_csv(
        output / "test_predictions.csv",
        index=False
    )

    coefficients = pd.DataFrame({
        "Base_Model": [
            name for name, _ in final_model["estimators"]
        ],
        "Coefficient": np.asarray(
            final_model["meta_learner"].coef_
        ).ravel()
    })

    coefficients.to_csv(
        output / "meta_weights.csv",
        index=False
    )

    print("\nValidation metrics:")
    print(json.dumps(val_metrics, indent=2))

    print("\nOfficial test metrics:")
    print(json.dumps(test_metrics, indent=2))

    print("\nResults saved to:", output)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument(
        "--endpoint",
        choices=["ecoli", "saureus", "paeruginosa", "hc50"],
        default="ecoli"
    )

    args = parser.parse_args()
    run_fold(args.fold, args.endpoint)
