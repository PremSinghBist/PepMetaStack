import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.optimize import minimize
from sklearn.base import clone

from qmap_data_loader import load_partition
from qmap_train import (
    build_base_estimators,
    generate_oof_predictions
)
from metrics import Metric


SEED = 42


def evaluate(y, predictions):

    return {
        k: float(v)
        for k, v in Metric("RegressionMetrics").compute_metrics(
            y, predictions
        ).items()
    }


def fit_base_models(X, y):

    models = []

    for name, estimator in build_base_estimators(SEED):

        model = clone(estimator)
        model.fit(X, y)

        models.append((name, model))

        print(f"Fitted: {name}")

    return models


def predict_base_models(models, X):

    return np.column_stack([
        model.predict(X)
        for _, model in models
    ])


def fit_weighted_average(oof_predictions, y):

    """Learn nonnegative convex weights from training OOF predictions."""

    n_models = oof_predictions.shape[1]

    def objective(weights):

        residual = oof_predictions @ weights - y
        return np.mean(residual ** 2)

    def gradient(weights):

        residual = oof_predictions @ weights - y

        return (
            2.0 * oof_predictions.T @ residual
            / len(y)
        )

    result = minimize(
        objective,
        x0=np.full(n_models, 1.0 / n_models),
        jac=gradient,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints=[
            {
                "type": "eq",
                "fun": lambda w: np.sum(w) - 1.0,
                "jac": lambda w: np.ones_like(w)
            }
        ],
        options={
            "maxiter": 2000,
            "ftol": 1e-12
        }
    )

    if not result.success:
        raise RuntimeError(
            f"Weighted averaging optimization failed: "
            f"{result.message}"
        )

    weights = np.clip(result.x, 0.0, 1.0)
    weights /= weights.sum()

    assert np.isclose(weights.sum(), 1.0)
    assert np.all(weights >= 0)

    return weights


def run_fold(fold, endpoint):

    print("\n" + "=" * 70)
    print("QMAP AGGREGATION COMPARISON")
    print(f"Fold: {fold} | Endpoint: {endpoint}")
    print("=" * 70)

    train = load_partition(fold, "train", endpoint)
    val = load_partition(fold, "validation", endpoint)
    dev = load_partition(fold, "development", endpoint)
    test = load_partition(fold, "test", endpoint)

    assert not set(train["groups"]) & set(val["groups"])
    assert not set(dev["groups"]) & set(test["groups"])

    names = [
        name for name, _ in build_base_estimators(SEED)
    ]

    # --------------------------------------------------
    # 1. Validation: fit using training partition
    # --------------------------------------------------

    print("\nGenerating training OOF predictions...")

    train_oof = generate_oof_predictions(
        train["X"],
        train["y"],
        train["groups"],
        random_state=SEED,
        verbose=False
    )

    validation_weights = fit_weighted_average(
        train_oof,
        train["y"]
    )

    print("\nFitting individual learners on training data...")

    validation_models = fit_base_models(
        train["X"], train["y"]
    )

    val_base = predict_base_models(
        validation_models,
        val["X"]
    )

    validation_results = {}

    for i, name in enumerate(names):

        validation_results[name] = evaluate(
            val["y"], val_base[:, i]
        )

    val_average = val_base.mean(axis=1)

    validation_results["Uniform average"] = evaluate(
        val["y"], val_average
    )

    val_weighted = val_base @ validation_weights

    validation_results["Optimized weighted average"] = evaluate(
        val["y"], val_weighted
    )

    # Select the best individual learner using validation RMSE.
    best_single = min(
        names,
        key=lambda name: validation_results[name]["RMSE"]
    )

    print("\nValidation-selected best individual learner:")
    print(best_single)

    # --------------------------------------------------
    # 2. Final fitting on complete development partition
    # --------------------------------------------------

    print("\nGenerating development OOF predictions...")

    dev_oof = generate_oof_predictions(
        dev["X"],
        dev["y"],
        dev["groups"],
        random_state=SEED,
        verbose=False
    )

    development_weights = fit_weighted_average(
        dev_oof,
        dev["y"]
    )

    print("\nFitting learners on complete development data...")

    final_models = fit_base_models(
        dev["X"], dev["y"]
    )

    test_base = predict_base_models(
        final_models,
        test["X"]
    )

    # Individual learners
    test_results = {}

    for i, name in enumerate(names):

        test_results[name] = evaluate(
            test["y"], test_base[:, i]
        )

    # Uniform averaging
    test_average = test_base.mean(axis=1)

    test_results["Uniform average"] = evaluate(
        test["y"], test_average
    )

    # Optimized weighted averaging
    test_weighted = test_base @ development_weights

    test_results["Optimized weighted average"] = evaluate(
        test["y"], test_weighted
    )

    # --------------------------------------------------
    # 3. Load previously verified PepMetaStack results
    # --------------------------------------------------

    ridge_dir = (
        Path("results/qmap")
        / endpoint
        / f"fold_{fold}"
    )

    ridge_metrics_path = ridge_dir / "metrics.json"
    ridge_predictions_path = ridge_dir / "test_predictions.csv"

    assert ridge_metrics_path.exists()
    assert ridge_predictions_path.exists()

    with open(ridge_metrics_path) as f:
        ridge_saved_metrics = json.load(f)

    ridge_df = pd.read_csv(
        ridge_predictions_path,
        dtype={"id": str, "sequence": str}
    )

    expected_ids = list(map(str, test["ids"]))
    expected_sequences = test["sequences"].tolist()

    assert ridge_df["id"].tolist() == expected_ids
    assert ridge_df["sequence"].tolist() == expected_sequences

    ridge_predictions = ridge_df[
        "y_pred_log10"
    ].to_numpy(dtype=float)

    ridge_metrics = evaluate(
        test["y"], ridge_predictions
    )

    # Verify consistency with previously audited results.
    for key, value in ridge_metrics.items():

        assert np.isclose(
            value,
            ridge_saved_metrics["test"][key],
            rtol=1e-9,
            atol=1e-10
        ), f"PepMetaStack metric mismatch: {key}"

    test_results["PepMetaStack (Ridge)"] = ridge_metrics

    # --------------------------------------------------
    # 4. Save comparison results
    # --------------------------------------------------

    output = (
        Path("results/qmap_aggregation")
        / endpoint
        / f"fold_{fold}"
    )

    output.mkdir(parents=True, exist_ok=True)

    predictions_df = pd.DataFrame({
        "id": test["ids"],
        "sequence": test["sequences"],
        "y_true_log10": test["y"]
    })

    for i, name in enumerate(names):
        predictions_df[f"pred_{name}"] = test_base[:, i]

    predictions_df["pred_uniform_average"] = test_average
    predictions_df["pred_weighted_average"] = test_weighted
    predictions_df["pred_pepmetastack"] = ridge_predictions

    predictions_df.to_csv(
        output / "test_predictions.csv",
        index=False
    )

    weights = {
        "base_learners": names,
        "validation_weights": dict(
            zip(names, validation_weights.tolist())
        ),
        "development_weights": dict(
            zip(names, development_weights.tolist())
        )
    }

    with open(output / "aggregation_weights.json", "w") as f:
        json.dump(weights, f, indent=4)

    report = {
        "fold": fold,
        "endpoint": endpoint,
        "best_single_model_selected_on_validation": best_single,
        "validation": validation_results,
        "test": test_results,
        "validation_selected_model_test_metrics": test_results[best_single]
    }

    with open(output / "comparison_metrics.json", "w") as f:
        json.dump(report, f, indent=4, allow_nan=False)

    # --------------------------------------------------
    # 5. Display comparison
    # --------------------------------------------------

    print("\nBest single learner:", best_single)

    print("\nDevelopment-set weighted averaging coefficients:")

    for name, weight in zip(names, development_weights):
        print(f"{name:<15}: {weight:.6f}")

    print("\nOfficial test comparison:")

    for method, metrics in test_results.items():

        print(
            f"{method:<30} "
            f"Pearson={metrics['Pearson_R']:.4f} "
            f"RMSE={metrics['RMSE']:.4f} "
            f"MAE={metrics['MAE']:.4f} "
            f"R2={metrics['R2']:.4f}"
        )

    print("\nComparison results saved to:", output)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--fold", type=int, default=0)

    parser.add_argument(
        "--endpoint",
        choices=[
            "ecoli",
            "saureus",
            "paeruginosa",
            "hc50"
        ],
        default="ecoli"
    )

    args = parser.parse_args()

    run_fold(args.fold, args.endpoint)
