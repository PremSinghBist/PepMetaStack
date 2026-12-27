import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor

from qmap_data_loader import load_partition
from metrics import Metric


SEED = 42
ALPHAS = np.logspace(-3, 3, 15)


def make_pipeline(model, scale=False):

    steps = [
        ("imputer", SimpleImputer(
            strategy="median",
            keep_empty_features=True
        ))
    ]

    if scale:
        steps.append(("scaler", StandardScaler()))

    steps.append(("model", model))

    return Pipeline(steps)


def build_base_estimators(random_state=SEED):

    return [
        (
            "svr",
            make_pipeline(
                SVR(C=10.0, epsilon=0.1, kernel="rbf"),
                scale=True
            )
        ),
        (
            "extra_trees",
            make_pipeline(
                ExtraTreesRegressor(
                    n_estimators=150,
                    max_depth=16,
                    random_state=random_state,
                    n_jobs=-1
                )
            )
        ),
        (
            "hist_gb",
            make_pipeline(
                HistGradientBoostingRegressor(
                    max_iter=150,
                    l2_regularization=1.0,
                    random_state=random_state
                )
            )
        ),
        (
            "knn",
            make_pipeline(
                KNeighborsRegressor(
                    n_neighbors=7,
                    weights="distance",
                    metric="cosine",
                    n_jobs=-1
                ),
                scale=True
            )
        ),
        (
            "mlp",
            make_pipeline(
                MLPRegressor(
                    hidden_layer_sizes=(128, 64),
                    activation="relu",
                    alpha=0.01,
                    max_iter=300,
                    early_stopping=False,
                    random_state=random_state
                ),
                scale=True
            )
        )
    ]



def generate_oof_predictions(
    X, y, groups, random_state=SEED, verbose=True
):
    """Generate leakage-free grouped OOF base predictions."""

    names = [
        name for name, _ in build_base_estimators(random_state)
    ]

    cv = GroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=random_state
    )

    oof = np.full(
        (len(y), len(names)),
        np.nan,
        dtype=np.float64
    )

    counts = np.zeros(len(y), dtype=int)

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y, groups), 1
    ):

        assert not (
            set(groups[train_idx]) &
            set(groups[val_idx])
        )

        if verbose:
            print(
                f"OOF fold {fold}/5: "
                f"Train={len(train_idx)}, "
                f"OOF={len(val_idx)}"
            )

        for col, (name, estimator) in enumerate(
            build_base_estimators(random_state)
        ):

            model = clone(estimator)
            model.fit(X[train_idx], y[train_idx])

            oof[val_idx, col] = model.predict(X[val_idx])

        counts[val_idx] += 1

    assert np.all(counts == 1)
    assert np.isfinite(oof).all()

    return oof


def fit_qmap_stacker(X, y, groups, random_state=SEED):

    names = [
        name for name, _ in build_base_estimators(random_state)
    ]

    # --------------------------------------------------
    # 1. Nested grouped CV for Ridge alpha selection
    # --------------------------------------------------

    meta_cv = GroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=random_state + 1000
    )

    alpha_sse = np.zeros(len(ALPHAS))
    total_samples = 0

    print("\nNested grouped CV for Ridge alpha selection...")

    for meta_fold, (meta_train_idx, meta_val_idx) in enumerate(
        meta_cv.split(X, y, groups), 1
    ):

        X_mt = X[meta_train_idx]
        y_mt = y[meta_train_idx]
        g_mt = groups[meta_train_idx]

        X_mv = X[meta_val_idx]
        y_mv = y[meta_val_idx]

        assert not (
            set(g_mt) & set(groups[meta_val_idx])
        )

        print(
            f"\nMeta fold {meta_fold}/5: "
            f"Train={len(meta_train_idx)}, "
            f"Validation={len(meta_val_idx)}"
        )

        # OOF features generated exclusively within meta-training data
        meta_train_oof = generate_oof_predictions(
            X_mt,
            y_mt,
            g_mt,
            random_state=random_state + 100 + meta_fold,
            verbose=False
        )

        # Fit base learners only on meta-training data
        # and predict the untouched meta-validation groups.
        meta_val_predictions = np.empty(
            (len(meta_val_idx), len(names)),
            dtype=np.float64
        )

        for col, (name, estimator) in enumerate(
            build_base_estimators(random_state)
        ):

            model = clone(estimator)
            model.fit(X_mt, y_mt)

            meta_val_predictions[:, col] = (
                model.predict(X_mv)
            )

        # Evaluate every Ridge alpha
        for alpha_idx, alpha in enumerate(ALPHAS):

            candidate = Ridge(alpha=float(alpha))

            candidate.fit(meta_train_oof, y_mt)

            predictions = candidate.predict(
                meta_val_predictions
            )

            alpha_sse[alpha_idx] += np.sum(
                (y_mv - predictions) ** 2
            )

        total_samples += len(meta_val_idx)

    alpha_mse = alpha_sse / total_samples

    best_idx = int(np.argmin(alpha_mse))
    best_alpha = float(ALPHAS[best_idx])

    print("\nNested Ridge alpha selection:")
    for alpha, mse in zip(ALPHAS, alpha_mse):
        print(f"  alpha={alpha:.6g}: MSE={mse:.6f}")

    print("\nSelected Ridge alpha:", best_alpha)

    # --------------------------------------------------
    # 2. Generate OOF predictions on complete training data
    # --------------------------------------------------

    print("\nGenerating final grouped OOF predictions...")

    oof_predictions = generate_oof_predictions(
        X,
        y,
        groups,
        random_state=random_state,
        verbose=True
    )

    # --------------------------------------------------
    # 3. Fit final meta-learner
    # --------------------------------------------------

    meta_learner = Ridge(alpha=best_alpha)

    meta_learner.fit(oof_predictions, y)

    # --------------------------------------------------
    # 4. Refit base learners on complete training data
    # --------------------------------------------------

    fitted_estimators = []

    print("\nRefitting base learners on complete training data...")

    for name, estimator in build_base_estimators(random_state):

        model = clone(estimator)
        model.fit(X, y)

        fitted_estimators.append((name, model))

        print(f"Fitted: {name}")

    return {
        "estimators": fitted_estimators,
        "meta_learner": meta_learner,
        "oof_predictions": oof_predictions,
        "alpha_scores": alpha_mse
    }


def predict_qmap_stacker(model, X):

    base_predictions = np.column_stack([
        estimator.predict(X)
        for _, estimator in model["estimators"]
    ])

    return model["meta_learner"].predict(base_predictions)


def run_validation_smoke(fold, endpoint):

    print("=" * 70)
    print("QMAP PEPMETASTACK VALIDATION SMOKE TEST")
    print("=" * 70)

    train = load_partition(fold, "train", endpoint)
    validation = load_partition(fold, "validation", endpoint)

    X_train = train["X"]
    y_train = train["y"]
    groups = train["groups"]

    X_val = validation["X"]
    y_val = validation["y"]

    assert not (
        set(groups) & set(validation["groups"])
    )

    print("\nConfiguration:")
    print("Fold:", fold)
    print("Endpoint:", endpoint)
    print("Training matrix:", X_train.shape)
    print("Validation matrix:", X_val.shape)
    print("Unique training groups:", len(set(groups)))
    print("Missing training values:", np.isnan(X_train).sum())
    print("Missing validation values:", np.isnan(X_val).sum())

    # Train stacking model
    model = fit_qmap_stacker(
        X_train,
        y_train,
        groups,
        random_state=SEED
    )

    # Evaluate validation
    predictions = predict_qmap_stacker(model, X_val)

    metrics = Metric("RegressionMetrics").compute_metrics(
        y_val, predictions
    )

    print("\nValidation metrics (log10 scale):")

    for name, value in metrics.items():
        print(f"{name:<15}: {value:.5f}")

    print("\nMeta-learner coefficients:")

    for (name, _), coefficient in zip(
        model["estimators"],
        np.asarray(model["meta_learner"].coef_).ravel()
    ):
        print(f"{name:<15}: {coefficient:.6f}")

    # Save smoke-test outputs
    output = (
        Path("results/qmap_smoke")
        / f"fold_{fold}_{endpoint}"
    )

    output.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({
        "id": validation["ids"],
        "sequence": validation["sequences"],
        "y_true_log10": y_val,
        "y_pred_log10": predictions
    }).to_csv(
        output / "validation_predictions.csv",
        index=False
    )

    with open(output / "validation_metrics.json", "w") as f:
        json.dump(
            {k: float(v) for k, v in metrics.items()},
            f,
            indent=4,
            allow_nan=False
        )

    print("\nSmoke-test results saved to:", output)
    print("\nQMAP validation smoke test completed.")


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

    run_validation_smoke(
        fold=args.fold,
        endpoint=args.endpoint
    )
