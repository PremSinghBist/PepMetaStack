
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scipy.stats import pearsonr, spearmanr, kendalltau
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)

ROOT = Path(".")
OUTPUT = ROOT / "results/hemopi2_matched_audit"

MODEL_PATH = ROOT / "hemolyis_model/HemoPI2_reg.sav"
DATA_PATH = ROOT / "data/hemolysis/independent_dataset.csv"
PFEATURE_PATH = (
    ROOT / "data/hemolysis/pfeatures/"
    "independent_test_pfeatures.npz"
)
PEPMETA_PATH = (
    ROOT / "results/PepMetaStack_hemolysis_with_prott5_pfeature/"
    "PepMetaStack_hemolysis_final_independent_predictions.csv"
)

LN10 = np.log(10.0)

OUTPUT.mkdir(parents=True, exist_ok=True)


def calculate_metrics(y, pred):
    return {
        "Pearson_R": pearsonr(y, pred).statistic,
        "Spearman_R": spearmanr(y, pred).statistic,
        "Kendall_Tau": kendalltau(y, pred).statistic,
        "MSE": mean_squared_error(y, pred),
        "RMSE": np.sqrt(mean_squared_error(y, pred)),
        "MAE": mean_absolute_error(y, pred),
        "R2": r2_score(y, pred),
    }


print("=" * 75)
print("HEMOPI2 MATCHED INDEPENDENT-TEST AUDIT")
print("=" * 75)


# ------------------------------------------------------------
# 1. Load official model
# ------------------------------------------------------------

model = joblib.load(MODEL_PATH)

print("\nOfficial model:", type(model).__name__)
print("Model features:", model.n_features_in_)
print("Number of trees:", len(model.estimators_))


# ------------------------------------------------------------
# 2. Load independent test data and Pfeatures
# ------------------------------------------------------------

df = pd.read_csv(DATA_PATH)

with np.load(PFEATURE_PATH, allow_pickle=False) as data:
    sequences = data["Sequence"].astype(str)
    X = np.asarray(data["Pfeature"], dtype=np.float64)
    feature_names = data["feature_names"].astype(str)

csv_sequences = (
    df["SEQUENCE"].astype(str).str.strip().str.upper().tolist()
)

npz_sequences = [
    s.strip().upper() for s in sequences
]

assert len(df) == 386
assert X.shape == (386, 1167)
assert csv_sequences == npz_sequences
assert model.n_features_in_ == X.shape[1]

# Verify exact feature ordering.
model_feature_names = np.asarray(
    model.feature_names_in_, dtype=str
)

if not np.array_equal(model_feature_names, feature_names):
    mismatch = np.where(
        model_feature_names != feature_names
    )[0]

    raise ValueError(
        f"Feature-name/order mismatch at {len(mismatch)} positions. "
        f"First mismatches: {mismatch[:10].tolist()}"
    )

print("\nSequence ordering: VERIFIED")
print("Feature dimensions: VERIFIED")
print("Feature names and ordering: VERIFIED")


# ------------------------------------------------------------
# 3. Generate official HemoPI2 predictions
# ------------------------------------------------------------

X_df = pd.DataFrame(X, columns=feature_names)

raw_predictions = np.asarray(
    model.predict(X_df),
    dtype=np.float64
)

hc50 = pd.to_numeric(
    df["μM"], errors="raise"
).to_numpy(dtype=np.float64)

assert len(raw_predictions) == len(hc50) == 386
assert np.isfinite(raw_predictions).all()
assert np.all(hc50 > 0)

y_log10 = np.log10(hc50)
y_ln = np.log(hc50)


# ------------------------------------------------------------
# 4. Load PepMetaStack independent predictions
# ------------------------------------------------------------

pep = pd.read_csv(PEPMETA_PATH)

pep_y_log10 = pep["y_true_log10"].to_numpy(dtype=np.float64)
pep_pred_log10 = pep["y_pred_log10"].to_numpy(dtype=np.float64)

assert len(pep) == 386

if not np.allclose(pep_y_log10, y_log10, atol=1e-5):
    raise ValueError(
        "PepMetaStack target values do not match "
        "the independent HC50 dataset."
    )

print("PepMetaStack target alignment: VERIFIED")


# ------------------------------------------------------------
# 5. Evaluate both possible HemoPI2 target conventions
# ------------------------------------------------------------

rows = []

# Published HemoPI2 reference metrics.
published = {
    "Pearson_R": 0.739,
    "R2": 0.543,
    "MAE": 0.734,
    "MSE": 0.981,
}

# Hypothesis 1:
# HemoPI2 predicts -ln(HC50).
#
# Hypothesis 2:
# HemoPI2 predicts -log10(HC50).

hypotheses = {
    "negative_ln": {
        "log10_pred": -raw_predictions / LN10,
        "ln_pred": -raw_predictions,
    },
    "negative_log10": {
        "log10_pred": -raw_predictions,
        "ln_pred": -raw_predictions * LN10,
    },
}

for hypothesis, predictions in hypotheses.items():

    for scale, target, pred in [
        ("log10", y_log10, predictions["log10_pred"]),
        ("natural_log", y_ln, predictions["ln_pred"]),
    ]:

        metrics = calculate_metrics(target, pred)

        rows.append({
            "Model": "HemoPI2",
            "Hypothesis": hypothesis,
            "Scale": scale,
            **metrics,
        })


# PepMetaStack: original log10 and converted natural-log results.

for scale, target, pred in [
    ("log10", pep_y_log10, pep_pred_log10),
    ("natural_log", pep_y_log10 * LN10,
     pep_pred_log10 * LN10),
]:

    metrics = calculate_metrics(target, pred)

    rows.append({
        "Model": "PepMetaStack",
        "Hypothesis": "original_predictions",
        "Scale": scale,
        **metrics,
    })


# ------------------------------------------------------------
# 6. Save matched metrics
# ------------------------------------------------------------

summary = pd.DataFrame(rows)

summary.to_csv(
    OUTPUT / "matched_metrics_all_scales.csv",
    index=False,
)

predictions_df = pd.DataFrame({
    "sequence": csv_sequences,
    "HC50_uM": hc50,
    "PepMetaStack_log10_true": pep_y_log10,
    "PepMetaStack_log10_pred": pep_pred_log10,
    "HemoPI2_raw_prediction": raw_predictions,
})

predictions_df.to_csv(
    OUTPUT / "matched_386_predictions.csv",
    index=False,
)


# ------------------------------------------------------------
# 7. Report results
# ------------------------------------------------------------

print("\n" + "=" * 75)
print("MATCHED EVALUATION RESULTS")
print("=" * 75)

print(summary.to_string(index=False))

print("\nPublished HemoPI2 reference:")
print(published)

print("\nSaved:")
print(OUTPUT / "matched_metrics_all_scales.csv")
print(OUTPUT / "matched_386_predictions.csv")

print("\nMATCHED AUDIT COMPLETED")
