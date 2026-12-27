import json
from pathlib import Path

import numpy as np

from pfeatures import (
    _validate_environment,
    _prepare_data_path,
    _run_pfeature_extractor,
    _validate_features,
    MAX_SEQUENCE_LENGTH,
    VALID_AMINO_ACIDS
)

ROOT = Path("data/qmap")
OUTPUT = ROOT / "features" / "pfeature_hc50.npz"

data = json.loads((ROOT / "dbaasp.json").read_text())

# Select peptides with HC50 annotations
records = [
    p for p in data
    if p.get("hemolytic_hc50") is not None
]

sequences = sorted({
    p["sequence"] for p in records
})


def is_supported(seq):
    return bool(seq) and set(seq.upper()).issubset(
        VALID_AMINO_ACIDS
    )


def preprocess(seq):
    return seq.upper()[:MAX_SEQUENCE_LENGTH]


# Extract only supported sequences
supported = [
    seq for seq in sequences
    if is_supported(seq)
]

processed = sorted({
    preprocess(seq) for seq in supported
})

print("HC50 records:", len(records))
print("Unique HC50 sequences:", len(sequences))
print("Supported sequences:", len(supported))
print("Unsupported sequences:",
      len(sequences) - len(supported))
print("Unique processed sequences:", len(processed))

# Verify existing HemoPI2 environment
_validate_environment()
_prepare_data_path()

# Extract descriptors using existing implementation
feature_df = _run_pfeature_extractor(processed)

matrix = _validate_features(
    feature_df,
    processed
)

feature_names = feature_df.columns.astype(str).to_numpy(
    dtype=str
)

# Check row alignment using a small repeated extraction
check_indices = list(range(len(processed) - 1, -1, -1))

check_sequences = [
    processed[i] for i in check_indices
]

check_df = _run_pfeature_extractor(check_sequences)
check_matrix = _validate_features(
    check_df, check_sequences
)

assert list(check_df.columns) == list(feature_df.columns)

expected = matrix[check_indices]

mismatch = ~np.isclose(
    check_matrix,
    expected,
    rtol=1e-5,
    atol=1e-6
)

print("\nDescriptor reproducibility audit:")
print("Mismatched values:", mismatch.sum())

for row, col in list(zip(*np.where(mismatch)))[:20]:
    print("Sequence:", check_sequences[row])
    print("Descriptor:", feature_names[col])
    print("Descriptor index:", col)
    print("Full-batch value:", expected[row, col])
    print("Small-batch value:", check_matrix[row, col])
    print("Absolute difference:",
          abs(expected[row, col] - check_matrix[row, col]))
    print("-" * 50)

np.testing.assert_allclose(
    check_matrix,
    expected,
    rtol=1e-5,
    atol=1e-6
)

print("Sample row alignment check: PASSED")

feature_map = dict(zip(processed, matrix))

# Restore original sequence mapping
features = np.full(
    (len(sequences), matrix.shape[1]),
    np.nan,
    dtype=np.float32
)

for i, seq in enumerate(sequences):

    if is_supported(seq):
        features[i] = feature_map[preprocess(seq)]

# Save without imputation or scaling
assert not np.isinf(features).any()

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

np.savez_compressed(
    OUTPUT,
    sequences=np.asarray(sequences),
    feature_names=feature_names,
    features=features
)

print("\nPfeature extraction completed.")
print("Feature matrix shape:", features.shape)
print("Pfeature dimension:", features.shape[1])
print("Complete feature vectors:",
      np.isfinite(features).all(axis=1).sum())
print("Vectors requiring imputation:",
      np.isnan(features).any(axis=1).sum())
print("Saved to:", OUTPUT)
