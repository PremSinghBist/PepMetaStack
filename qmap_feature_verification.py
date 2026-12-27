import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("data/qmap")
FEATURE_DIR = ROOT / "features"

CANONICAL = set("ACDEFGHIKLMNPQRSTVWY")

data = json.loads((ROOT / "dbaasp.json").read_text())

all_sequences = {p["sequence"] for p in data}

hc50_sequences = {
    p["sequence"] for p in data
    if p.get("hemolytic_hc50") is not None
}


def normalize(seq):
    return "".join(
        aa if aa in CANONICAL else "X"
        for aa in seq.upper()
    )


def unsupported(seq):
    return not set(seq.upper()).issubset(CANONICAL)


def verify_matrix(name, matrix, rows, dim):

    assert matrix.shape == (rows, dim), name
    assert not np.isinf(matrix).any(), name

    complete = np.isfinite(matrix).all(axis=1).sum()
    missing = np.isnan(matrix).any(axis=1).sum()

    print(
        f"{name:<20} "
        f"Shape: {str(matrix.shape):<18} "
        f"Complete: {complete:<7} "
        f"Missing: {missing}"
    )


def load_csv(filename, dim):

    df = pd.read_csv(
        FEATURE_DIR / filename,
        dtype={"sequence": str},
        keep_default_na=False
    )

    assert df["sequence"].is_unique

    sequences = df.pop("sequence").tolist()

    matrix = df.replace("", np.nan).to_numpy(
        dtype=np.float32
    )

    assert set(sequences) == all_sequences
    assert matrix.shape[1] == dim

    return sequences, matrix


# --------------------------------------------------
# 1. ProtT5
# --------------------------------------------------

prot = np.load(
    FEATURE_DIR / "prott5_mean.npz",
    allow_pickle=False
)

prot_sequences = prot["original_sequences"].tolist()
normalized = prot["normalized_sequences"].tolist()
mapping = prot["original_to_normalized_index"]
prot_matrix = prot["embeddings"]

assert set(prot_sequences) == all_sequences
assert len(prot_sequences) == len(set(prot_sequences))
assert len(normalized) == len(set(normalized))
assert len(mapping) == len(prot_sequences)
assert np.all(mapping >= 0)
assert np.all(mapping < len(normalized))

assert all(
    normalize(seq) == normalized[idx]
    for seq, idx in zip(prot_sequences, mapping)
)

assert np.isfinite(prot_matrix).all()

verify_matrix(
    "ProtT5", prot_matrix, len(normalized), 1024
)


# --------------------------------------------------
# 2. Physicochemical
# --------------------------------------------------

phys_sequences, phys_matrix = load_csv(
    "physicochemical.csv", 32
)

expected_missing = np.asarray([
    unsupported(seq) for seq in phys_sequences
])

assert np.array_equal(
    np.isnan(phys_matrix).any(axis=1),
    expected_missing
)

verify_matrix(
    "Physicochemical", phys_matrix,
    len(phys_sequences), 32
)


# --------------------------------------------------
# 3. BLOSUM62
# --------------------------------------------------

blosum_sequences, blosum_matrix = load_csv(
    "blosum62.csv", 20
)

assert np.isfinite(blosum_matrix).all()

verify_matrix(
    "BLOSUM62", blosum_matrix,
    len(blosum_sequences), 20
)


# --------------------------------------------------
# 4. Sinusoidal
# --------------------------------------------------

pe_sequences, pe_matrix = load_csv(
    "sinusoidal.csv", 32
)

assert np.isfinite(pe_matrix).all()

verify_matrix(
    "Sinusoidal", pe_matrix,
    len(pe_sequences), 32
)


# --------------------------------------------------
# 5. Pfeature
# --------------------------------------------------

pf = np.load(
    FEATURE_DIR / "pfeature_hc50.npz",
    allow_pickle=False
)

pf_sequences = pf["sequences"].tolist()
pf_matrix = pf["features"]

assert len(pf_sequences) == len(set(pf_sequences))
assert set(pf_sequences) == hc50_sequences

expected_missing = np.asarray([
    unsupported(seq) for seq in pf_sequences
])

assert np.array_equal(
    np.isnan(pf_matrix).any(axis=1),
    expected_missing
)

verify_matrix(
    "Pfeature", pf_matrix,
    len(pf_sequences), 1167
)


# --------------------------------------------------
# 6. Benchmark partition coverage
# --------------------------------------------------

mic_coverage = (
    set(prot_sequences)
    & set(phys_sequences)
    & set(blosum_sequences)
    & set(pe_sequences)
)

hc50_coverage = (
    set(prot_sequences)
    & set(pf_sequences)
)

print("\nBenchmark partition coverage:")

for fold in range(5):

    for partition in ["train", "validation", "test"]:

        records = json.loads(
            (
                ROOT / "processed"
                / f"fold_{fold}"
                / f"{partition}.json"
            ).read_text()
        )

        sequences = {
            p["sequence"] for p in records
        }

        hc50 = {
            p["sequence"] for p in records
            if p.get("hemolytic_hc50") is not None
        }

        assert sequences.issubset(mic_coverage)
        assert hc50.issubset(hc50_coverage)

    print(f"Fold {fold}: All partitions PASSED")


print("\nFinal feature dimensions:")
print("MIC:  ", 1024 + 32 + 20 + 32)
print("HC50: ", 1024 + 1167)

print("\nAll feature verification checks PASSED.")
