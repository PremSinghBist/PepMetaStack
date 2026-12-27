import json
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd

ROOT = Path("data/qmap")
FEATURE_DIR = ROOT / "features"

CANONICAL = set("ACDEFGHIKLMNPQRSTVWY")

ENDPOINTS = {
    "ecoli": "Escherichia coli",
    "saureus": "Staphylococcus aureus",
    "paeruginosa": "Pseudomonas aeruginosa",
    "hc50": "hemolytic_hc50"
}


def normalize_sequence(seq):
    return "".join(
        aa if aa in CANONICAL else "X"
        for aa in seq.upper()
    )


def load_csv_features(filename):
    df = pd.read_csv(
        FEATURE_DIR / filename,
        dtype={"sequence": str},
        keep_default_na=False
    )

    assert df["sequence"].is_unique

    sequences = df.pop("sequence").tolist()
    matrix = df.replace("", np.nan).to_numpy(dtype=np.float32)

    return dict(zip(sequences, matrix))


@lru_cache(maxsize=1)
def load_feature_cache():

    with np.load(
        FEATURE_DIR / "prott5_mean.npz",
        allow_pickle=False
    ) as prot:

        sequences = prot["original_sequences"].tolist()
        mapping = prot["original_to_normalized_index"]
        embeddings = prot["embeddings"]

        prot_map = {
            seq: embeddings[idx]
            for seq, idx in zip(sequences, mapping)
        }

    phys_map = load_csv_features("physicochemical.csv")
    blosum_map = load_csv_features("blosum62.csv")
    pe_map = load_csv_features("sinusoidal.csv")

    with np.load(
        FEATURE_DIR / "pfeature_hc50.npz",
        allow_pickle=False
    ) as pf:

        pfeature_map = dict(zip(
            pf["sequences"].tolist(),
            pf["features"]
        ))

    return {
        "prott5": prot_map,
        "physicochemical": phys_map,
        "blosum62": blosum_map,
        "sinusoidal": pe_map,
        "pfeature": pfeature_map
    }


def get_features(sequence, endpoint):

    cache = load_feature_cache()

    if endpoint == "hc50":
        return np.concatenate([
            cache["prott5"][sequence],
            cache["pfeature"][sequence]
        ])

    return np.concatenate([
        cache["prott5"][sequence],
        cache["physicochemical"][sequence],
        cache["blosum62"][sequence],
        cache["sinusoidal"][sequence]
    ])


def get_target(record, endpoint):

    if endpoint == "hc50":
        annotation = record.get("hemolytic_hc50")
    else:
        annotation = record.get("targets", {}).get(
            ENDPOINTS[endpoint]
        )

    if annotation is None:
        return None

    assert len(annotation) == 3

    value = float(annotation[2])

    assert np.isfinite(value) and value > 0

    return np.log10(value)


def load_partition(fold, partition, endpoint):

    assert fold in range(5)
    assert endpoint in ENDPOINTS
    assert partition in {
        "train", "validation", "development", "test"
    }

    path = (
        ROOT / "processed" / f"fold_{fold}"
        / f"{partition}.json"
    )

    records = json.loads(path.read_text())

    X, y = [], []
    sequences, groups, ids, indices = [], [], [], []

    for idx, record in enumerate(records):

        target = get_target(record, endpoint)

        if target is None:
            continue

        sequence = record["sequence"]

        X.append(get_features(sequence, endpoint))
        y.append(target)

        sequences.append(sequence)
        groups.append(normalize_sequence(sequence))
        ids.append(record["id"])
        indices.append(idx)

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float64)

    expected_dim = 2191 if endpoint == "hc50" else 1108

    assert X.shape == (len(y), expected_dim)
    assert np.isfinite(y).all()
    assert not np.isinf(X).any()

    return {
        "X": X,
        "y": y,
        "sequences": np.asarray(sequences),
        "groups": np.asarray(groups),
        "ids": np.asarray(ids),
        "indices": np.asarray(indices),
        "partition_size": len(records)
    }


if __name__ == "__main__":

    print("QMAP training input verification\n")

    for fold in range(5):

        print(f"\nFold {fold}")
        print("-" * 75)

        for endpoint in ENDPOINTS:

            datasets = {
                partition: load_partition(
                    fold, partition, endpoint
                )
                for partition in [
                    "train", "validation",
                    "development", "test"
                ]
            }

            train = datasets["train"]
            val = datasets["validation"]
            dev = datasets["development"]
            test = datasets["test"]

            assert len(train["y"]) + len(val["y"]) == len(dev["y"])

            train_groups = set(train["groups"])
            val_groups = set(val["groups"])
            test_groups = set(test["groups"])

            assert not train_groups & val_groups
            assert not train_groups & test_groups
            assert not val_groups & test_groups

            assert set(dev["groups"]) == (
                train_groups | val_groups
            )

            print(
                f"{endpoint:<12} "
                f"Train: {len(train['y']):<6} "
                f"Val: {len(val['y']):<5} "
                f"Test: {len(test['y']):<5} "
                f"Dim: {train['X'].shape[1]}"
            )

    print("\nAll training input checks PASSED.")
