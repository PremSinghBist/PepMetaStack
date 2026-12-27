import json
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path("data/qmap/processed")
CANONICAL = set("ACDEFGHIKLMNPQRSTVWY")
SEED = 42


def normalize_sequence(seq):
    return "".join(
        aa if aa in CANONICAL else "X"
        for aa in seq.upper()
    )


def normalized_sequences(records):
    return {
        normalize_sequence(p["sequence"])
        for p in records
    }


for fold in range(5):

    print(f"\nProcessing fold {fold}")

    folder = ROOT / f"fold_{fold}"

    development = json.loads(
        (folder / "development.json").read_text()
    )

    test = json.loads(
        (folder / "test.json").read_text()
    )

    groups = [
        normalize_sequence(p["sequence"])
        for p in development
    ]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=SEED
    )

    train_idx, val_idx = next(
        splitter.split(development, groups=groups)
    )

    train = [development[i] for i in train_idx]
    validation = [development[i] for i in val_idx]

    # Verify partition integrity
    assert len(train) + len(validation) == len(development)
    assert not (set(train_idx) & set(val_idx))

    train_seqs = normalized_sequences(train)
    val_seqs = normalized_sequences(validation)
    test_seqs = normalized_sequences(test)

    assert not (train_seqs & val_seqs)
    assert not (train_seqs & test_seqs)
    assert not (val_seqs & test_seqs)

    # Verify official test set remains unchanged
    official_test = json.loads(
        Path(f"data/qmap/benchmark_split_{fold}.json").read_text()
    )
    assert test == official_test

    # Save partitions
    (folder / "train.json").write_text(json.dumps(train))
    (folder / "validation.json").write_text(json.dumps(validation))

    print(f"Development : {len(development)}")
    print(f"Training    : {len(train)}")
    print(f"Validation  : {len(validation)}")
    print(f"Test        : {len(test)}")
    print("Normalized sequence overlap: 0")
    print("Official test integrity: PASSED")

print("\nAll five QMAP partitions created successfully.")
