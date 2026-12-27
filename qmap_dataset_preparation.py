import json
from pathlib import Path

from qmap import QMAPBenchmark

DATA_DIR = Path("data/qmap")
OUTPUT_DIR = DATA_DIR / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(DATA_DIR / "dbaasp.json") as f:
    data = json.load(f)

sequences = [p["sequence"] for p in data]

for fold in range(5):
    print(f"\nProcessing fold {fold}")

    benchmark = QMAPBenchmark(split=fold)

    with open(DATA_DIR / f"benchmark_split_{fold}.json") as f:
        test = json.load(f)

    mask = benchmark.get_train_mask(
        sequences,
        threshold=0.6,
        matrix="blosum45",
        gap_open=5,
        gap_extension=1,
        num_threads=32,
        show_progress=True
    )

    development = [p for p, keep in zip(data, mask) if keep]

    # Additional exclusion after PLM sequence normalization
    canonical = set("ACDEFGHIKLMNPQRSTVWY")

    def normalize(seq):
        return "".join(
            aa if aa in canonical else "X"
            for aa in seq.upper()
        )

    test_normalized = {normalize(p["sequence"]) for p in test}

    before = len(development)

    development = [
        p for p in development
        if normalize(p["sequence"]) not in test_normalized
    ]

    print("Additional excluded records:", before - len(development))

    assert not (
        {normalize(p["sequence"]) for p in development}
        & test_normalized
    )

    # Verify development-test independence
    assert not (
        {p["id"] for p in development}
        & {p["id"] for p in test}
    )

    assert not (
        {p["sequence"] for p in development}
        & {p["sequence"] for p in test}
    )

    fold_dir = OUTPUT_DIR / f"fold_{fold}"
    fold_dir.mkdir(exist_ok=True)

    with open(fold_dir / "development.json", "w") as f:
        json.dump(development, f)

    with open(fold_dir / "test.json", "w") as f:
        json.dump(test, f)

    print(f"Development: {len(development)}")
    print(f"Test: {len(test)}")

print("\nAll QMAP partitions saved successfully.")
