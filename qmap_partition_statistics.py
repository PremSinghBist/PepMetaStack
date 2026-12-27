import json
from pathlib import Path
import pandas as pd

ROOT = Path("data/qmap/processed")

TARGETS = {
    "E. coli": "Escherichia coli",
    "S. aureus": "Staphylococcus aureus",
    "P. aeruginosa": "Pseudomonas aeruginosa",
    "HC50": "hemolytic_hc50"
}

PARTITIONS = ["train", "validation", "test"]

rows = []

for fold in range(5):

    folder = ROOT / f"fold_{fold}"

    datasets = {
        split: json.loads(
            (folder / f"{split}.json").read_text()
        )
        for split in PARTITIONS
    }

    for name, target in TARGETS.items():

        row = {"Fold": fold, "Endpoint": name}

        for split, records in datasets.items():

            row[split] = sum(
                (
                    p.get("hemolytic_hc50")
                    if name == "HC50"
                    else p.get("targets", {}).get(target)
                ) is not None
                for p in records
            )

        rows.append(row)

df = pd.DataFrame(rows)

summary = df.groupby(
    "Endpoint", sort=False
)[PARTITIONS].agg(["mean", "std"])

formatted = pd.DataFrame(index=summary.index)

for split in PARTITIONS:
    formatted[split] = [
        f"{mean:.1f} +/- {std:.1f}"
        for mean, std in zip(
            summary[(split, "mean")],
            summary[(split, "std")]
        )
    ]

df.to_csv(ROOT / "partition_statistics.csv", index=False)

formatted.to_csv(
    ROOT / "partition_statistics_summary.csv"
)

print("\nFold-wise endpoint statistics:")
print(df.to_string(index=False))

print("\nFive-fold summary (mean +/- sample SD):")
print(formatted.to_string())

print("\nStatistics saved successfully.")
