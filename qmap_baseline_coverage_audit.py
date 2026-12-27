from pathlib import Path
import pandas as pd

from qmap import QMAPBenchmark

ROOT = Path("external/QMAP/eval_prev_works")

EC_FILES = {
    "BERT-AmPEP60":
        ROOT / "AMP_regression_EC_SA/results/full.csv",

    "Witten":
        ROOT / "Antimicrobial-Peptides/results/full.csv",

    "ESM2 Linear":
        ROOT / "Linear/results/full.csv"
}

HC_FILE = ROOT / "HemoLinear/results/full.csv"

all_passed = True

print("\nE. COLI MIC BASELINE COVERAGE")

for fold in range(5):

    benchmark = (
        QMAPBenchmark(split=fold)
        .with_bacterial_targets(["Escherichia coli"])
        .with_canonical_only()
        .with_l_aa_only()
        .with_terminal_modification(False, False)
        .with_length_range(None, 100)
    )

    expected = len(benchmark)

    print(f"\nFold {fold}: Expected samples = {expected}")

    for method, path in EC_FILES.items():

        df = pd.read_csv(path)
        row = df.iloc[fold]

        observed = int(row["n"])
        passed = observed == expected

        print(
            f"{method:<20} "
            f"Observed={observed:<6} "
            f"{'MATCH' if passed else 'MISMATCH'}"
        )

        all_passed &= passed


print("\nHC50 BASELINE COVERAGE")

for fold in range(5):

    benchmark = (
        QMAPBenchmark(split=fold)
        .with_hc50()
        .with_canonical_only()
        .with_l_aa_only()
        .with_terminal_modification(False, False)
        .with_length_range(None, 100)
    )

    expected = len(benchmark)

    df = pd.read_csv(HC_FILE)
    observed = int(df.iloc[fold]["n"])

    passed = observed == expected

    print(
        f"Fold {fold}: "
        f"Expected={expected}, "
        f"Observed={observed}, "
        f"{'MATCH' if passed else 'MISMATCH'}"
    )

    all_passed &= passed


print("\n" + "=" * 60)

if all_passed:
    print("ALL BASELINE SAMPLE COUNTS MATCH OFFICIAL QMAP FILTERS.")
else:
    print("SAMPLE COUNT MISMATCH DETECTED. INVESTIGATION REQUIRED.")

print("=" * 60)
