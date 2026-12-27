import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm
from modlamp.descriptors import GlobalDescriptor, PeptideDescriptor

ROOT = Path("data/qmap")
OUTPUT = ROOT / "features" / "physicochemical.csv"

CANONICAL = set("ACDEFGHIKLMNPQRSTVWY")

data = json.loads((ROOT / "dbaasp.json").read_text())

sequences = sorted({p["sequence"] for p in data})


def extract_features(seqs):

    glob = GlobalDescriptor(seqs)
    glob.calculate_all()

    global_df = pd.DataFrame(
        glob.descriptor,
        columns=glob.featurenames
    )

    pep = PeptideDescriptor(seqs)
    pep.count_aa()

    composition_df = pd.DataFrame(
        pep.descriptor,
        columns=pep.featurenames
    )

    eis = PeptideDescriptor(seqs, "eisenberg")

    eis.calculate_moment()
    moment_df = pd.DataFrame(
        eis.descriptor.copy(),
        columns=["Eisenberg_Moment"]
    )

    eis.calculate_global()
    hydro_df = pd.DataFrame(
        eis.descriptor.copy(),
        columns=["Eisenberg_Global"]
    )

    return pd.concat(
        [global_df, composition_df, moment_df, hydro_df],
        axis=1
    )


# Determine descriptor names
reference = extract_features(["ACDEFGK"])
feature_names = reference.columns.tolist()

assert len(feature_names) == 32
assert "Length" in feature_names

features = np.full(
    (len(sequences), len(feature_names)),
    np.nan,
    dtype=np.float32
)

length_idx = feature_names.index("Length")

unsupported = 0
failed = []

for i, original in enumerate(
    tqdm(sequences, desc="Physicochemical features")
):

    seq = original.upper()

    # Preserve sequence length for all peptides
    features[i, length_idx] = len(original)

    if not set(seq).issubset(CANONICAL):
        unsupported += 1
        continue

    try:
        values = extract_features([seq]).to_numpy(
            dtype=np.float32
        ).ravel()

        values[~np.isfinite(values)] = np.nan

        features[i] = values
        features[i, length_idx] = len(original)

    except Exception as exc:
        failed.append((original, repr(exc)))


df = pd.DataFrame(features, columns=feature_names)
df.insert(0, "sequence", sequences)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT, index=False)

print("\nPhysicochemical feature extraction completed.")
print("Unique original sequences:", len(sequences))
print("Feature matrix shape:", features.shape)
print("Unsupported sequences:", unsupported)
print("Extraction failures:", len(failed))
print("Complete feature vectors:",
      np.isfinite(features).all(axis=1).sum())

print("\nMissing values per descriptor:")
print(df[feature_names].isna().sum().to_string())

print("\nFirst five extraction failures:")
for item in failed[:5]:
    print(item)

print("\nSaved to:", OUTPUT)
