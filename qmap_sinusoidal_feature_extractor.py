import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from position_encoding_extractor import (
    sinusoidal_position_encoding
)

ROOT = Path("data/qmap")
OUTPUT = ROOT / "features" / "sinusoidal.csv"

FEATURE_DIM = 32
MAX_LENGTH = 128

data = json.loads((ROOT / "dbaasp.json").read_text())

sequences = sorted({p["sequence"] for p in data})


def extract_features(seq):

    length = min(len(seq), MAX_LENGTH)

    if length == 0:
        raise ValueError("Empty peptide sequence.")

    pe = sinusoidal_position_encoding(
        length, FEATURE_DIM
    )

    return pe.mean(axis=0)


features = np.stack([
    extract_features(seq)
    for seq in tqdm(sequences, desc="Sinusoidal features")
]).astype(np.float32)

# Validate features
assert features.shape == (len(sequences), FEATURE_DIM)
assert np.isfinite(features).all()

feature_names = [
    f"pe_{i}" for i in range(FEATURE_DIM)
]

df = pd.DataFrame(features, columns=feature_names)
df.insert(0, "sequence", sequences)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT, index=False)

print("\nSinusoidal feature extraction completed.")
print("Unique original sequences:", len(sequences))
print("Feature matrix shape:", features.shape)
print("Finite features:", np.isfinite(features).all())

print("Sequences exceeding maximum length:", sum(
    len(seq) > MAX_LENGTH for seq in sequences
))

print("Unique feature vectors:",
      len(np.unique(features, axis=0)))

print("Saved to:", OUTPUT)
