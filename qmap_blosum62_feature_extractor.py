import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from blosum62 import blosum62_composition, CANONICAL_AAS

ROOT = Path("data/qmap")
OUTPUT = ROOT / "features" / "blosum62.csv"

data = json.loads((ROOT / "dbaasp.json").read_text())

sequences = sorted({p["sequence"] for p in data})

features = np.stack([
    blosum62_composition(seq)
    for seq in tqdm(sequences, desc="BLOSUM62 features")
]).astype(np.float32)

# Validate features
assert features.shape == (len(sequences), 20)
assert np.isfinite(features).all()

feature_names = [
    f"blosum62_{aa}" for aa in CANONICAL_AAS
]

df = pd.DataFrame(features, columns=feature_names)
df.insert(0, "sequence", sequences)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT, index=False)

canonical = set(CANONICAL_AAS)

print("\nBLOSUM62 feature extraction completed.")
print("Unique original sequences:", len(sequences))
print("Feature matrix shape:", features.shape)
print("Finite features:", np.isfinite(features).all())

print("Sequences without canonical residues:", sum(
    not any(aa in canonical for aa in seq.upper())
    for seq in sequences
))

print("All-zero feature vectors:", sum(
    np.all(features == 0, axis=1)
))

print("Saved to:", OUTPUT)
