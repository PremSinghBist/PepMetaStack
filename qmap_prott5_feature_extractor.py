import json
from pathlib import Path

import numpy as np
import torch
from transformers import T5Tokenizer, T5EncoderModel
from tqdm import tqdm

ROOT = Path("data/qmap")
OUTPUT = ROOT / "features" / "prott5_mean.npz"

MODEL_NAME = "Rostlab/prot_t5_xl_uniref50"
BATCH_SIZE = 32
EMBEDDING_DIM = 1024

CANONICAL = set("ACDEFGHIKLMNPQRSTVWY")


def normalize_sequence(seq):
    return "".join(
        aa if aa in CANONICAL else "X"
        for aa in seq.upper()
    )


# --------------------------------------------------
# 1. Load original sequences
# --------------------------------------------------

data = json.loads((ROOT / "dbaasp.json").read_text())

original_sequences = sorted({
    p["sequence"] for p in data
})

# Ensure coverage of every official test sequence
for fold in range(5):
    test = json.loads(
        (ROOT / f"benchmark_split_{fold}.json").read_text()
    )
    assert {
        p["sequence"] for p in test
    }.issubset(set(original_sequences))

normalized_sequences = sorted(
    {normalize_sequence(s) for s in original_sequences},
    key=lambda s: (len(s), s)
)

assert all(normalized_sequences)

normalized_index = {
    seq: i for i, seq in enumerate(normalized_sequences)
}

original_to_normalized = np.asarray([
    normalized_index[normalize_sequence(seq)]
    for seq in original_sequences
], dtype=np.int32)

print("Original unique sequences:", len(original_sequences))
print("Normalized unique sequences:", len(normalized_sequences))
print("Maximum sequence length:", max(map(len, normalized_sequences)))


# --------------------------------------------------
# 2. Load frozen ProtT5 encoder
# --------------------------------------------------

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)
print("Model:", MODEL_NAME)

tokenizer = T5Tokenizer.from_pretrained(
    MODEL_NAME,
    do_lower_case=False
)

model = T5EncoderModel.from_pretrained(
    MODEL_NAME
).to(device)

model.eval()
model.requires_grad_(False)

assert model.config.d_model == EMBEDDING_DIM


# --------------------------------------------------
# 3. Extract mean-pooled embeddings
# --------------------------------------------------

embeddings = np.empty(
    (len(normalized_sequences), EMBEDDING_DIM),
    dtype=np.float32
)

with torch.inference_mode():

    for start in tqdm(
        range(0, len(normalized_sequences), BATCH_SIZE),
        desc="Extracting ProtT5 embeddings"
    ):

        batch = normalized_sequences[
            start:start + BATCH_SIZE
        ]

        inputs = tokenizer(
            [" ".join(seq) for seq in batch],
            add_special_tokens=True,
            padding=True,
            truncation=False,
            return_tensors="pt"
        ).to(device)

        lengths = inputs["attention_mask"].sum(dim=1)

        assert lengths.tolist() == [
            len(seq) + 1 for seq in batch
        ], "Unexpected tokenization length."

        assert not (
            inputs["input_ids"] == tokenizer.unk_token_id
        ).any(), "Unexpected unknown tokenizer token."

        outputs = model(**inputs).last_hidden_state

        for i, seq in enumerate(batch):

            length = len(seq)

            assert (
                inputs["input_ids"][i, length].item()
                == tokenizer.eos_token_id
            )

            # Exclude EOS and padding
            residue_embeddings = outputs[i, :length]

            pooled = residue_embeddings.float().mean(dim=0)

            embeddings[start + i] = pooled.cpu().numpy()


# --------------------------------------------------
# 4. Validate and save embeddings
# --------------------------------------------------

assert embeddings.shape == (
    len(normalized_sequences), EMBEDDING_DIM
)

assert np.isfinite(embeddings).all()
assert np.all(np.linalg.norm(embeddings, axis=1) > 0)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

np.savez_compressed(
    OUTPUT,
    original_sequences=np.asarray(original_sequences),
    normalized_sequences=np.asarray(normalized_sequences),
    original_to_normalized_index=original_to_normalized,
    embeddings=embeddings,
    model_name=MODEL_NAME,
    pooling="mean"
)

print("\nProtT5 feature extraction completed.")
print("Embedding shape:", embeddings.shape)
print("Original sequence coverage:", len(original_sequences))
print("Finite embeddings:", np.isfinite(embeddings).all())
print("Saved to:", OUTPUT)
