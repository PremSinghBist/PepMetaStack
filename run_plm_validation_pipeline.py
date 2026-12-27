#!/usr/bin/env python3
"""One-command validation-only PLM ablation pipeline for PepMetaStack.

Run from the repository root in the torch_2_5 environment:
    python -u run_plm_validation_pipeline.py

It extracts missing ESM2 embeddings, prepares development-only embedding caches,
recovers the historical PLM regression pipeline from Git, evaluates the eight
representations on the five predefined validation folds, trains cross-attention
separately inside each outer-training fold, and writes tables and a heatmap.
The independent test partition is never fitted, scored, or used for selection.
"""
from __future__ import annotations
import gc
import importlib.util
import inspect
import json
import os
import random
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
SEED = 42
N_DEV = 4074
DATASET = ROOT / "data/ecoli_five_fold_dataset.csv"
DEV_CSV = ROOT / "data/ecoli_development_only.csv"
ESM_DIR = ROOT / "data/esm2"
PLM_DIR = ROOT / "data/prott5"
FEATURES = {
    "physio_path": ROOT / "data/ecoli_phyiochem.csv",
    "blosum_path": ROOT / "data/ecoli_blosum62_features.csv",
    "sinu_path": ROOT / "data/ecoli_sinusoidal_encoding.csv",
}
ESM_FILES = {
    320: ESM_DIR / "esm2_t6_8M_UR50D_ecoli.npz",
    640: ESM_DIR / "esm2_t30_150M_UR50D_ecoli.npz",
    1280: ESM_DIR / "esm2_t33_650M_UR50D_1280_ecoli.npz",
}
PLM_FILES = {
    "prott5": PLM_DIR / "prot_t5_xl_uniref50_ecoli.npz",
    "prostt5": PLM_DIR / "ProstT5_ecoli.npz",
    "ft_prott5": PLM_DIR / "ecoli_finetuned_prott5.npz",
}
OUT = ROOT / "results/plm_validation_5fold"
CACHE = OUT / "development_embeddings"
CKPT = OUT / "cross_attention_checkpoints"
FUSED = OUT / "cross_attention_fold_embeddings"
PLOT_OUT = ROOT / "results/plots/plm_representations_validation"
FOLD_CSV = OUT / "plm_validation_fold_metrics.csv"
SUMMARY_CSV = OUT / "plm_validation_summary.csv"
HEATMAP_CSV = OUT / "01_plm_representations_validation.csv"
CONFIG_JSON = OUT / "run_configuration.json"
MODELS = [
    "ESM-2 320-d", "ESM-2 640-d", "ESM-2 1280-d", "ProstT5", "ProtT5",
    "ProtT5+ESM, Concatenation", "ProtT5+ESM, Cross Attention",
    "AMP-fine-tuned ProtT5",
]
METRICS = ("Pearson_R", "Spearman_R", "Kendall_Tau", "RMSE", "MAE", "R2")
ESM_NAMES = {
    320: "facebook/esm2_t6_8M_UR50D",
    640: "facebook/esm2_t30_150M_UR50D",
}


def log(s):
    print(s, flush=True)


def import_path(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_historical_pipeline():
    OUT.mkdir(parents=True, exist_ok=True)
    source = None
    selected = None
    for commit in ("9e721b2", "0a11454"):
        p = subprocess.run(
            ["git", "show", f"{commit}:ridge_regression_embedding_guided.py"],
            cwd=ROOT, capture_output=True, text=True,
        )
        if p.returncode == 0:
            source, selected = p.stdout, commit
            break
    if source is None:
        raise RuntimeError("Could not recover historical ridge_regression_embedding_guided.py from Git.")
    srcdir = OUT / "historical_source"
    srcdir.mkdir(parents=True, exist_ok=True)
    src = srcdir / "ridge_regression_embedding_guided.py"
    src.write_text(source, encoding="utf-8")
    mod = import_path("historical_plm_pipeline", src)
    cls = getattr(mod, "StackingRegressionPipeline", None)
    if cls is None or not hasattr(cls, "prepare_split") or not hasattr(cls, "build_stacking_ensemble"):
        raise RuntimeError("Historical PLM pipeline lacks required methods.")
    log(f"Loaded historical PLM pipeline from Git commit {selected}; constructor {inspect.signature(cls)}")
    return mod, selected


def development_data():
    if DEV_CSV.is_file():
        df = pd.read_csv(DEV_CSV)
    else:
        full = pd.read_csv(DATASET)
        df = full[full["split"].isin(["train", "validation"])].copy()
        df.to_csv(DEV_CSV, index=False)
    required = {"sequence", "value", "cv_fold"}
    if not required.issubset(df.columns):
        raise ValueError(f"Development CSV missing {required - set(df.columns)}")
    if "split" in df.columns and (df["split"] == "test").any():
        raise RuntimeError("Development CSV contains test records.")
    if df["sequence"].isna().any():
        raise ValueError("Missing sequences in development CSV.")
    df = df.copy().reset_index(drop=True)
    df["sequence"] = df["sequence"].astype(str).str.strip()
    if len(df) != N_DEV or not df["sequence"].is_unique:
        raise ValueError(f"Expected {N_DEV} unique development sequences; found {len(df)} rows.")
    if set(pd.to_numeric(df["cv_fold"], errors="raise").astype(int)) != {1, 2, 3, 4, 5}:
        raise ValueError("Unexpected cv_fold labels.")
    if not np.isfinite(pd.to_numeric(df["value"], errors="raise")).all():
        raise ValueError("Non-finite development targets.")
    log(f"Development-only data: {len(df)} sequences; fold sizes {df.cv_fold.value_counts().sort_index().to_dict()}")
    return df


def load_map(data_util, path):
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    return data_util.load_embeddings(str(path))


def check_map(mapping, sequences, dim, label):
    expected, observed = set(sequences), set(mapping)
    missing = expected - observed
    if missing:
        raise ValueError(f"{label}: {len(missing)} development sequences missing; examples {list(missing)[:5]}")
    dims = set()
    for seq in expected:
        arr = np.asarray(mapping[seq])
        if arr.ndim not in (1, 2) or arr.size == 0 or not np.isfinite(arr).all():
            raise ValueError(f"{label}: invalid embedding for {seq}: {arr.shape}")
        dims.add(int(arr.shape[-1]))
    if dims != {dim}:
        raise ValueError(f"{label}: expected {dim}-d, observed {dims}")


def extract_esm2(data_util, dev_sequences, dim):
    path = ESM_FILES[dim]
    if path.is_file():
        try:
            m = load_map(data_util, path)
            check_map(m, dev_sequences, dim, f"ESM2-{dim}")
            if set(m) == set(dev_sequences):
                log(f"ESM2-{dim}: existing development-only file verified; reuse.")
                del m
                return path
        except Exception as exc:
            log(f"ESM2-{dim}: regenerating because existing file is unsuitable: {exc}")
    import torch
    version = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    if version < (2, 5):
        raise RuntimeError(f"PyTorch >=2.5 required; current version is {torch.__version__}. Activate torch_2_5.")
    import seqs_esm2
    seqs_esm2.MODEL_NAME = ESM_NAMES[dim]
    seqs_esm2.BATCH_SIZE = 16
    log(f"Extracting ESM2-{dim}: {seqs_esm2.MODEL_NAME} -> {path}")
    seqs_esm2.main(csv_path=str(DEV_CSV), save_path=str(path))
    m = load_map(data_util, path)
    check_map(m, dev_sequences, dim, f"ESM2-{dim}")
    if set(m) != set(dev_sequences):
        raise RuntimeError(f"ESM2-{dim}: output keys do not exactly match development sequences.")
    del m
    gc.collect()
    return path


def cache_development_embedding(data_util, source, name, sequences, dim):
    mapping = load_map(data_util, source)
    check_map(mapping, sequences, dim, name)
    subset = {s: mapping[s] for s in sequences}
    target = CACHE / f"{name}_development_only.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    data_util.save_embeddings(list(subset), list(subset.values()), str(target))
    verify = load_map(data_util, target)
    check_map(verify, sequences, dim, name + " cached")
    if set(verify) != set(sequences):
        raise RuntimeError(f"{name}: cached file is not development-only.")
    log(f"Cached {name}: {len(verify)} sequences, {dim}-d")
    del mapping, subset, verify
    gc.collect()
    return target


def make_pipeline(mod, files, seed):
    cls = mod.StackingRegressionPipeline
    kwargs = {
        "embedding_files": {k: str(v) for k, v in files.items()},
        "physio_path": str(FEATURES["physio_path"]),
        "blosum_path": str(FEATURES["blosum_path"]),
        "sinu_path": str(FEATURES["sinu_path"]),
        "random_state": seed,
    }
    params = inspect.signature(cls).parameters
    extra = set(kwargs) - set(params)
    if extra:
        raise RuntimeError(f"Historical pipeline constructor mismatch: unsupported {extra}; signature={inspect.signature(cls)}")
    return cls(**kwargs)


def score_metrics(metric, y, pred):
    scores = metric.compute_metrics(np.asarray(y, dtype=float), np.asarray(pred, dtype=float).reshape(-1))
    aliases = {
        "Pearson_R": ("Pearson_R", "pearson", "Pearson"),
        "Spearman_R": ("Spearman_R", "spearman", "Spearman"),
        "Kendall_Tau": ("Kendall_Tau", "kendalls_tau", "kendall"),
        "RMSE": ("RMSE", "rmse"), "MAE": ("MAE", "mae"), "R2": ("R2", "r2"),
    }
    out = {}
    for name, keys in aliases.items():
        key = next((k for k in keys if k in scores), None)
        if key is None:
            raise KeyError(f"Metric {name} missing from {scores}")
        out[name] = float(scores[key])
    if not np.isfinite(list(out.values())).all():
        raise ValueError(f"Non-finite metrics: {out}")
    return out


def evaluate_fold(mod, metric, dev, fold, files, sources, label):
    train = dev[dev.cv_fold.astype(int) != fold].copy().reset_index(drop=True)
    val = dev[dev.cv_fold.astype(int) == fold].copy().reset_index(drop=True)
    if set(train.sequence) & set(val.sequence):
        raise RuntimeError(f"Fold {fold}: train/validation sequence overlap.")
    pipe = make_pipeline(mod, files, SEED)
    xtr, ytr = pipe.prepare_split(train, embedding_sources=sources, pooling="mean")
    xva, yva = pipe.prepare_split(val, embedding_sources=sources, pooling="mean")
    model = pipe.build_stacking_ensemble()
    if hasattr(model, "estimators"):
        log(f"{label}: fixed historical downstream estimators {[n for n, _ in model.estimators]}; meta={type(model.final_estimator).__name__}")
    model.fit(xtr, ytr)
    pred = model.predict(xva)
    scores = score_metrics(metric, yva, pred)
    log(f"{label} fold {fold}/5: " + " | ".join(f"{k}={v:.5f}" for k, v in scores.items()))
    row = {"Model": label, "Fold": fold, "Train_N": len(train), "Validation_N": len(val), **scores}
    del pipe, model, xtr, ytr, xva, yva, pred
    gc.collect()
    return row


def fold_cross_attention(cross, data_util, prot, esm, train_seq, val_seq, fold):
    # The fusion encoder sees only outer-training sequences. Validation sequences
    # are used only after fitting, to extract fused representations.
    trp = {s: prot[s] for s in train_seq}
    tre = {s: esm[s] for s in train_seq}
    vap = {s: prot[s] for s in val_seq}
    vae = {s: esm[s] for s in val_seq}
    cross.set_seed(SEED + fold)
    checkpoint = CKPT / f"cross_attention_fold_{fold}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    cross.BEST_MODEL_FILE = checkpoint
    log(f"Training cross-attention fold {fold}: train={len(trp)}, validation inference={len(vap)}")
    model, train_dataset = cross.train_fusion_model(trp, tre)
    tr_s, tr_e = cross.extract_fused_embeddings(model, train_dataset)
    val_dataset = cross.FusionDataset(vap, vae)
    va_s, va_e = cross.extract_fused_embeddings(model, val_dataset)
    if set(tr_s) != set(train_seq) or set(va_s) != set(val_seq) or set(tr_s) & set(va_s):
        raise RuntimeError(f"Cross-attention fold {fold}: fused sequence coverage mismatch.")
    combined = dict(zip(tr_s, tr_e))
    combined.update(dict(zip(va_s, va_e)))
    target = FUSED / f"cross_attention_fold_{fold}.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    data_util.save_embeddings(list(combined), list(combined.values()), str(target))
    verify = data_util.load_embeddings(str(target))
    if set(verify) != set(train_seq) | set(val_seq):
        raise RuntimeError(f"Cross-attention fold {fold}: saved embedding coverage mismatch.")
    log(f"Cross-attention fold {fold}: fused embeddings saved ({len(verify)} sequences).")
    del trp, tre, vap, vae, model, train_dataset, val_dataset, tr_e, va_e, combined, verify
    gc.collect()
    return target


def save_summary(fold_df):
    rows = []
    for name in MODELS:
        sub = fold_df[fold_df.Model == name]
        if len(sub) != 5:
            raise RuntimeError(f"{name}: expected 5 fold results, got {len(sub)}")
        row = {"model": name}
        for metric in METRICS:
            vals = sub[metric].astype(float).to_numpy()
            row[f"{metric.lower()}_mean"] = float(np.mean(vals))
            row[f"{metric.lower()}_sd"] = float(np.std(vals, ddof=1))
        rows.append(row)
    heat = pd.DataFrame(rows)
    heat.to_csv(HEATMAP_CSV, index=False)
    full = []
    for name in MODELS:
        sub = fold_df[fold_df.Model == name]
        row = {"Model": name, "Folds": len(sub)}
        for metric in METRICS:
            vals = sub[metric].astype(float).to_numpy()
            row[f"{metric}_Mean"] = float(np.mean(vals))
            row[f"{metric}_SD"] = float(np.std(vals, ddof=1))
        full.append(row)
    pd.DataFrame(full).to_csv(SUMMARY_CSV, index=False)


def main():
    for p in (OUT, CACHE, CKPT, FUSED, PLOT_OUT, ESM_DIR):
        p.mkdir(parents=True, exist_ok=True)
    log("=" * 76)
    log("PEPMETASTACK PLM REPRESENTATION ABLATION: FIVE-FOLD VALIDATION ONLY")
    log("Independent test set is not used.")

    dev = development_data()
    seqs = dev.sequence.tolist()
    import data_util

    # ESM2 320 already exists and is validated; 640 is extracted if absent.
    extract_esm2(data_util, seqs, 320)
    extract_esm2(data_util, seqs, 640)

    sources = {
        "esm320": (ESM_FILES[320], 320),
        "esm640": (ESM_FILES[640], 640),
        "esm1280": (ESM_FILES[1280], 1280),
        "prostt5": (PLM_FILES["prostt5"], 1024),
        "prott5": (PLM_FILES["prott5"], 1024),
        "ft_prott5": (PLM_FILES["ft_prott5"], 1024),
    }
    cached = {}
    for name, (path, dim) in sources.items():
        cached[name] = cache_development_embedding(data_util, path, name, seqs, dim)
    for name, path in FEATURES.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing engineered feature file: {path}")

    mod, commit = load_historical_pipeline()
    if not hasattr(mod, "Metric"):
        raise RuntimeError("Historical PLM module does not expose Metric.")
    metric = mod.Metric("RegressionMetrics")
    CONFIG_JSON.write_text(json.dumps({
        "historical_pipeline_commit": commit,
        "seed": SEED,
        "development_sequences": len(dev),
        "outer_folds": 5,
        "independent_test_used": False,
        "representations": MODELS,
        "engineered_features": ["physicochemical", "BLOSUM62", "sinusoidal"],
        "pfeature": False,
        "cross_attention": "trained separately within each outer-training fold",
    }, indent=2), encoding="utf-8")

    if FOLD_CSV.exists():
        results = pd.read_csv(FOLD_CSV).to_dict("records")
        completed = {(str(r["Model"]), int(r["Fold"])) for r in results}
        log(f"Resume mode: {len(completed)} fold results already saved.")
    else:
        results, completed = [], set()

    configs = [
        ("ESM-2 320-d", {"plm": cached["esm320"]}, ["plm"]),
        ("ESM-2 640-d", {"plm": cached["esm640"]}, ["plm"]),
        ("ESM-2 1280-d", {"plm": cached["esm1280"]}, ["plm"]),
        ("ProstT5", {"plm": cached["prostt5"]}, ["plm"]),
        ("ProtT5", {"plm": cached["prott5"]}, ["plm"]),
        ("ProtT5+ESM, Concatenation", {"prott5": cached["prott5"], "esm2": cached["esm1280"]}, ["prott5", "esm2"]),
        ("AMP-fine-tuned ProtT5", {"plm": cached["ft_prott5"]}, ["plm"]),
    ]
    for label, files, embedding_sources in configs:
        for fold in range(1, 6):
            if (label, fold) in completed:
                log(f"SKIP completed {label}, fold {fold}")
                continue
            row = evaluate_fold(mod, metric, dev, fold, files, embedding_sources, label)
            results.append(row)
            pd.DataFrame(results).to_csv(FOLD_CSV, index=False)

    # Fold-specific ProtT5 + ESM2 residue-level cross-attention.
    cross_path = ROOT / "ridge_regression_cross_attn_fusion.py"
    cross = import_path("plm_cross_attention", cross_path)
    prot = load_map(data_util, cached["prott5"])
    esm = load_map(data_util, cached["esm1280"])
    for fold in range(1, 6):
        label = "ProtT5+ESM, Cross Attention"
        if (label, fold) in completed:
            log(f"SKIP completed {label}, fold {fold}")
            continue
        tr = dev[dev.cv_fold.astype(int) != fold].sequence.tolist()
        va = dev[dev.cv_fold.astype(int) == fold].sequence.tolist()
        fused_file = fold_cross_attention(cross, data_util, prot, esm, tr, va, fold)
        row = evaluate_fold(mod, metric, dev, fold, {"fusion": fused_file}, ["fusion"], label)
        results.append(row)
        pd.DataFrame(results).to_csv(FOLD_CSV, index=False)

    fold_df = pd.DataFrame(results)
    expected = {(m, f) for m in MODELS for f in range(1, 6)}
    observed = {(str(r.Model), int(r.Fold)) for r in fold_df.itertuples()}
    if expected != observed or fold_df.duplicated(["Model", "Fold"]).any():
        raise RuntimeError(f"Incomplete/duplicate fold results. Missing={sorted(expected-observed)}")
    fold_df = fold_df.sort_values(["Model", "Fold"])
    fold_df.to_csv(FOLD_CSV, index=False)
    save_summary(fold_df)

    plot_file = ROOT / "plot_plm_representations_heatmap.py"
    if plot_file.is_file():
        plot = import_path("plm_validation_heatmap", plot_file)
        plot.make_figure(plot.read_plm_csv(HEATMAP_CSV), PLOT_OUT,
                         "pepmetastack_plm_heatmap_validation", width=6.6, height=3.5, dpi=600)
    else:
        log("WARNING: heatmap plotting script missing; CSVs saved.")

    log("=" * 76)
    log("PLM VALIDATION ABLATION COMPLETED: 8 representations x 5 folds = 40")
    log(f"Fold metrics: {FOLD_CSV}")
    log(f"Full summary: {SUMMARY_CSV}")
    log(f"Heatmap CSV: {HEATMAP_CSV}")
    log(f"Figures: {PLOT_OUT}")
    log("Independent test used: NO")
    log(pd.read_csv(SUMMARY_CSV).to_string(index=False))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("Interrupted. Completed folds are saved; rerun to resume.")
        raise
    except Exception:
        traceback.print_exc()
        log(f"Pipeline stopped. Inspect the traceback. Completed results remain in {OUT}.")
        raise
