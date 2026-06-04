"""
sequence_builder.py  (Sara's branch)
=====================================
Builds leakage-safe sequence tensors from merged_features_v2.csv using
Sara's 80/10/10 chronological split and an enhanced feature set that
includes the denial-acceleration trajectory — the key signal missing from
Ella's original 14-feature sequences.

Key difference vs Ella's version:
  - Split: 80/10/10 by row-count chronological (matches fraud_model_pipeline.py)
  - SEQ_FEATURES: 17 features including pan_denial_count_7d (denial trajectory)
  - DATA_PATH: Sara's merged_features_v2.csv (65 cols, full feature set)
  - surrogate_id: generated from sorted row position (not in CSV)

Run:  python sequence_builder.py

Outputs (outputs/hybrid/splits/):
  tabular_{train,val,test}.parquet
  seq_{train,val,test}.npz
  feature_spec.json  split_manifest.json
"""

import json, gc
import numpy as np
import pandas as pd
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
DATA_PATH  = SCRIPT_DIR / "outputs" / "features" / "merged_features_v2.csv"
OUT_DIR    = SCRIPT_DIR / "outputs" / "hybrid" / "splits"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ENTITY_COL = "PAN"
TARGET_COL = "IND_FRAUDE"
DATE_COL   = "FECHA_DT"
T          = 20        # sequence window length (prior transactions per card)

# 80/10/10 chronological split — matches fraud_model_pipeline.py exactly
TRAIN_SIZE = 0.80
VAL_SIZE   = 0.10

# Enhanced sequence features — key additions vs Ella's 14:
#   pan_denial_count_7d : denial-acceleration trajectory (ring attack signature)
#   pan_has_denial      : cumulative denial flag changes as denials accumulate
#   is_round_amount     : card-testing probe signal
SEQ_FEATURES = [
    # Per-transaction behavioral signals (Ella's 14)
    "IMPORTE_EURO", "amount_eur_abs", "is_negative_amount", "has_fx_discrepancy",
    "is_mit", "is_moto", "tx_hour", "tx_month", "is_weekend", "is_night",
    "is_foreign_issuer", "is_non_eea_issuer", "is_non_euro", "is_debit",
    # Sara's additions — denial trajectory and card-testing signals
    "is_round_amount",      # round amounts signal card-testing per transaction
    "pan_denial_count_7d",  # denial acceleration — LSTM sees the surge trajectory
    "pan_has_denial",       # cumulative flag: card acquires denial history over time
]  # d = 17

TABULAR_EXCLUDE = frozenset([
    TARGET_COL, DATE_COL, ENTITY_COL,
    "OPE_ID", "FUC_NORM",
])

# ── Load ──────────────────────────────────────────────────────────────────────
print("[1/6] Loading merged_features_v2.csv ...")
df = pd.read_csv(DATA_PATH, low_memory=False)
df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")
print(f"  {len(df):,} rows × {df.shape[1]} cols")

n_bad = df[DATE_COL].isna().sum()
if n_bad:
    print(f"  WARNING: {n_bad:,} unparseable dates — dropping")
    df = df.dropna(subset=[DATE_COL]).reset_index(drop=True)

# ── Validate required columns ─────────────────────────────────────────────────
print("[2/6] Validating columns ...")
missing = (set(SEQ_FEATURES) | {ENTITY_COL, TARGET_COL, DATE_COL}) - set(df.columns)
if missing:
    raise ValueError(f"Missing columns: {missing}\nRe-run phase1_merge_annotated.py")
print(f"  All required columns present (d={len(SEQ_FEATURES)} sequence features).")

# ── Sort chronologically then split 80/10/10 by row count ────────────────────
print("[3/6] Sorting by date and splitting 80/10/10 ...")
df.sort_values(DATE_COL, inplace=True)
df.reset_index(drop=True, inplace=True)

n       = len(df)
n_train = int(n * TRAIN_SIZE)
n_val   = int(n * (TRAIN_SIZE + VAL_SIZE))

# Surrogate row key (OPE_ID is non-unique)
df["surrogate_id"] = df.index.astype(str)

train_mask = pd.Series(False, index=df.index); train_mask.iloc[:n_train]    = True
val_mask   = pd.Series(False, index=df.index); val_mask.iloc[n_train:n_val] = True
test_mask  = pd.Series(False, index=df.index); test_mask.iloc[n_val:]       = True

print(f"\n  {'Split':<8} {'Rows':>10}  {'Fraud':>8}  {'Fraud%':>7}  {'Date range'}")
print(f"  {'-'*65}")
for name, mask in [("train", train_mask), ("val", val_mask), ("test", test_mask)]:
    nr = mask.sum(); nf = df.loc[mask, TARGET_COL].sum()
    d0 = df.loc[mask, DATE_COL].min().date(); d1 = df.loc[mask, DATE_COL].max().date()
    print(f"  {name:<8} {nr:>10,}  {nf:>8,}  {nf/nr*100:>6.3f}%  {d0} → {d1}")
print()

# ── Now re-sort by [ENTITY, DATE] for sequence building ───────────────────────
# (sequences need card-grouped order; split boundaries are already defined)
print("[4/6] Re-sorting by [PAN, DATE] for sequence construction ...")
df.sort_values([ENTITY_COL, DATE_COL], inplace=True)
df.reset_index(drop=True, inplace=True)

# Rebuild masks after sort using surrogate_id
train_ids = set(df["surrogate_id"].values[train_mask.values[df.index]])
# simpler: just re-use date boundaries
train_cutoff = df[DATE_COL].iloc[n_train - 1]
val_cutoff   = df[DATE_COL].iloc[n_val   - 1]

train_mask2 = df[DATE_COL] <= train_cutoff
val_mask2   = (df[DATE_COL] > train_cutoff) & (df[DATE_COL] <= val_cutoff)
test_mask2  = df[DATE_COL] > val_cutoff

# Group boundary index for sequence windows
all_pans   = df[ENTITY_COL].values
pan_change = np.concatenate([[True], all_pans[1:] != all_pans[:-1]])
grp_starts = np.where(pan_change)[0]
row_to_grp_start = grp_starts[
    np.searchsorted(grp_starts, np.arange(len(df)), side="right") - 1
]

all_vals = df[SEQ_FEATURES].values.astype(np.float32)

def build_sequences(split_mask):
    split_idx = np.where(split_mask.values)[0]
    n = len(split_idx)
    d = len(SEQ_FEATURES)
    mem_gb = n * T * d * 4 / 1e9
    print(f"    Allocating X_seq [{n:,} × {T} × {d}]  ≈ {mem_gb:.2f} GB ...")
    t_range  = np.arange(T, dtype=np.int64)
    raw_hist = split_idx[:, None].astype(np.int64) - T + t_range
    gs       = row_to_grp_start[split_idx]
    pad_mask = (raw_hist < gs[:, None]) | (raw_hist >= split_idx[:, None])
    safe_idx = np.clip(raw_hist, 0, len(df) - 1).astype(np.int64)
    X_seq    = all_vals[safe_idx]
    X_seq[pad_mask] = 0.0
    hist_len = (~pad_mask).sum(axis=1).astype(np.int16)
    row_ids  = df["surrogate_id"].values[split_idx]
    y        = df[TARGET_COL].values[split_idx].astype(np.int8)
    return X_seq, hist_len, row_ids, y

for split_name, mask in [("train", train_mask2), ("val", val_mask2), ("test", test_mask2)]:
    print(f"  [{split_name}]")
    X_seq, hist_len, row_ids, y = build_sequences(mask)
    np.savez_compressed(
        OUT_DIR / f"seq_{split_name}.npz",
        X_seq=X_seq, history_length=hist_len, row_id=row_ids, y=y,
    )
    print(f"    Saved seq_{split_name}.npz  shape={X_seq.shape}  "
          f"fraud={int(y.sum())}  mean_hist_len={hist_len.mean():.1f}")
    del X_seq, hist_len, row_ids, y; gc.collect()

# ── Tabular parquet splits ────────────────────────────────────────────────────
print("[5/6] Saving tabular parquet splits ...")
tab_feat_cols = [c for c in df.columns if c not in TABULAR_EXCLUDE]
meta_cols     = ["surrogate_id", ENTITY_COL, DATE_COL, TARGET_COL]
keep_cols     = meta_cols + [c for c in tab_feat_cols if c not in meta_cols]

for split_name, mask in [("train", train_mask2), ("val", val_mask2), ("test", test_mask2)]:
    chunk = df.loc[mask, keep_cols].copy()
    chunk = chunk.rename(columns={"surrogate_id": "row_id", ENTITY_COL: "entity_id"})
    chunk.to_parquet(OUT_DIR / f"tabular_{split_name}.parquet", index=False)
    print(f"  Saved tabular_{split_name}.parquet  {chunk.shape[0]:,} rows × {chunk.shape[1]} cols")
    del chunk; gc.collect()

# ── Metadata ──────────────────────────────────────────────────────────────────
print("[6/6] Writing metadata ...")
with open(OUT_DIR / "feature_spec.json", "w") as f:
    json.dump({"seq_features": SEQ_FEATURES, "seq_input_dim": len(SEQ_FEATURES),
               "T": T, "entity_col": ENTITY_COL, "target_col": TARGET_COL,
               "date_col": DATE_COL}, f, indent=2)
with open(OUT_DIR / "split_manifest.json", "w") as f:
    json.dump({"train_size": TRAIN_SIZE, "val_size": VAL_SIZE, "T": T,
               "seq_features": SEQ_FEATURES,
               "n_train": int(train_mask2.sum()), "n_val": int(val_mask2.sum()),
               "n_test": int(test_mask2.sum())}, f, indent=2)

print("\nDone. Next: python lstm_train.py")
