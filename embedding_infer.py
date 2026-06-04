"""
embedding_infer.py
==================
Run the trained LSTM encoder to produce a fixed-size behavioral embedding
for every transaction in every split.

The embedding is the final hidden state h_n[-1] of the LSTM — a 64-dim vector
that encodes "what has this card been doing recently" in a way the LSTM learned
is predictive of fraud.

Run:  python embedding_infer.py

Leakage guarantee:
  Uses the seq_scaler.pkl that was fit on train data only.
  Model weights come from lstm_encoder.pt (best val checkpoint).
  Test split is transformed with the same train scaler — no information leakage.

Inputs:
  outputs/hybrid/splits/seq_{train,val,test}.npz
  outputs/hybrid/models/lstm_encoder.pt
  outputs/hybrid/models/seq_scaler.pkl
  outputs/hybrid/models/lstm_config.json

Outputs:
  outputs/hybrid/features/emb_{train,val,test}.parquet
  Schema per file:
    row_id          string   — joins back to tabular_*.parquet
    emb_000..063    float32  — 64-dim LSTM embedding (hidden_dim columns)
    history_length  int16    — actual prior transactions seen (0 = cold start)
"""

import json
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent
SPLITS_DIR = SCRIPT_DIR / "outputs" / "hybrid" / "splits"
MODELS_DIR = SCRIPT_DIR / "outputs" / "hybrid" / "models"
OUT_DIR    = SCRIPT_DIR / "outputs" / "hybrid" / "features"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 4096
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")


# ─── Model definition (must match lstm_train.py exactly) ─────────────────────
class LSTMEncoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int,
                 num_layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.drop       = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, 1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.lstm(x)
        return self.drop(h_n[-1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encode(x)).squeeze(-1)


# ─── Step 1: Load model and scaler ───────────────────────────────────────────
print("\n[1/3] Loading LSTM model and scaler ...")

with open(MODELS_DIR / "lstm_config.json") as f:
    cfg = json.load(f)

model = LSTMEncoder(
    cfg["input_dim"], cfg["hidden_dim"], cfg["num_layers"], cfg["dropout"]
).to(DEVICE)

state = torch.load(MODELS_DIR / "lstm_encoder.pt", map_location=DEVICE)
model.load_state_dict(state)
model.eval()

HIDDEN_DIM = cfg["hidden_dim"]
T          = cfg["T"]
d          = cfg["input_dim"]
emb_cols   = [f"emb_{i:03d}" for i in range(HIDDEN_DIM)]

print(f"  Model: {cfg['num_layers']}-layer LSTM  hidden={HIDDEN_DIM}  T={T}  d={d}")
print(f"  Best checkpoint: epoch={cfg['best_epoch']}  val PR-AUC={cfg['best_val_pr_auc']:.4f}")

scaler = joblib.load(MODELS_DIR / "seq_scaler.pkl")
print(f"  Scaler loaded (fit on train only).")


# ─── Step 2: Infer embeddings for all splits ─────────────────────────────────
print("\n[2/3] Running inference ...")

def infer_split(split_name: str) -> None:
    """
    Load raw sequences for one split, apply train scaler, run LSTM encoder,
    and save embeddings as parquet keyed by row_id.
    """
    print(f"\n  [{split_name}]")
    data     = np.load(SPLITS_DIR / f"seq_{split_name}.npz", allow_pickle=True)
    X_seq    = data["X_seq"]           # [n, T, d]  raw (unscaled)
    hist_len = data["history_length"]  # [n]
    row_ids  = data["row_id"]          # [n]  string
    n        = len(row_ids)

    # Apply the train-fitted scaler (transform only — never fit on val/test)
    X_scaled = (
        scaler.transform(X_seq.reshape(-1, d))
              .reshape(n, T, d)
              .astype(np.float32)
    )

    # Run encoder in batches
    embeddings = np.zeros((n, HIDDEN_DIM), dtype=np.float32)
    for start in range(0, n, BATCH_SIZE):
        end   = min(start + BATCH_SIZE, n)
        batch = torch.from_numpy(X_scaled[start:end]).to(DEVICE)
        with torch.no_grad():
            emb = model.encode(batch).cpu().numpy()
        embeddings[start:end] = emb

    # Sanity check: no NaNs in embeddings
    nan_count = np.isnan(embeddings).sum()
    if nan_count:
        raise RuntimeError(
            f"NaN detected in {split_name} embeddings ({nan_count} values). "
            "Check LSTM training and scaler."
        )

    # Assemble output dataframe
    df_emb = pd.DataFrame(embeddings, columns=emb_cols)
    df_emb.insert(0, "row_id", row_ids)
    df_emb["history_length"] = hist_len

    out_path = OUT_DIR / f"emb_{split_name}.parquet"
    df_emb.to_parquet(out_path, index=False)

    cold_start = (hist_len == 0).sum()
    print(f"    Shape:        {df_emb.shape}")
    print(f"    Cold starts:  {cold_start:,} ({cold_start/n*100:.1f}% cards with no prior history)")
    print(f"    Emb range:    [{embeddings.min():.3f}, {embeddings.max():.3f}]")
    print(f"    Saved:        {out_path.name}")


for split in ["train", "val", "test"]:
    infer_split(split)


# ─── Step 3: Quick join-integrity check ──────────────────────────────────────
print("\n[3/3] Verifying row_id join integrity ...")
for split in ["train", "val", "test"]:
    tab  = pd.read_parquet(SPLITS_DIR / f"tabular_{split}.parquet", columns=["row_id"])
    emb  = pd.read_parquet(OUT_DIR    / f"emb_{split}.parquet",     columns=["row_id"])
    n_tab, n_emb = len(tab), len(emb)
    n_match = tab["row_id"].isin(emb["row_id"].values).sum()
    status  = "OK" if n_match == n_tab == n_emb else "MISMATCH"
    print(f"  {split:5s}: tabular={n_tab:,}  emb={n_emb:,}  matched={n_match:,}  [{status}]")
    if status != "OK":
        raise RuntimeError(
            f"row_id join integrity failed for {split}. "
            "tabular and embedding row counts must be identical."
        )

print("\nDone. Next: python hybrid_lgbm.py")
