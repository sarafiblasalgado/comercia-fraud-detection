"""
lstm_train.py
=============
Train a 2-layer LSTM behavioral encoder on sequence-only data.
Optimises for PR-AUC on validation set with early stopping.
Saves the best model weights and train-fitted scaler for embedding_infer.py.

Run:  python lstm_train.py

Architecture:
  Input:  [batch, T, d]  (d sequence features per timestep)
  LSTM:   2 layers, hidden_dim=64, dropout=0.3
  Head:   Linear(64, 1)  — binary fraud classifier
  Embed:  final hidden state h_n[-1]  [batch, 64]

Leakage guarantee:
  StandardScaler fit on train split only.
  Val and test sequences are transformed with the train scaler (in infer step).

Inputs:
  outputs/hybrid/splits/seq_train.npz
  outputs/hybrid/splits/seq_val.npz
  outputs/hybrid/splits/feature_spec.json

Outputs:
  outputs/hybrid/models/lstm_encoder.pt        — best model weights
  outputs/hybrid/models/seq_scaler.pkl         — StandardScaler fit on train
  outputs/hybrid/models/lstm_config.json       — architecture + training config
  outputs/hybrid/results/lstm_training_history.csv
  outputs/hybrid/results/lstm_val_metrics.json
"""

import json
import time
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score
from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────
SCRIPT_DIR  = Path(__file__).parent
SPLITS_DIR  = SCRIPT_DIR / "outputs" / "hybrid" / "splits"
OUT_MODELS  = SCRIPT_DIR / "outputs" / "hybrid" / "models"
OUT_RESULTS = SCRIPT_DIR / "outputs" / "hybrid" / "results"
OUT_MODELS.mkdir(parents=True, exist_ok=True)
OUT_RESULTS.mkdir(parents=True, exist_ok=True)

# ─── Config ───────────────────────────────────────────────────────────────────
HIDDEN_DIM   = 64
NUM_LAYERS   = 2
DROPOUT      = 0.3
BATCH_SIZE   = 2048
MAX_EPOCHS   = 50
PATIENCE     = 7       # early stopping: epochs with no val PR-AUC improvement
LR           = 1e-3
WEIGHT_DECAY = 1e-4
RANDOM_SEED  = 42

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {DEVICE}")


# ─── Model ────────────────────────────────────────────────────────────────────
class LSTMEncoder(nn.Module):
    """
    2-layer LSTM behavioral encoder.

    During training: forward() returns raw logits for BCEWithLogitsLoss.
    During inference: encode() returns the final hidden state as a fixed-size
    embedding vector — this is what gets fed to LightGBM.

    The classifier head is trained end-to-end on the fraud label so the LSTM
    learns to compress exactly the behavioral patterns that predict fraud,
    not just reconstruct the sequence.
    """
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
        """
        Args:  x  [batch, T, input_dim]
        Returns:   [batch, hidden_dim]  — final hidden state (last layer)
        """
        _, (h_n, _) = self.lstm(x)   # h_n: [num_layers, batch, hidden_dim]
        return self.drop(h_n[-1])    # last layer's hidden state

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns raw logits [batch] for BCEWithLogitsLoss."""
        return self.classifier(self.encode(x)).squeeze(-1)


# ─── Dataset ──────────────────────────────────────────────────────────────────
class SeqDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, hist_len: np.ndarray):
        self.X  = torch.from_numpy(X)
        self.y  = torch.from_numpy(y)
        self.hl = torch.from_numpy(hist_len.astype(np.int16))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i], self.hl[i]


# ─── Step 1: Load sequences ───────────────────────────────────────────────────
print("\n[1/5] Loading sequence data ...")
with open(SPLITS_DIR / "feature_spec.json") as f:
    spec = json.load(f)

INPUT_DIM = spec["seq_input_dim"]
T         = spec["T"]

train_npz = np.load(SPLITS_DIR / "seq_train.npz", allow_pickle=True)
val_npz   = np.load(SPLITS_DIR / "seq_val.npz",   allow_pickle=True)

X_tr  = train_npz["X_seq"]                     # [n_tr, T, d]
y_tr  = train_npz["y"].astype(np.float32)
hl_tr = train_npz["history_length"]

X_val  = val_npz["X_seq"]
y_val  = val_npz["y"].astype(np.float32)
hl_val = val_npz["history_length"]

n_tr, _, d = X_tr.shape
print(f"  Train:  {X_tr.shape}   fraud={int(y_tr.sum()):,}  ({y_tr.mean()*100:.3f}%)")
print(f"  Val:    {X_val.shape}  fraud={int(y_val.sum()):,}  ({y_val.mean()*100:.3f}%)")

fraud_count = int(y_tr.sum())
legit_count = n_tr - fraud_count
print(f"  Class ratio  legit:fraud = {legit_count // fraud_count}:1")


# ─── Step 2: Fit scaler on train only ────────────────────────────────────────
print("\n[2/5] Fitting StandardScaler on train sequences ...")
# Reshape to [n*T, d] to compute per-feature statistics across all timesteps
scaler   = StandardScaler()
scaler.fit(X_tr.reshape(-1, d))

X_tr_sc  = scaler.transform(X_tr.reshape(-1, d)).reshape(n_tr, T, d).astype(np.float32)
n_val    = len(y_val)
X_val_sc = scaler.transform(X_val.reshape(-1, d)).reshape(n_val, T, d).astype(np.float32)

joblib.dump(scaler, OUT_MODELS / "seq_scaler.pkl")
print(f"  Scaler saved.  Feature means (first 4): {scaler.mean_[:4].round(3)}")


# ─── Step 3: DataLoaders ─────────────────────────────────────────────────────
print("\n[3/5] Building DataLoaders ...")

# WeightedRandomSampler: oversample minority class to present balanced batches.
# This is the per-sample equivalent of scale_pos_weight in LightGBM.
sample_weights = np.where(
    y_tr == 1,
    n_tr / (2.0 * fraud_count),
    n_tr / (2.0 * legit_count),
).astype(np.float32)

sampler = WeightedRandomSampler(
    weights=torch.from_numpy(sample_weights),
    num_samples=n_tr,
    replacement=True,
)

train_ds = SeqDataset(X_tr_sc,  y_tr,  hl_tr)
val_ds   = SeqDataset(X_val_sc, y_val, hl_val)

train_loader = DataLoader(
    train_ds, batch_size=BATCH_SIZE, sampler=sampler,
    num_workers=0, pin_memory=(DEVICE.type == "cuda"),
)
val_loader = DataLoader(
    val_ds, batch_size=BATCH_SIZE * 2, shuffle=False,
    num_workers=0,
)
print(f"  Train batches: {len(train_loader)}   Val batches: {len(val_loader)}")


# ─── Step 4: Train ────────────────────────────────────────────────────────────
print("\n[4/5] Training LSTM ...")

model = LSTMEncoder(INPUT_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"  Parameters: {n_params:,}  ({n_params/1e3:.1f}K)")

# BCEWithLogitsLoss pos_weight mirrors the class imbalance.
# Combined with WeightedRandomSampler this gives stable gradient signal
# without needing SMOTE or manual upsampling.
pos_weight = torch.tensor([legit_count / fraud_count], dtype=torch.float32).to(DEVICE)
criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer  = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler  = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5, patience=3,
)

best_pr_auc       = 0.0
best_epoch        = 0
epochs_no_improve = 0
history           = []

print(f"\n  {'Epoch':>5}  {'TrainLoss':>10}  {'ValLoss':>10}  "
      f"{'PR-AUC':>8}  {'ROC-AUC':>8}  {'Time':>6}")
print(f"  {'-'*60}")

for epoch in range(1, MAX_EPOCHS + 1):
    t0 = time.time()

    # ── Train pass ────────────────────────────────────────────────────────────
    model.train()
    train_loss = 0.0
    for X_batch, y_batch, _ in train_loader:
        X_batch = X_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)
        optimizer.zero_grad()
        logits = model(X_batch)
        loss   = criterion(logits, y_batch)
        loss.backward()
        # Gradient clipping prevents exploding gradients in deep LSTM
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        train_loss += loss.item() * len(y_batch)
    train_loss /= len(train_ds)

    # ── Val pass ──────────────────────────────────────────────────────────────
    model.eval()
    val_probs_list = []
    val_y_list     = []
    val_loss       = 0.0
    with torch.no_grad():
        for X_batch, y_batch, _ in val_loader:
            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)
            logits  = model(X_batch)
            val_loss += criterion(logits, y_batch).item() * len(y_batch)
            val_probs_list.append(torch.sigmoid(logits).cpu().numpy())
            val_y_list.append(y_batch.cpu().numpy())
    val_loss /= len(val_ds)

    val_probs  = np.concatenate(val_probs_list)
    val_y_true = np.concatenate(val_y_list)
    pr_auc     = average_precision_score(val_y_true, val_probs)
    roc_auc    = roc_auc_score(val_y_true, val_probs)

    scheduler.step(pr_auc)
    elapsed = time.time() - t0

    row = dict(epoch=epoch, train_loss=round(train_loss, 6),
               val_loss=round(val_loss, 6), val_pr_auc=round(pr_auc, 6),
               val_roc_auc=round(roc_auc, 6), elapsed_s=round(elapsed, 1))
    history.append(row)

    marker = ""
    if pr_auc > best_pr_auc + 1e-5:
        best_pr_auc       = pr_auc
        best_epoch        = epoch
        epochs_no_improve = 0
        torch.save(model.state_dict(), OUT_MODELS / "lstm_encoder.pt")
        marker = "  ✓ best"
    else:
        epochs_no_improve += 1

    print(f"  {epoch:5d}  {train_loss:10.4f}  {val_loss:10.4f}  "
          f"{pr_auc:8.4f}  {roc_auc:8.4f}  {elapsed:5.1f}s{marker}")

    if epochs_no_improve >= PATIENCE:
        print(f"\n  Early stopping: no improvement for {PATIENCE} consecutive epochs.")
        break

print(f"\n  Best: epoch={best_epoch}  val PR-AUC={best_pr_auc:.4f}")


# ─── Step 5: Save outputs ─────────────────────────────────────────────────────
print("\n[5/5] Saving outputs ...")

pd.DataFrame(history).to_csv(OUT_RESULTS / "lstm_training_history.csv", index=False)

lstm_config = {
    "input_dim":       INPUT_DIM,
    "hidden_dim":      HIDDEN_DIM,
    "num_layers":      NUM_LAYERS,
    "dropout":         DROPOUT,
    "T":               T,
    "best_epoch":      best_epoch,
    "best_val_pr_auc": round(best_pr_auc, 6),
}
with open(OUT_MODELS / "lstm_config.json", "w") as f:
    json.dump(lstm_config, f, indent=2)

with open(OUT_RESULTS / "lstm_val_metrics.json", "w") as f:
    json.dump(history[best_epoch - 1], f, indent=2)

print("  lstm_encoder.pt        — best model weights")
print("  seq_scaler.pkl         — StandardScaler (train only)")
print("  lstm_config.json       — architecture config")
print("  lstm_training_history.csv")
print("  lstm_val_metrics.json")
print("\nDone. Next: python embedding_infer.py")
