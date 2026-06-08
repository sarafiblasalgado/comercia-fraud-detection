"""
Merchant-Level Fraud Risk — Neural Network v2 (PyTorch)
=======================================================
Three improvements over v1:

  1. LightGBM features     Per-merchant aggregated transaction-level risk scores
                           from the Tier-1 model (avg / max / std probability and
                           fraction above decision threshold). Adds the strongest
                           signal available — the transaction model's opinion.

  2. Stratified 5-fold CV  With only ~77 high-risk merchants a single split gives
                           unreliable metrics (one misclassification = ±9% recall).
                           CV gives mean ± std across 5 independent folds.

  3. Temperature scaling   Post-hoc calibration so output probabilities are
                           meaningful risk scores (not just ranks). Fits a single
                           parameter T on a held-out calibration set.

Inputs
──────
  merged_features_v2.csv   (phase1_merge_annotated.py)
  fraud_model_lgbm.pkl     (fraud_model_pipeline.py)   ← skipped if not found
  fraud_encoders.pkl       (fraud_model_pipeline.py)   ← skipped if not found

Outputs
───────
  merchant_features.csv
  merchant_nn_model.pt              trained model weights + config
  merchant_nn_encoders.pkl          fitted encoders / scaler
  merchant_nn_temperature.pt        calibration temperature T
  merchant_cv_results.csv           per-fold metrics
  merchant_results_table.csv        final model metrics
  merchant_cv_metrics.png
  merchant_confusion_matrix.png
  merchant_pr_curve.png
  merchant_threshold_sensitivity.png
  merchant_feature_importance.png
  merchant_training_curve.png
  merchant_calibration_curve.png
  merchant_business_impact_summary.txt
"""

import re, time, warnings, gc
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import joblib
import category_encoders as ce
from sklearn.preprocessing    import StandardScaler, OneHotEncoder
from sklearn.model_selection  import train_test_split, StratifiedKFold
from sklearn.calibration      import calibration_curve
from sklearn.metrics import (
    confusion_matrix, precision_recall_curve, roc_auc_score,
    recall_score, precision_score, average_precision_score,
)

warnings.filterwarnings('ignore')

# ─── CONFIG ──────────────────────────────────────────────────────────────────
SCRIPT_DIR    = Path(__file__).parent
# Use parquet cache (882 MB, loads in ~2s) — fallback to CSV if not found
PARQUET_PATH  = SCRIPT_DIR / 'outputs' / 'features' / 'merged_features_v2.parquet'
DATA_PATH     = SCRIPT_DIR / 'outputs' / 'features' / 'merged_features_v2.csv'
LGBM_MODEL      = SCRIPT_DIR / 'outputs' / 'models' / 'fraud_model_lgbm.pkl'
LGBM_ENCODERS   = SCRIPT_DIR / 'outputs' / 'models' / 'fraud_encoders.pkl'
CATBOOST_MODEL  = SCRIPT_DIR / 'outputs' / 'models' / 'catboost_model.pkl'
OUT_MODELS    = SCRIPT_DIR / 'outputs' / 'models'
OUT_CHARTS    = SCRIPT_DIR / 'outputs' / 'charts' / 'merchant_nn'
OUT_RESULTS   = SCRIPT_DIR / 'outputs' / 'results'
OUT_FEAT      = SCRIPT_DIR / 'outputs' / 'features'
OUT_DIR       = SCRIPT_DIR / 'outputs'
for _d in (OUT_MODELS, OUT_CHARTS, OUT_RESULTS, OUT_FEAT):
    _d.mkdir(parents=True, exist_ok=True)
RANDOM_SEED   = 42
BATCH_SIZE    = 64
MAX_EPOCHS    = 300
PATIENCE      = 25
LR            = 1e-3
WEIGHT_DECAY  = 1e-4
DROPOUT_1     = 0.30
DROPOUT_2     = 0.20
N_FOLDS       = 5

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.set_num_threads(14)   # use all available CPU cores for PyTorch ops
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'\nDevice: {device}  |  PyTorch threads: {torch.get_num_threads()}')

if not PARQUET_PATH.exists() and not DATA_PATH.exists():
    raise FileNotFoundError(f'Run phase1_merge_annotated.py first → {DATA_PATH}')


# ─── HELPERS ─────────────────────────────────────────────────────────────────

def fb_score(y_true, y_prob, threshold, beta=1.0):
    """F-beta score. beta=1 → F1 (balanced), beta=2 → recall-heavy, beta=0.5 → precision-heavy."""
    y_pred = (y_prob >= threshold).astype(int)
    p = precision_score(y_true, y_pred, zero_division=0)
    r = recall_score(y_true, y_pred, zero_division=0)
    if p + r == 0:
        return 0.0
    b2 = beta ** 2
    return (1 + b2) * p * r / (b2 * p + r)


def evaluate_at_threshold(y_true, y_prob, threshold, label=''):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = fb_score(y_true, y_prob, threshold, beta=1.0)
    ap   = average_precision_score(y_true, y_prob)
    auc  = roc_auc_score(y_true, y_prob)
    print(f'\n{"─"*55}\n  {label}  |  Threshold = {threshold:.4f}\n{"─"*55}')
    print(f'  Recall={rec:.4f}  Precision={prec:.4f}  F1={f1:.4f}')
    print(f'  AUC-PR={ap:.4f}  AUC-ROC={auc:.4f}')
    print(f'  TP={tp}  FP={fp}  FN={fn}  TN={tn}\n{"─"*55}')
    return dict(recall=rec, precision=prec, f2=f1, auc_pr=ap, auc_roc=auc,
                tp=tp, fp=fp, fn=fn, tn=tn, threshold=threshold)


def tune_threshold(y_true, y_prob):
    """Max F1 subject to Recall ≥ 0.70, sweep 0.01–0.99.
    F1 balances precision and recall equally — appropriate for merchant-level
    decisions where a false investigation is as costly as a missed risk."""
    thresholds = np.arange(0.01, 0.995, 0.005)
    f1s, recs, precs = [], [], []
    for t in thresholds:
        f1s.append(fb_score(y_true, y_prob, t, beta=1.0))
        yp = (y_prob >= t).astype(int)
        recs.append(recall_score(y_true, yp, zero_division=0))
        precs.append(precision_score(y_true, yp, zero_division=0))
    valid = np.array(recs) >= 0.70
    idx   = np.where(valid)[0][np.array(f1s)[valid].argmax()] if valid.any() else np.argmax(f1s)
    return float(thresholds[idx]), thresholds, f1s, recs, precs


def get_probs(loader, mdl, temperature=None):
    mdl.eval()
    all_logits, all_labels = [], []
    with torch.no_grad():
        for xb, yb in loader:
            logits = mdl(xb.to(device)).cpu()
            if temperature is not None:
                logits = logits / max(temperature, 0.05)
            all_logits.append(logits)
            all_labels.append(yb)
    return (torch.sigmoid(torch.cat(all_logits)).numpy(),
            torch.cat(all_labels).numpy())


# ─── PYTORCH CLASSES ─────────────────────────────────────────────────────────

class MerchantDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
    def __len__(self):        return len(self.y)
    def __getitem__(self, i): return self.X[i], self.y[i]


class FraudMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(DROPOUT_1),
            nn.Linear(128, 64),        nn.BatchNorm1d(64),  nn.ReLU(), nn.Dropout(DROPOUT_2),
            nn.Linear(64, 32),         nn.ReLU(),
            nn.Linear(32, 1),
        )
    def forward(self, x): return self.net(x).squeeze(1)


# ─── ENCODING + SCALING (done per-fold to avoid leakage) ────────────────────

def encode_scale(X_tr, y_tr, X_va, num_cols, cat_te, cat_ohe):
    """Fit all encoders on X_tr only. Return scaled numpy arrays + fitted objects."""
    X_tr = X_tr.copy(); X_va = X_va.copy()

    loo = ce.LeaveOneOutEncoder(cols=cat_te, sigma=0.05, random_state=RANDOM_SEED)
    X_tr[cat_te] = loo.fit_transform(X_tr[cat_te], y_tr).astype('float32')
    X_va[cat_te] = loo.transform(X_va[cat_te]).astype('float32')

    ohe = OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False)
    ohe.fit(X_tr[cat_ohe])
    ohe_cols = list(ohe.get_feature_names_out(cat_ohe))
    for X in [X_tr, X_va]:
        arr = ohe.transform(X[cat_ohe]).astype('float32')
        tmp = pd.DataFrame(arr, columns=ohe_cols, index=X.index)
        X.drop(columns=cat_ohe, inplace=True)
        for c in ohe_cols: X[c] = tmp[c].values

    feat_cols = [c for c in (num_cols + cat_te + ohe_cols) if c in X_tr.columns]
    scaler    = StandardScaler()
    tr_arr = np.nan_to_num(scaler.fit_transform(X_tr[feat_cols].values.astype('float32')), nan=0., posinf=0., neginf=0.)
    va_arr = np.nan_to_num(scaler.transform(    X_va[feat_cols].values.astype('float32')), nan=0., posinf=0., neginf=0.)
    return tr_arr, va_arr, feat_cols, loo, ohe, scaler


# ─── TRAINING ────────────────────────────────────────────────────────────────

def train_model(X_tr, y_tr, X_va, y_va, verbose=True):
    """Train one FraudMLP. Returns model, best state, loss/AUC-PR history."""
    cc     = np.bincount(y_tr)
    sw     = (1.0 / cc)[y_tr]
    sampler = WeightedRandomSampler(sw, len(sw), replacement=True)

    tr_loader = DataLoader(MerchantDataset(X_tr, y_tr), batch_size=BATCH_SIZE, sampler=sampler)
    va_loader = DataLoader(MerchantDataset(X_va, y_va), batch_size=256, shuffle=False)

    model     = FraudMLP(X_tr.shape[1]).to(device)
    pos_w     = torch.tensor([cc[0] / cc[1]], dtype=torch.float32).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=10)

    best_ap, best_state, no_imp = -1., None, 0
    losses, aps = [], []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        ep_loss = 0.
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            ep_loss += loss.item() * len(yb)
        ep_loss /= len(tr_loader.dataset)

        val_p, val_t = get_probs(va_loader, model)
        val_ap = average_precision_score(val_t, val_p)
        scheduler.step(val_ap)
        losses.append(ep_loss); aps.append(val_ap)

        if verbose and (epoch % 25 == 0 or epoch == 1):
            print(f'      ep {epoch:>3}  loss={ep_loss:.4f}  val_AUC-PR={val_ap:.4f}')

        if val_ap > best_ap:
            best_ap    = val_ap
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_imp     = 0
        else:
            no_imp += 1
            if no_imp >= PATIENCE:
                if verbose:
                    print(f'      Early stop ep {epoch}  (best={best_ap:.4f})')
                break

    model.load_state_dict(best_state)
    return model, best_state, losses, aps


# ─── STEP 1: LOAD & AGGREGATE ─────────────────────────────────────────────────
print('\n[1/8] Loading and aggregating to merchant level...')
t0 = time.time()

if PARQUET_PATH.exists():
    df = pd.read_parquet(PARQUET_PATH)
    df['FECHA_DT'] = pd.to_datetime(df['FECHA_DT'], errors='coerce')
    print(f'   Loaded {len(df):,} rows from parquet cache  |  {time.time()-t0:.1f}s')
else:
    chunks = list(pd.read_csv(DATA_PATH, chunksize=200_000, low_memory=False))
    df     = pd.concat(chunks, ignore_index=True)
    print(f'   Loaded {len(df):,} rows from CSV  |  {time.time()-t0:.1f}s')

global_fraud_rate = df['IND_FRAUDE'].mean()
print(f'   Global transaction fraud rate: {global_fraud_rate*100:.4f}%')

AGG_SPEC = {col: agg for col, agg in {
    'IND_FRAUDE':           ['sum', 'mean'],
    'IMPORTE_EURO':         ['mean', 'std'],
    'OPE_ID':               'count',
    'is_mit':               'mean', 'is_moto':              'mean',
    'is_weekend':           'mean', 'is_night':             'mean',
    'is_foreign_issuer':    'mean', 'is_non_eea_issuer':    'mean',
    'is_non_euro':          'mean', 'is_negative_amount':   'mean',
    'has_fx_discrepancy':   'mean', 'amount_zscore':        'mean',
    'pan_tx_count_1d':        'mean', 'pan_tx_count_7d':        'mean',
    'pan_tx_count_30d':       'mean',
    'pan_denial_count_7d':    'mean', 'pan_denial_count_30d':   'mean',
}.items() if col in df.columns}

agg_df = df.groupby('FUC_NORM').agg(AGG_SPEC)
agg_df.columns = ['_'.join(c) if isinstance(c, tuple) else c for c in agg_df.columns]
agg_df.reset_index(inplace=True)

# Keep the last transaction date per merchant for chronological splitting
if 'FECHA_DT' in df.columns:
    last_tx = df.groupby('FUC_NORM')['FECHA_DT'].max().reset_index().rename(columns={'FECHA_DT': 'last_tx_date'})
    agg_df  = agg_df.merge(last_tx, on='FUC_NORM', how='left')
agg_df.rename(columns={
    'IND_FRAUDE_sum': 'fraud_count', 'IND_FRAUDE_mean': 'merchant_fraud_rate',
    'IMPORTE_EURO_mean': 'avg_amount', 'IMPORTE_EURO_std': 'std_amount',
    'OPE_ID_count': 'tx_count',
    'is_mit_mean': 'mit_ratio', 'is_moto_mean': 'moto_ratio',
    'is_weekend_mean': 'weekend_ratio', 'is_night_mean': 'night_ratio',
    'is_foreign_issuer_mean': 'foreign_issuer_ratio', 'is_non_eea_issuer_mean': 'non_eea_ratio',
    'is_non_euro_mean': 'non_euro_ratio', 'is_negative_amount_mean': 'negative_amount_ratio',
    'has_fx_discrepancy_mean': 'fx_discrepancy_ratio', 'amount_zscore_mean': 'avg_amount_zscore',
    'pan_tx_count_1d_mean': 'avg_pan_velocity_1d',
    'pan_tx_count_7d_mean': 'avg_pan_velocity_7d',
    'pan_tx_count_30d_mean': 'avg_pan_velocity_30d',
}, inplace=True)

STATIC_COLS = [c for c in [
    'SEGMENTO', 'SECTOR', 'LOCALIDAD', 'SCORE_RIESGO', 'DOMEX',
    'merchant_age_days', 'IS_MERCHANT_UNKNOWN', 'merchant_has_denials',
    'merchant_denial_count', 'merchant_denial_amt_mean', 'merchant_denial_amt_max',
    'merchant_denial_mit_ratio', 'merchant_denial_moto_ratio',
    # graph features (phase2) — static per merchant, no fraud-label leakage
    'merchant_degree_global', 'merchant_component_size', 'merchant_hits_hub',
    # time-windowed denial acceleration (merchant-level, phase1)
    'merchant_denial_count_30d',
] if c in df.columns]

static_df = df.groupby('FUC_NORM')[STATIC_COLS].first().reset_index()
merch_df  = agg_df.merge(static_df, on='FUC_NORM', how='left')

merch_df['std_amount'] = merch_df['std_amount'].fillna(0)
merch_df['cv_amount']  = (merch_df['std_amount'] / merch_df['avg_amount'].replace(0, np.nan)).fillna(0)
for col in ['tx_count', 'merchant_denial_count']:
    if col in merch_df.columns:
        merch_df[f'log_{col}'] = np.log1p(merch_df[col])

merch_df['label'] = (merch_df['merchant_fraud_rate'] > global_fraud_rate).astype(int)
print(f'   Merchants: {len(merch_df):,}  |  High-risk: {merch_df["label"].sum()} ({merch_df["label"].mean()*100:.1f}%)')


# ─── STEP 2: TRANSACTION MODEL FEEDBACK FEATURES ─────────────────────────────
# Prefer CatBoost (native categoricals, no OHE/LOO needed).
# Falls back to LightGBM if catboost_model.pkl is not found.
print('\n[2/8] Adding transaction model feedback features...')

HAS_CATBOOST = CATBOOST_MODEL.exists()
HAS_LGBM     = LGBM_MODEL.exists() and LGBM_ENCODERS.exists()

if HAS_CATBOOST:
    from catboost import CatBoostClassifier, Pool as CBPool
    cb_pkg   = joblib.load(CATBOOST_MODEL)
    cb_main  = cb_pkg['model_main']
    cb_nons  = cb_pkg['model_nonspike']
    cb_alpha = cb_pkg['alpha']        # (main_w, nonspike_w)
    cb_thr   = cb_pkg['threshold']
    cb_feats = cb_pkg['feature_cols']
    cb_cats  = cb_pkg['cat_indices']

    X_cb = df.drop(columns=['OPE_ID', 'FUC_NORM', 'FECHA_DT', 'IND_FRAUDE'], errors='ignore').copy()
    # CatBoost needs string categoricals — fill NaN with 'Unknown'
    cat_cols_cb = [cb_feats[i] for i in cb_cats if cb_feats[i] in X_cb.columns]
    for col in cat_cols_cb:
        X_cb[col] = X_cb[col].fillna('Unknown').astype(str)

    # Keep only features the model was trained on
    X_cb = X_cb[[c for c in cb_feats if c in X_cb.columns]]
    cb_pool = CBPool(X_cb, cat_features=[i for i, c in enumerate(X_cb.columns) if c in cat_cols_cb],
                     feature_names=list(X_cb.columns))

    probs = (cb_alpha[0] * cb_main.predict_proba(cb_pool)[:, 1]
           + cb_alpha[1] * cb_nons.predict_proba(cb_pool)[:, 1])

    tx_agg = (
        pd.DataFrame({'FUC_NORM': df['FUC_NORM'].values, 'prob': probs,
                      'above_thr': (probs >= cb_thr).astype(int)})
        .groupby('FUC_NORM')
        .agg(catboost_prob_mean=('prob', 'mean'), catboost_prob_max=('prob', 'max'),
             catboost_prob_std=('prob', 'std'),   catboost_pct_flagged=('above_thr', 'mean'))
        .reset_index()
    )
    tx_agg['catboost_prob_std'] = tx_agg['catboost_prob_std'].fillna(0)
    merch_df = merch_df.merge(tx_agg, on='FUC_NORM', how='left')
    TX_FEATS = ['catboost_prob_mean', 'catboost_prob_max', 'catboost_prob_std', 'catboost_pct_flagged']
    print(f'   Added 4 CatBoost feedback features (native categoricals, no OHE/LOO)')
    del X_cb, cb_pool, tx_agg, probs; gc.collect()

elif HAS_LGBM:
    lgbm_pkg   = joblib.load(LGBM_MODEL)
    lgbm_enc   = joblib.load(LGBM_ENCODERS)
    lgbm_mdl   = lgbm_pkg['model']
    lgbm_thr   = lgbm_pkg['threshold']
    top_divisa = lgbm_enc['top_divisa']
    loo_lgbm   = lgbm_enc['loo_encoder']
    ohe_lgbm   = lgbm_enc['ohe']
    feat_lgbm  = lgbm_enc['feature_cols']

    X_sc = df.drop(columns=['OPE_ID', 'FUC_NORM', 'FECHA_DT', 'IND_FRAUDE'], errors='ignore').copy()
    X_sc['DIVISA'] = X_sc['DIVISA'].where(X_sc['DIVISA'].isin(top_divisa), other='DIVISA_other')
    cat_te_l  = [c for c in ['SECTOR', 'PAIS_EMISOR', 'LOCALIDAD'] if c in X_sc.columns]
    cat_ohe_l = list(ohe_lgbm.feature_names_in_)
    for col in cat_ohe_l:
        if col not in X_sc.columns:
            X_sc[col] = 'UNKNOWN'
    X_sc[cat_te_l] = loo_lgbm.transform(X_sc[cat_te_l]).astype('float32')
    ohe_arr = ohe_lgbm.transform(X_sc[cat_ohe_l]).astype('float32')
    ohe_tmp = pd.DataFrame(ohe_arr, columns=ohe_lgbm.get_feature_names_out(cat_ohe_l), index=X_sc.index)
    X_sc.drop(columns=cat_ohe_l, inplace=True)
    for c in ohe_tmp.columns: X_sc[c] = ohe_tmp[c].values
    X_sc.columns = [re.sub(r'[^A-Za-z0-9_]', '_', str(c)) for c in X_sc.columns]
    available  = [c for c in feat_lgbm if c in X_sc.columns]
    lgbm_probs = lgbm_mdl.predict(X_sc[available].values)

    lgbm_agg = (
        pd.DataFrame({'FUC_NORM': df['FUC_NORM'].values, 'prob': lgbm_probs,
                      'above_thr': (lgbm_probs >= lgbm_thr).astype(int)})
        .groupby('FUC_NORM')
        .agg(catboost_prob_mean=('prob', 'mean'), catboost_prob_max=('prob', 'max'),
             catboost_prob_std=('prob', 'std'),   catboost_pct_flagged=('above_thr', 'mean'))
        .reset_index()
    )
    lgbm_agg['catboost_prob_std'] = lgbm_agg['catboost_prob_std'].fillna(0)
    merch_df = merch_df.merge(lgbm_agg, on='FUC_NORM', how='left')
    TX_FEATS = ['catboost_prob_mean', 'catboost_prob_max', 'catboost_prob_std', 'catboost_pct_flagged']
    print(f'   Added 4 LightGBM feedback features (fallback — CatBoost not found)')
    del X_sc, lgbm_agg, lgbm_probs, ohe_tmp; gc.collect()

else:
    TX_FEATS = []
    print('   [SKIP] No transaction model found — run catboost_pipeline.py or fraud_model_pipeline.py')

for c in TX_FEATS:
    if c in merch_df.columns:
        merch_df[c] = merch_df[c].fillna(0)

del df, agg_df, static_df; gc.collect()

merch_df.to_csv(OUT_FEAT / 'merchant_features.csv', index=False)
print(f'   Saved: merchant_features.csv  ({merch_df.shape[0]:,} rows × {merch_df.shape[1]} cols)')


# ─── STEP 3: FEATURE DEFINITION ──────────────────────────────────────────────
print('\n[3/8] Defining feature sets...')

CAT_TARGET_ENCODE = [c for c in ['SECTOR', 'LOCALIDAD'] if c in merch_df.columns]
CAT_ONEHOT        = [c for c in ['SEGMENTO']            if c in merch_df.columns]

EXCLUDE = {
    'FUC_NORM', 'label', 'merchant_fraud_rate', 'fraud_count',
    'tx_count', 'merchant_denial_count', 'last_tx_date',
} | set(CAT_TARGET_ENCODE) | set(CAT_ONEHOT) | set(TX_FEATS)

NUM_COLS = (
    [c for c in merch_df.columns if c not in EXCLUDE and merch_df[c].dtype.kind in ('f', 'i', 'u')]
    + TX_FEATS
)
print(f'   Numeric:        {len(NUM_COLS)}  (incl. {len(TX_FEATS)} CatBoost features)')
print(f'   Target-encoded: {CAT_TARGET_ENCODE}')
print(f'   One-hot:        {CAT_ONEHOT}')

y_all = merch_df['label'].values
X_all = merch_df.copy()


# ─── STEP 4: STRATIFIED 5-FOLD CROSS-VALIDATION ──────────────────────────────
print(f'\n[4/8] Stratified {N_FOLDS}-fold Cross-Validation...')

skf          = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_SEED)
fold_metrics = []

for fold, (tr_idx, val_idx) in enumerate(skf.split(X_all, y_all), 1):
    print(f'\n   ── Fold {fold}/{N_FOLDS} ──')
    X_tr_f, y_tr_f = X_all.iloc[tr_idx], y_all[tr_idx]
    X_va_f, y_va_f = X_all.iloc[val_idx], y_all[val_idx]
    print(f'      Train {len(y_tr_f):,} (pos={y_tr_f.sum()})  Val {len(y_va_f):,} (pos={y_va_f.sum()})')

    tr_arr, va_arr, _, _, _, _ = encode_scale(
        X_tr_f, y_tr_f, X_va_f, NUM_COLS, CAT_TARGET_ENCODE, CAT_ONEHOT)

    fold_model, _, _, _ = train_model(tr_arr, y_tr_f, va_arr, y_va_f, verbose=True)

    va_loader  = DataLoader(MerchantDataset(va_arr, y_va_f), batch_size=256, shuffle=False)
    vp, vt     = get_probs(va_loader, fold_model)
    thr, _, _, _, _ = tune_threshold(vt, vp)
    m = evaluate_at_threshold(vt, vp, thr, f'FOLD {fold}')
    fold_metrics.append({**m, 'fold': fold})

    del fold_model, tr_arr, va_arr; gc.collect()

cv_df = pd.DataFrame(fold_metrics)
cv_df.to_csv(OUT_RESULTS / 'merchant_cv_results.csv', index=False)

print(f'\n   ── CV Summary ──')
for col in ['recall', 'precision', 'f2', 'auc_pr', 'auc_roc']:
    print(f'   {col:<12} mean={cv_df[col].mean():.4f}  std={cv_df[col].std():.4f}'
          f'  [{cv_df[col].min():.4f} – {cv_df[col].max():.4f}]')


# ─── STEP 5: FINAL MODEL (85 % train / 15 % calibration) ─────────────────────
print('\n[5/8] Training final model...')

if 'last_tx_date' in merch_df.columns:
    sorted_idx = merch_df['last_tx_date'].argsort().values
    n_cal      = int(len(sorted_idx) * 0.15)
    tr_idx_f   = sorted_idx[:-n_cal]
    cal_idx    = sorted_idx[-n_cal:]
    X_tr_f  = X_all.iloc[tr_idx_f].reset_index(drop=True)
    X_cal   = X_all.iloc[cal_idx].reset_index(drop=True)
    y_tr_f  = pd.Series(y_all[tr_idx_f]).reset_index(drop=True)
    y_cal   = pd.Series(y_all[cal_idx]).reset_index(drop=True)
    train_end = str(merch_df["last_tx_date"].iloc[sorted_idx[-n_cal-1]])[:10]
    cal_start = str(merch_df["last_tx_date"].iloc[sorted_idx[-n_cal]])[:10]
    print(f'   Chronological split by last_tx_date  (train last={train_end}  cal from={cal_start})')
else:
    X_tr_f, X_cal, y_tr_f, y_cal = train_test_split(
        X_all, y_all, test_size=0.15, stratify=y_all, random_state=RANDOM_SEED)
print(f'   Train {len(y_tr_f):,} (pos={y_tr_f.sum()})  Cal {len(y_cal):,} (pos={y_cal.sum()})')

tr_arr, cal_arr, FEATURE_COLS, loo_enc, ohe_enc, scaler = encode_scale(
    X_tr_f, y_tr_f, X_cal, NUM_COLS, CAT_TARGET_ENCODE, CAT_ONEHOT)

model, best_state, train_losses, val_aps = train_model(tr_arr, y_tr_f, cal_arr, y_cal, verbose=True)
input_dim    = tr_arr.shape[1]
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f'   Architecture: {input_dim} → 128 → 64 → 32 → 1  |  params: {total_params:,}')


# ─── STEP 6: TEMPERATURE SCALING ─────────────────────────────────────────────
print('\n[6/8] Temperature scaling calibration...')

cal_loader = DataLoader(MerchantDataset(cal_arr, y_cal), batch_size=256, shuffle=False)

model.eval()
with torch.no_grad():
    cal_logits = torch.cat([model(xb.to(device)).cpu() for xb, _ in cal_loader])
    cal_labels = torch.tensor(y_cal, dtype=torch.float32)

# Fit temperature T by minimising NLL on calibration set (LBFGS, 1 parameter)
T_param    = nn.Parameter(torch.ones(1) * 1.5)
criterion  = nn.BCEWithLogitsLoss()
opt_T      = torch.optim.LBFGS([T_param], lr=0.1, max_iter=200)

def closure():
    opt_T.zero_grad()
    loss = criterion(cal_logits / T_param.clamp(min=0.05), cal_labels)
    loss.backward()
    return loss
opt_T.step(closure)

T = float(T_param.clamp(min=0.05).item())
print(f'   Temperature T = {T:.4f}  (>1 → was overconfident, <1 → was underconfident)')


# ─── STEP 7: THRESHOLD TUNING & FINAL EVALUATION ─────────────────────────────
print('\n[7/8] Threshold tuning and evaluation on calibration set...')

cal_probs_raw, cal_true = get_probs(cal_loader, model)
cal_probs_cal, _        = get_probs(cal_loader, model, temperature=T)

OPTIMAL_THRESHOLD, thresholds, f1_scores, rec_scores, prec_scores = tune_threshold(cal_true, cal_probs_cal)
print(f'   Optimal threshold (calibrated): {OPTIMAL_THRESHOLD:.4f}')

raw_results = evaluate_at_threshold(cal_true, cal_probs_raw, OPTIMAL_THRESHOLD, 'UNCALIBRATED')
cal_results = evaluate_at_threshold(cal_true, cal_probs_cal, OPTIMAL_THRESHOLD, 'CALIBRATED')


# ─── SAVE ARTIFACTS ──────────────────────────────────────────────────────────
print('\nSaving artifacts...')
torch.save({
    'model_state_dict': best_state, 'input_dim': input_dim,
    'threshold': OPTIMAL_THRESHOLD, 'feature_cols': FEATURE_COLS,
    'dropout_1': DROPOUT_1, 'dropout_2': DROPOUT_2,
}, OUT_MODELS / 'merchant_nn_model.pt')
torch.save({'temperature': T}, OUT_MODELS / 'merchant_nn_temperature.pt')
joblib.dump({
    'loo_encoder': loo_enc, 'ohe': ohe_enc, 'scaler': scaler,
    'feature_cols': FEATURE_COLS, 'num_cols': NUM_COLS,
    'cat_te_cols': CAT_TARGET_ENCODE, 'cat_ohe_cols': CAT_ONEHOT,
    'global_fraud_rate': global_fraud_rate, 'has_lgbm_features': HAS_LGBM,
}, OUT_MODELS / 'merchant_nn_encoders.pkl')

results_df = pd.DataFrame([{
    'Model': 'MLP v2 (calibrated)', 'Temperature': round(T, 4), 'Threshold': round(OPTIMAL_THRESHOLD, 4),
    'CatBoost_feedback': HAS_CATBOOST,
    **{f'Cal_{k}': round(v, 4) for k, v in {
        'Recall': cal_results['recall'], 'Precision': cal_results['precision'],
        'F1': cal_results['f2'], 'AUC_PR': cal_results['auc_pr'],
        'AUC_ROC': cal_results['auc_roc']}.items()},
    **{f'CV_{k}_mean': round(cv_df[k].mean(), 4) for k in ['recall', 'precision', 'f2', 'auc_pr']},
    **{f'CV_{k}_std':  round(cv_df[k].std(),  4) for k in ['recall', 'precision', 'f2', 'auc_pr']},
    'TP': cal_results['tp'], 'FP': cal_results['fp'],
    'FN': cal_results['fn'], 'TN': cal_results['tn'],
}])
results_df.to_csv(OUT_RESULTS / 'merchant_results_table.csv', index=False)
print(results_df.T.to_string())


# ─── STEP 8: CHARTS ──────────────────────────────────────────────────────────
print('\n[8/8] Generating charts...')

BLUE  = '#1E3A5F'
AMBER = '#E87722'
GREEN = '#27AE60'
RED   = '#C0392B'
GREY  = '#999999'
BG    = '#F8F9FA'


def new_fig(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    return fig, ax


# ── Chart 1: CV metrics (mean ± std per fold + overall mean) ─────────────────
metrics_plot = ['recall', 'precision', 'f2', 'auc_pr']
labels_plot  = ['Recall', 'Precision', 'F1 Score', 'AUC-PR']

fig, axes = plt.subplots(1, 4, figsize=(16, 5))
fig.patch.set_facecolor(BG)
fig.suptitle(f'Stratified {N_FOLDS}-Fold Cross-Validation — Merchant Neural Network',
             fontsize=14, fontweight='bold', color=BLUE, y=1.01)

fold_colors = [BLUE, '#2980B9', '#3498DB', '#5DADE2', '#85C1E9']
for ax, metric, label in zip(axes, metrics_plot, labels_plot):
    ax.set_facecolor(BG)
    values = cv_df[metric].values
    mean_v = values.mean()
    for i, v in enumerate(values):
        ax.bar(i + 1, v, color=fold_colors[i], edgecolor='white', linewidth=0.8, zorder=2)
        ax.text(i + 1, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontsize=8, color='#333333')
    ax.axhline(mean_v, color=RED, lw=2, linestyle='--', zorder=3,
               label=f'Mean = {mean_v:.3f}')
    ax.fill_between([0.4, N_FOLDS + 0.6],
                    mean_v - values.std(), mean_v + values.std(),
                    color=RED, alpha=0.10, zorder=1, label=f'±1 SD ({values.std():.3f})')
    ax.set_title(label, fontsize=12, fontweight='bold', color=BLUE)
    ax.set_xlabel('Fold', fontsize=10)
    ax.set_xticks(range(1, N_FOLDS + 1))
    ax.set_ylim(0, min(1.05, max(values) * 1.25))
    ax.legend(fontsize=8, framealpha=0.85)
    ax.grid(True, alpha=0.25, axis='y')
    ax.tick_params(length=0)

fig.tight_layout(pad=1.5)
plt.savefig(OUT_CHARTS / 'merchant_cv_metrics.png', dpi=150, bbox_inches='tight',
            pad_inches=0.3, facecolor=BG)
plt.close()


# ── Chart 2: Confusion matrix ─────────────────────────────────────────────────
fig, ax = new_fig(8, 7)
cm_vals = np.array([[cal_results['tn'], cal_results['fp']],
                    [cal_results['fn'], cal_results['tp']]])
cell_labels = [['Correctly\nCleared\n(TN)', 'False Alarms\n(FP)'],
               ['Missed\nHigh-Risk\n(FN)', 'High-Risk\nCaught\n(TP)']]
cell_colors = [['#D4EFDF', '#FDEBD0'], ['#FADBD8', '#A9DFBF']]

for i in range(2):
    for j in range(2):
        ax.add_patch(plt.Rectangle((j, 1 - i), 1, 1, facecolor=cell_colors[i][j],
                                   edgecolor='white', linewidth=3))
        ax.text(j + 0.5, 1 - i + 0.58, f'{cm_vals[i, j]:,}',
                ha='center', va='center', fontsize=20, fontweight='bold', color='#2C3E50')
        ax.text(j + 0.5, 1 - i + 0.35, cell_labels[i][j],
                ha='center', va='center', fontsize=10, color='#555555')
        pct = cm_vals[i, j] / cm_vals.sum() * 100
        ax.text(j + 0.5, 1 - i + 0.14, f'({pct:.1f}%)',
                ha='center', va='center', fontsize=9, color='#888888')

ax.set_xlim(0, 2); ax.set_ylim(0, 2)
ax.set_xticks([0.5, 1.5]); ax.set_yticks([0.5, 1.5])
ax.set_xticklabels(['Predicted:\nLow-Risk', 'Predicted:\nHigh-Risk'], fontsize=11)
ax.set_yticklabels(['Actual:\nHigh-Risk', 'Actual:\nLow-Risk'], fontsize=11)
ax.set_title(f'Confusion Matrix — Merchant Neural Network (Calibrated)\nThreshold = {OPTIMAL_THRESHOLD:.4f}  |  T = {T:.4f}',
             fontsize=13, fontweight='bold', pad=15, color=BLUE)
ax.tick_params(length=0)
fig.text(0.5, 0.02,
         f'Recall = {cal_results["recall"]:.3f}   |   Precision = {cal_results["precision"]:.3f}   |   F1 = {cal_results["f2"]:.3f}',
         ha='center', fontsize=10, color=BLUE, fontweight='bold')
fig.tight_layout(rect=[0, 0.06, 1, 1])
plt.savefig(OUT_CHARTS / 'merchant_confusion_matrix.png', dpi=150, bbox_inches='tight',
            pad_inches=0.3, facecolor=BG)
plt.close()


# ── Chart 3: PR curve (raw vs calibrated) ────────────────────────────────────
fig, ax = new_fig(9, 6)
for probs, label, color, ls in [
    (cal_probs_raw, f'Uncalibrated  AUC-PR={raw_results["auc_pr"]:.4f}', AMBER, '--'),
    (cal_probs_cal, f'Calibrated (T={T:.3f})  AUC-PR={cal_results["auc_pr"]:.4f}', BLUE, '-'),
]:
    pc, rc, _ = precision_recall_curve(cal_true, probs)
    ax.plot(rc, pc, color=color, lw=2.5, linestyle=ls, label=label)

ax.axhline(cal_true.mean(), color=GREY, lw=1.5, linestyle=':',
           label=f'No-skill baseline ({cal_true.mean():.3f})')
ax.scatter([cal_results['recall']], [cal_results['precision']],
           color=RED, s=160, zorder=5, marker='*')
ann_x = 0.45 if cal_results['recall'] > 0.55 else 0.60
ax.annotate(
    f'Operating point\nRecall = {cal_results["recall"]:.3f}\nPrec   = {cal_results["precision"]:.3f}\nF1     = {cal_results["f2"]:.3f}',
    xy=(cal_results['recall'], cal_results['precision']),
    xytext=(ann_x, 0.65),
    fontsize=9, color=RED,
    arrowprops=dict(arrowstyle='->', color=RED, lw=1.5),
    bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor=RED, alpha=0.85))
ax.set_xlabel('Recall', fontsize=12); ax.set_ylabel('Precision', fontsize=12)
ax.set_title('Precision-Recall Curve — Raw vs Calibrated (Calibration Set)',
             fontsize=13, fontweight='bold', color=BLUE)
ax.legend(fontsize=10, framealpha=0.85, loc='upper right')
ax.grid(True, alpha=0.3); ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)
fig.tight_layout(pad=1.5)
plt.savefig(OUT_CHARTS / 'merchant_pr_curve.png', dpi=150, bbox_inches='tight',
            pad_inches=0.3, facecolor=BG)
plt.close()


# ── Chart 4: Threshold sensitivity ───────────────────────────────────────────
fig, ax = new_fig(10, 5)
ax.plot(thresholds, rec_scores,  color=BLUE,  lw=2.5, label='Recall')
ax.plot(thresholds, prec_scores, color=AMBER, lw=2.5, label='Precision')
ax.plot(thresholds, f1_scores,   color=GREEN, lw=2.5, label='F1 Score')
ax.axvline(OPTIMAL_THRESHOLD, color=RED, lw=2, linestyle='--',
           label=f'Selected threshold ({OPTIMAL_THRESHOLD:.4f})')
ax.axhline(0.70, color='#8E44AD', lw=1, linestyle=':', alpha=0.7, label='Recall floor (0.70)')
ax.set_xlabel('Decision Threshold', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Threshold Sensitivity — Calibration Set\n(Recall / Precision / F1 vs Decision Threshold)',
             fontsize=13, fontweight='bold', color=BLUE)
ax.legend(fontsize=10, framealpha=0.85)
ax.grid(True, alpha=0.3); ax.set_xlim(0, thresholds.max()); ax.set_ylim(0, 1.05)
fig.tight_layout(pad=1.5)
plt.savefig(OUT_CHARTS / 'merchant_threshold_sensitivity.png', dpi=150, bbox_inches='tight',
            pad_inches=0.3, facecolor=BG)
plt.close()


# ── Chart 5: Permutation feature importance ───────────────────────────────────
print('Computing permutation feature importance...')
model.eval()
X_cal_t  = torch.tensor(cal_arr, dtype=torch.float32).to(device)
with torch.no_grad():
    base_ap = average_precision_score(
        cal_true, torch.sigmoid(model(X_cal_t) / T).cpu().numpy())

rng  = np.random.default_rng(RANDOM_SEED)
imps = []
for i in range(len(FEATURE_COLS)):
    Xp = cal_arr.copy(); Xp[:, i] = rng.permutation(Xp[:, i])
    with torch.no_grad():
        pap = average_precision_score(
            cal_true,
            torch.sigmoid(model(torch.tensor(Xp, dtype=torch.float32).to(device)) / T).cpu().numpy())
    imps.append(base_ap - pap)

imp_df = (pd.DataFrame({'feature': FEATURE_COLS, 'importance': imps})
          .sort_values('importance', ascending=False).head(20).reset_index(drop=True))

fig, ax = new_fig(12, 9)
bar_colors = [BLUE if i < 5 else '#6D9DC5' for i in range(len(imp_df))]
bars = ax.barh(imp_df['feature'][::-1], imp_df['importance'][::-1],
               color=bar_colors[::-1], edgecolor='white', linewidth=0.5)
for bar, val in zip(bars, imp_df['importance'][::-1]):
    off = 0.0005 if val >= 0 else -0.0005
    ha  = 'left'  if val >= 0 else 'right'
    ax.text(bar.get_width() + off, bar.get_y() + bar.get_height() / 2,
            f'{val:+.4f}', va='center', ha=ha, fontsize=8, color='#444444')
ax.axvline(0, color=GREY, lw=1, linestyle='--')
ax.set_xlabel('Drop in AUC-PR when feature is permuted', fontsize=11, labelpad=10)
ax.set_title('Top 20 Permutation Feature Importances — Merchant Neural Network\n'
             '(Larger positive drop = more important)',
             fontsize=13, fontweight='bold', color=BLUE, pad=15)
ax.tick_params(axis='y', labelsize=9)
ax.grid(True, alpha=0.2, axis='x')
ax.legend(handles=[mpatches.Patch(color=BLUE, label='Top 5'),
                   mpatches.Patch(color='#6D9DC5', label='Remaining top 20')], fontsize=9)
fig.tight_layout(pad=1.5)
plt.savefig(OUT_CHARTS / 'merchant_feature_importance.png', dpi=150, bbox_inches='tight',
            pad_inches=0.4, facecolor=BG)
plt.close()


# ── Chart 6: Training curve ───────────────────────────────────────────────────
fig, ax1 = plt.subplots(figsize=(10, 5))
fig.patch.set_facecolor(BG); ax1.set_facecolor(BG)
epochs_range = range(1, len(train_losses) + 1)
ax1.plot(epochs_range, train_losses, color=AMBER, lw=2, label='Train Loss (BCE)')
ax1.set_xlabel('Epoch', fontsize=12, labelpad=8)
ax1.set_ylabel('BCE Loss', color=AMBER, fontsize=11, labelpad=8)
ax1.tick_params(axis='y', labelcolor=AMBER)

ax2 = ax1.twinx()
ax2.plot(epochs_range, val_aps, color=BLUE, lw=2, label='Val AUC-PR')
ax2.set_ylabel('Validation AUC-PR', color=BLUE, fontsize=11, labelpad=10)
ax2.tick_params(axis='y', labelcolor=BLUE)

ax1.set_title('Training Curve — Final Merchant Neural Network',
              fontsize=13, fontweight='bold', color=BLUE, pad=12)
lines  = ax1.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
labels_leg = ax1.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
ax1.legend(lines, labels_leg, fontsize=10, loc='center right')
ax1.grid(True, alpha=0.3)
fig.tight_layout(pad=1.5)
plt.subplots_adjust(right=0.87)
plt.savefig(OUT_CHARTS / 'merchant_training_curve.png', dpi=150, bbox_inches='tight',
            pad_inches=0.3, facecolor=BG)
plt.close()


# ── Chart 7: Calibration curve (reliability diagram) ─────────────────────────
fig, ax = new_fig(8, 6)
for probs, label, color, marker in [
    (cal_probs_raw, f'Uncalibrated', AMBER, 's'),
    (cal_probs_cal, f'Calibrated (T={T:.3f})', BLUE, 'o'),
]:
    try:
        frac_pos, mean_pred = calibration_curve(cal_true, probs, n_bins=8, strategy='quantile')
        ax.plot(mean_pred, frac_pos, marker=marker, color=color, lw=2,
                markersize=8, label=label)
    except Exception:
        pass

ax.plot([0, 1], [0, 1], '--', color=GREY, lw=1.5, label='Perfect calibration')
ax.set_xlabel('Mean predicted probability', fontsize=12)
ax.set_ylabel('Fraction of positives (actual rate)', fontsize=12)
ax.set_title('Calibration Curve (Reliability Diagram)\nMerchant Neural Network',
             fontsize=13, fontweight='bold', color=BLUE, pad=12)
ax.legend(fontsize=10, framealpha=0.85)
ax.grid(True, alpha=0.3); ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)
fig.tight_layout(pad=1.5)
plt.savefig(OUT_CHARTS / 'merchant_calibration_curve.png', dpi=150, bbox_inches='tight',
            pad_inches=0.3, facecolor=BG)
plt.close()


# ─── BUSINESS IMPACT SUMMARY ─────────────────────────────────────────────────
tp, fp, fn = cal_results['tp'], cal_results['fp'], cal_results['fn']
ttl        = len(cal_true)
avg_loss   = 5_000.0
inv_cost   =   500.0
caught     = tp * avg_loss
missed     = fn * avg_loss
inv_total  = (tp + fp) * inv_cost
net        = caught - inv_total

summary = f"""
╔══════════════════════════════════════════════════════════════╗
║     COMERCIA — MERCHANT RISK MODEL v2  BUSINESS IMPACT      ║
╠══════════════════════════════════════════════════════════════╣
║  Model:          Merchant-Level Neural Network v2 (PyTorch) ║
║  Architecture:   MLP  {input_dim} → 128 → 64 → 32 → 1             ║
║  CatBoost feats: {'YES — 4 features added' if HAS_CATBOOST else 'NO  (run catboost_pipeline.py)'}{'':>20}║
║  Calibration:    Temperature scaling  T = {T:.4f}           ║
║  CV folds:       {N_FOLDS}                                          ║
╠══════════════════════════════════════════════════════════════╣
║  CROSS-VALIDATION (mean ± std, {N_FOLDS} folds)                    ║
║  ─────────────────────────────────────────────────────────  ║
║  Recall:     {cv_df['recall'].mean()*100:>5.1f}% ± {cv_df['recall'].std()*100:4.1f}%                       ║
║  Precision:  {cv_df['precision'].mean()*100:>5.1f}% ± {cv_df['precision'].std()*100:4.1f}%                       ║
║  F1 Score:   {cv_df['f2'].mean():>6.4f} ± {cv_df['f2'].std():.4f}                      ║
║  AUC-PR:     {cv_df['auc_pr'].mean():>6.4f} ± {cv_df['auc_pr'].std():.4f}                      ║
╠══════════════════════════════════════════════════════════════╣
║  CALIBRATION SET PERFORMANCE                                 ║
║  ─────────────────────────────────────────────────────────  ║
║  Recall (high-risk merchants caught): {cal_results['recall']*100:>5.1f}%             ║
║  Precision (flag accuracy):           {cal_results['precision']*100:>5.1f}%             ║
║  F1 Score:                            {cal_results['f2']:>6.4f}              ║
║  AUC-PR:                              {cal_results['auc_pr']:>6.4f}              ║
║  AUC-ROC:                             {cal_results['auc_roc']:>6.4f}              ║
║  High-risk caught (TP):     {tp:>8,}                      ║
║  High-risk missed (FN):     {fn:>8,}                      ║
║  False alarms (FP):         {fp:>8,}                      ║
╠══════════════════════════════════════════════════════════════╣
║  FINANCIAL IMPACT ESTIMATE                                   ║
║  ─────────────────────────────────────────────────────────  ║
║  Est. fraud losses prevented:   €{caught:>10,.0f}            ║
║  Est. missed fraud losses:      €{missed:>10,.0f}            ║
║  Merchant investigation cost:   €{inv_total:>10,.0f}            ║
║  Estimated net benefit:         €{net:>10,.0f}            ║
╚══════════════════════════════════════════════════════════════╝
"""
print(summary)
with open(OUT_RESULTS / 'merchant_business_impact_summary.txt', 'w') as f:
    f.write(summary)


# ─── SAVE MERCHANT SCORES (for use as feature in LightGBM tier 1) ───────────
print('\nSaving merchant risk scores for tier-1 feedback...')
# Fit encoders on training split (same as model training) and transform all merchants.
# Using X_all as the fit base would re-fit OHE on unseen categories, producing a
# different feature count than the model expects.
_, all_arr_enc, _, _, _, _ = encode_scale(
    X_tr_f, y_tr_f, merch_df.copy(), NUM_COLS, CAT_TARGET_ENCODE, CAT_ONEHOT)
all_loader = DataLoader(MerchantDataset(all_arr_enc, y_all), batch_size=256, shuffle=False)
all_probs_cal, _ = get_probs(all_loader, model, temperature=T)
merchant_scores = pd.DataFrame({
    'FUC_NORM':          merch_df['FUC_NORM'].values,
    'merchant_nn_score': all_probs_cal,
})
merchant_scores.to_csv(OUT_FEAT / 'merchant_nn_scores.csv', index=False)
print(f'   Saved: merchant_nn_scores.csv  ({len(merchant_scores):,} merchants)')


# ─── DONE ────────────────────────────────────────────────────────────────────
print(f'\nOutputs saved to outputs/{{models,charts/merchant_nn,results,features}}/')
for fpath in [
    OUT_FEAT    / 'merchant_features.csv',
    OUT_FEAT    / 'merchant_nn_scores.csv',
    OUT_MODELS  / 'merchant_nn_model.pt',    OUT_MODELS  / 'merchant_nn_encoders.pkl',
    OUT_MODELS  / 'merchant_nn_temperature.pt',
    OUT_RESULTS / 'merchant_cv_results.csv', OUT_RESULTS / 'merchant_results_table.csv',
    OUT_RESULTS / 'merchant_business_impact_summary.txt',
    OUT_CHARTS  / 'merchant_cv_metrics.png', OUT_CHARTS  / 'merchant_confusion_matrix.png',
    OUT_CHARTS  / 'merchant_pr_curve.png',   OUT_CHARTS  / 'merchant_threshold_sensitivity.png',
    OUT_CHARTS  / 'merchant_feature_importance.png', OUT_CHARTS / 'merchant_training_curve.png',
    OUT_CHARTS  / 'merchant_calibration_curve.png',
]:
    if fpath.exists():
        print(f'   ✓ {fpath.name:<48} ({fpath.stat().st_size / 1024:.0f} KB)')
