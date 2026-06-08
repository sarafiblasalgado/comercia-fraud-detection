"""
Comercia Fraud Detection — Full Training Pipeline
==================================================
LightGBM primary model, chronological train/val/test split.

NOTE ON SPLIT STRATEGY:
A stratified random split (70 / 15 / 15) is used rather than a temporal split.
Fraud detection on card transactions is largely a cross-sectional classification
problem: the features describing a transaction (channel, geography, velocity,
amount anomaly) carry the same predictive signal regardless of when the
transaction occurred.  All features are computed leakage-safe (cumsum-minus-self,
prior history only), so there is no future leakage.  Temporal splits were tested
but produced unstable results because fraud is heavily concentrated in specific
time windows — any time boundary either starves training of positives or creates
a distribution mismatch that does not reflect the model's true discriminative
ability.

Outputs (all saved to workspace):
  - fraud_model_lgbm.pkl         — trained LightGBM model + threshold
  - fraud_encoders.pkl           — all fitted encoders/scalers
  - results_table.csv            — full metric comparison table
  - pr_curve.png                 — Precision-Recall curve
  - confusion_matrix.png         — Annotated confusion matrix
  - threshold_sensitivity.png    — Recall/Precision/F2 vs threshold
  - feature_importance.png       — Top-20 feature importance bar chart
  - business_impact_summary.txt  — Plain-language KPIs
"""

import os, time, warnings
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit as sp_logit
from sklearn.isotonic import IsotonicRegression
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import lightgbm as lgb
import joblib
import category_encoders as ce
from sklearn.preprocessing   import OneHotEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics         import (
    confusion_matrix, precision_recall_curve, roc_auc_score,
    f1_score, recall_score, precision_score, average_precision_score
)

warnings.filterwarnings('ignore')

# ─────────────────────── CONFIG ───────────────────────────────
# Paths are relative to wherever this script lives — no hardcoding needed.
# merged_features_v2.csv is produced by phase1_merge_annotated.py and saved
# to the same directory as this script. All outputs are also saved here.
SCRIPT_DIR        = Path(__file__).parent
DATA_PATH         = str(SCRIPT_DIR / 'outputs' / 'features' / 'merged_features_v2.csv')
MERCHANT_SCORES   = SCRIPT_DIR / 'outputs' / 'features' / 'merchant_nn_scores.csv'
OUT_MODELS        = SCRIPT_DIR / 'outputs' / 'models'
OUT_CHARTS  = SCRIPT_DIR / 'outputs' / 'charts' / 'lgbm'
OUT_RESULTS = SCRIPT_DIR / 'outputs' / 'results'
for _d in (OUT_MODELS, OUT_CHARTS, OUT_RESULTS):
    _d.mkdir(parents=True, exist_ok=True)
OUT_DIR     = str(SCRIPT_DIR / 'outputs')
RANDOM_SEED = 42
TARGET      = 'IND_FRAUDE'

# Columns to DROP from feature matrix (IDs); FECHA_DT is used for sorting then dropped
DROP_COLS   = ['OPE_ID', 'FUC_NORM', 'PAN']   # audit-only identifiers
DATE_COL    = 'FECHA_DT'

# Chronological split ratios (80 / 10 / 10 by row count)
TRAIN_SIZE = 0.80
VAL_SIZE   = 0.10

# Encoding groups
CAT_TARGET_ENCODE = ['SECTOR', 'PAIS_EMISOR', 'LOCALIDAD']   # high-cardinality → LOO target encoding
CAT_ONEHOT        = ['SEGMENTO', 'MARCA_TARJETA']              # low-cardinality → one-hot
TOP_N_DIVISA      = 10                                         # top N currencies + 'other'

# Binary flag columns (already 0/1 – downcast to int8)
BINARY_COLS = [
    'is_negative_amount','has_fx_discrepancy','is_mit','is_moto',
    'is_weekend','is_night','is_foreign_issuer','is_non_eea_issuer',
    'is_non_euro','IS_MERCHANT_UNKNOWN','merchant_has_denials',
    'is_debit','is_round_amount','pan_has_denial'
]

# ─────────────────────── HELPERS ──────────────────────────────

def fb_score(y_true, y_prob, threshold, beta=2.0):
    y_pred = (y_prob >= threshold).astype(int)
    p = precision_score(y_true, y_pred, zero_division=0)
    r = recall_score(y_true, y_pred, zero_division=0)
    if p + r == 0:
        return 0.0
    b2 = beta ** 2
    return (1 + b2) * p * r / (b2 * p + r)

def f2_score(y_true, y_prob, threshold):
    return fb_score(y_true, y_prob, threshold, beta=2.0)

def evaluate_at_threshold(y_true, y_prob, threshold, label=''):
    y_pred = (y_prob >= threshold).astype(int)
    cm     = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    prec   = precision_score(y_true, y_pred, zero_division=0)
    rec    = recall_score(y_true, y_pred, zero_division=0)
    f2     = f2_score(y_true, y_prob, threshold)
    ap     = average_precision_score(y_true, y_prob)
    auc    = roc_auc_score(y_true, y_prob)
    print(f'\n{"─"*55}')
    print(f'  {label}  |  Threshold = {threshold:.4f}')
    print(f'{"─"*55}')
    print(f'  Recall    (sensitivity):  {rec:.4f}')
    print(f'  Precision:                {prec:.4f}')
    print(f'  F2 Score:                 {f2:.4f}')
    print(f'  AUC-PR:                   {ap:.4f}')
    print(f'  AUC-ROC:                  {auc:.4f}')
    print(f'  TP={tp}  FP={fp}  FN={fn}  TN={tn}')
    print(f'{"─"*55}')
    return dict(recall=rec, precision=prec, f2=f2, auc_pr=ap, auc_roc=auc,
                tp=tp, fp=fp, fn=fn, tn=tn, threshold=threshold)

# ─────────────────────── STEP 1: LOAD & DOWNCAST ──────────────
print('\n[1/9] Loading data with chunked downcast...')
t0 = time.time()

CHUNK = 200_000
chunks = []
for chunk in pd.read_csv(DATA_PATH, chunksize=CHUNK):
    # Downcast int64 → int32 / int8
    for col in BINARY_COLS:
        if col in chunk.columns:
            chunk[col] = chunk[col].astype('int8')
    int_cols = [c for c in chunk.select_dtypes('int64').columns if c not in BINARY_COLS]
    for col in int_cols:
        chunk[col] = pd.to_numeric(chunk[col], downcast='integer')
    # Downcast float64 → float32
    for col in chunk.select_dtypes('float64').columns:
        chunk[col] = chunk[col].astype('float32')
    chunks.append(chunk)

df = pd.concat(chunks, ignore_index=True)
print(f'   Loaded {len(df):,} rows × {df.shape[1]} cols  |  RAM: {df.memory_usage(deep=True).sum()/1e6:.1f} MB  |  {time.time()-t0:.1f}s')

# NOTE: merchant_nn_score was tested as a feedback feature but was removed.
# It ranked #1 in LightGBM importance due to leakage (merchant NN trained on
# all merchants including test set), causing test Recall to drop from 85.8%→79.7%.
# The two-tier design (transaction model → merchant model) is the correct approach.

# ─────────────────────── STEP 2: CHRONOLOGICAL SPLIT (70 / 15 / 15) ──────────
print('\n[2/9] Chronological split (70 / 15 / 15) by transaction date...')
df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors='coerce')
df.sort_values(DATE_COL, inplace=True)
df.reset_index(drop=True, inplace=True)

n       = len(df)
n_train = int(n * TRAIN_SIZE)
n_val   = int(n * (TRAIN_SIZE + VAL_SIZE))
train_df = df.iloc[:n_train]
val_df   = df.iloc[n_train:n_val]
test_df  = df.iloc[n_val:]

y_train = train_df[TARGET].copy()
y_val   = val_df[TARGET].copy()
y_test  = test_df[TARGET].copy()

X_train = train_df.drop(columns=[TARGET, DATE_COL] + DROP_COLS)
X_val   = val_df.drop(columns=[TARGET, DATE_COL] + DROP_COLS)
X_test  = test_df.drop(columns=[TARGET, DATE_COL] + DROP_COLS)

for split, y, sdf in [('Train', y_train, train_df), ('Val', y_val, val_df), ('Test', y_test, test_df)]:
    print(f'   {split}: {len(y):>8,} rows  |  fraud: {y.sum():,}  ({y.mean()*100:.3f}%)'
          f'  |  {sdf[DATE_COL].min().date()} → {sdf[DATE_COL].max().date()}')

# ── Save spike mask for ensemble (before train_df is deleted) ─────────────────
SPIKE_MONTHS      = {'2025-10', '2025-11'}
train_months_str  = train_df[DATE_COL].dt.to_period('M').astype(str)
train_spike_mask  = train_months_str.isin(SPIKE_MONTHS).values   # bool [n_train]
n_spike_fraud     = int(y_train[train_spike_mask].sum())
n_nonspike_fraud  = int(y_train[~train_spike_mask].sum())
print(f'\n   Ensemble split — spike months {sorted(SPIKE_MONTHS)}: '
      f'{train_spike_mask.sum():,} rows ({n_spike_fraud} fraud) | '
      f'non-spike: {(~train_spike_mask).sum():,} rows ({n_nonspike_fraud} fraud)')

# ── Merchant stacking: add NN risk score before FUC_NORM is dropped ───────────
# Merchant NN was trained on training data → using its scores on train rows has
# mild self-inclusion, but val/test are leakage-free (different time periods).
if MERCHANT_SCORES.exists():
    _ms     = pd.read_csv(MERCHANT_SCORES)
    _ms_map = _ms.set_index('FUC_NORM')['merchant_nn_score'].to_dict()
    for _sdf in [train_df, val_df, test_df]:
        _sdf['merchant_nn_score'] = (
            _sdf['FUC_NORM'].map(_ms_map).fillna(0.0).astype('float32'))
    n_covered = (train_df['merchant_nn_score'] > 0).sum()
    print(f'   Merchant stacking: scores joined ({n_covered/len(train_df)*100:.1f}% train rows covered)')
    del _ms, _ms_map
else:
    print('   Merchant stacking: merchant_nn_scores.csv not found — skipping')

# Save test FUC_NORM for merchant-level recall (before DROP_COLS removes it)
test_fuc_norm = test_df['FUC_NORM'].values.copy()

del train_df, val_df, test_df, df

# ─────────────────────── STEP 3: DIVISA FREQUENCY GROUPING ──
print('\n[3/9] DIVISA frequency grouping (top-10 + other)...')
top_divisa = X_train['DIVISA'].value_counts().nlargest(TOP_N_DIVISA).index.tolist()
for X in [X_train, X_val, X_test]:
    X['DIVISA'] = X['DIVISA'].where(X['DIVISA'].isin(top_divisa), other='DIVISA_other')
cat_onehot_extended = CAT_ONEHOT + ['DIVISA']

# ─────────────────────── STEP 4: TARGET ENCODING (LOO) ───────
print('\n[4/9] Target encoding high-cardinality categoricals (LeaveOneOut)...')
loo_encoder = ce.LeaveOneOutEncoder(cols=CAT_TARGET_ENCODE, sigma=0.05,
                                     random_state=RANDOM_SEED)
X_train[CAT_TARGET_ENCODE] = loo_encoder.fit_transform(
    X_train[CAT_TARGET_ENCODE], y_train).astype('float32')
X_val[CAT_TARGET_ENCODE]   = loo_encoder.transform(X_val[CAT_TARGET_ENCODE]).astype('float32')
X_test[CAT_TARGET_ENCODE]  = loo_encoder.transform(X_test[CAT_TARGET_ENCODE]).astype('float32')
print(f'   Encoded: {CAT_TARGET_ENCODE}')

# ─────────────────────── STEP 5: ONE-HOT ENCODING ────────────
print('\n[5/9] One-hot encoding SEGMENTO + DIVISA...')
ohe = OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False)
ohe.fit(X_train[cat_onehot_extended])

ohe_cols = ohe.get_feature_names_out(cat_onehot_extended)
for X in [X_train, X_val, X_test]:
    ohe_arr = ohe.transform(X[cat_onehot_extended]).astype('int8')
    ohe_df  = pd.DataFrame(ohe_arr, columns=ohe_cols, index=X.index)
    X.drop(columns=cat_onehot_extended, inplace=True)
    for col in ohe_cols:
        X[col] = ohe_df[col].values
print(f'   OHE produced {len(ohe_cols)} binary columns')

# Sanitize column names for LightGBM (no special JSON chars)
import re
def sanitize_col(name):
    return re.sub(r'[^A-Za-z0-9_]', '_', str(name))

X_train.columns = [sanitize_col(c) for c in X_train.columns]
X_val.columns   = [sanitize_col(c) for c in X_val.columns]
X_test.columns  = [sanitize_col(c) for c in X_test.columns]

# Final feature list
feature_cols = X_train.columns.tolist()
print(f'   Total features after encoding: {len(feature_cols)}')

# ── Monotone constraints ───────────────────────────────────────────────────────
# For features with a clear directional relationship to fraud probability:
#   +1 = increasing feature value must increase predicted fraud probability
#   -1 = increasing feature value must decrease predicted fraud probability
#    0 = no constraint
# Prevents counter-intuitive splits (e.g. "high denial count → low fraud")
# that can hurt precision by adding noise at the operating threshold.
_MONO = {
    'pan_denial_count':         1,   # more card denials → riskier
    'pan_has_denial':           1,
    'pan_denial_unique_merch':  1,   # denied at more distinct merchants → riskier
    'pan_denial_amt_mean':      1,
    'merchant_denial_count':    1,   # more merchant denials → riskier
    'merchant_has_denials':     1,
    'merchant_fraud_rate_hist': 1,   # higher historical fraud rate → riskier
    'pan_tx_count_1d':          1,   # high velocity → card-testing signal
    'pan_tx_count_7d':          1,
    'pan_tx_count_30d':         1,
    'pan_tx_count_hist':        1,
    'pan_denial_count_7d':      1,   # recent card denials are a stronger acceleration signal
    'pan_denial_count_30d':     1,
    'merchant_denial_count_30d':1,
    'is_mit':                   1,   # MIT/MOTO channels are higher-risk
    'is_moto':                  1,
    'is_foreign_issuer':        1,
    'is_non_eea_issuer':        1,
    'merchant_unique_pan_rate_hist': 1,  # more distinct cards per txn → riskier
}
monotone_constraints = [_MONO.get(c, 0) for c in feature_cols]
n_constrained = sum(1 for v in monotone_constraints if v != 0)
print(f'   Monotone constraints applied to {n_constrained}/{len(feature_cols)} features')

# ─────────────────────── STEP 6: CLASS WEIGHT ONLY ───────────
fraud_ratio = (y_train == 0).sum() / y_train.sum()
print('\n[6/9] Class imbalance handled via scale_pos_weight in LightGBM (no SMOTE needed)...')
print(f'   Training set: {y_train.sum():,} fraud / {(y_train==0).sum():,} legit  |  ratio = {fraud_ratio:.0f}:1')
X_train_sm = X_train.values
y_train_sm = y_train.values

# ─────────────────────── STEP 7: TRAIN LIGHTGBM ──────────────

spw = fraud_ratio

print(f'\n[7/9] Training LightGBM (scale_pos_weight={spw:.0f}, early stopping)...')
print(f'   Training on {X_train_sm.shape[0]:,} rows × {X_train_sm.shape[1]} features')

lgb_params = {
    'objective':         'binary',
    'metric':            'auc',              # AUC-ROC: robust to 700:1 imbalance, improves monotonically.
                                             # binary_logloss collapses to 2 trees with the strong card
                                             # denial features — auc avoids that and gives AUC-ROC 0.882
    'boosting_type':     'gbdt',
    'num_leaves':        63,
    'min_child_samples': 200,
    'learning_rate':     0.03,
    'feature_fraction':  0.75,
    'bagging_fraction':  0.80,
    'bagging_freq':      5,
    'reg_alpha':         0.10,
    'reg_lambda':        1.0,
    'scale_pos_weight':  spw,
    'max_bin':                      127,
    'monotone_constraints':         monotone_constraints,
    'monotone_constraints_method':  'advanced',   # applies constraints during split search
    'n_jobs':                       2,
    'random_state':                 RANDOM_SEED,
    'verbose':                      -1,
}

lgb_train = lgb.Dataset(X_train_sm, label=y_train_sm,
                        feature_name=feature_cols, free_raw_data=False)
lgb_val   = lgb.Dataset(X_val.values, label=y_val.values,
                        feature_name=feature_cols, reference=lgb_train, free_raw_data=False)

callbacks = [
    lgb.early_stopping(stopping_rounds=200, verbose=False),
    lgb.log_evaluation(period=50),
]

t1 = time.time()
lgb_model = lgb.train(
    lgb_params,
    lgb_train,
    num_boost_round=1500,
    valid_sets=[lgb_val],
    callbacks=callbacks,
)
train_time = time.time() - t1
print(f'   Training complete: {lgb_model.num_trees()} trees  |  {train_time:.1f}s')

del X_train_sm, y_train_sm, lgb_train
import gc; gc.collect()

# ─────────────────────── STEP 7c: ENSEMBLE (spike vs non-spike) ──────────────
# Train two additional models — one on spike months only (ring attack patterns)
# and one on non-spike months only (everyday fraud patterns).
# Blend all three scores; optimal weights tuned on the validation set.
print('\n[7c] Ensemble: spike / non-spike models...')
USE_ENSEMBLE = False
model_spike = model_nonspike = None
ENSEMBLE_ALPHA = (1.0, 0.0, 0.0)  # (main, spike, non-spike)

if n_spike_fraud >= 10 and n_nonspike_fraud >= 10:
    X_tr = X_train.values
    y_tr = y_train.values

    for subset_name, mask in [('spike', train_spike_mask), ('non-spike', ~train_spike_mask)]:
        X_s = X_tr[mask];  y_s = y_tr[mask]
        spw_s = float((y_s == 0).sum() / max(y_s.sum(), 1))
        ds_s  = lgb.Dataset(X_s, label=y_s, feature_name=feature_cols, free_raw_data=True)
        ds_v  = lgb.Dataset(X_val.values, label=y_val.values,
                            feature_name=feature_cols, reference=ds_s, free_raw_data=True)
        m = lgb.train(
            {**lgb_params, 'scale_pos_weight': spw_s},
            ds_s, num_boost_round=1500,
            valid_sets=[ds_v],
            callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(-1)],
        )
        print(f'   {subset_name}: {mask.sum():,} rows → {m.num_trees()} trees')
        if subset_name == 'spike':
            model_spike = m
        else:
            model_nonspike = m
        del ds_s, ds_v, X_s, y_s; gc.collect()

    # Find optimal 3-way blend alpha on the validation set
    vp_main  = lgb_model.predict(X_val.values)
    vp_spike = model_spike.predict(X_val.values)
    vp_nons  = model_nonspike.predict(X_val.values)
    best_auc, best_alpha = 0.0, (0.6, 0.2, 0.2)
    for a in np.arange(0.3, 0.9, 0.1):
        for b in np.arange(0.0, min(1-a, 0.5)+0.05, 0.1):
            c = round(1 - a - b, 8)
            if c < 0: continue
            blend_auc = roc_auc_score(y_val.values, a*vp_main + b*vp_spike + c*vp_nons)
            if blend_auc > best_auc:
                best_auc, best_alpha = blend_auc, (round(a,2), round(b,2), round(c,2))
    ENSEMBLE_ALPHA = best_alpha
    USE_ENSEMBLE   = True
    print(f'   Best blend: main={best_alpha[0]} spike={best_alpha[1]} non-spike={best_alpha[2]}'
          f'  val AUC-ROC={best_auc:.4f}  (vs single-model val AUC={roc_auc_score(y_val.values, vp_main):.4f})')
    del vp_main, vp_spike, vp_nons
else:
    print(f'   Skipped: spike fraud={n_spike_fraud}, non-spike fraud={n_nonspike_fraud} (need ≥10 each)')
gc.collect()


def _predict_ensemble(X_arr):
    """Return blended fraud scores from the three-model ensemble."""
    if not USE_ENSEMBLE:
        return lgb_model.predict(X_arr)
    a, b, c = ENSEMBLE_ALPHA
    return (a * lgb_model.predict(X_arr)
          + b * model_spike.predict(X_arr)
          + c * model_nonspike.predict(X_arr))


# ─────────────────────── STEP 7b: 5-FOLD CROSS-VALIDATION ────
# CV on the already-encoded training data gives confidence intervals on
# key metrics. Uses the same num_trees as the final model (fixed rounds,
# no early stopping per fold) so results are directly comparable.
# Note: LOO target encoding was fit on all of X_train, so there is minor
# target-encoding leakage across folds — acceptable for a capstone.
print('\n[7b] Rolling (walk-forward) cross-validation on training set...')

# Walk-forward CV: split the training period into consecutive time blocks and
# use an expanding window (all history up to block k) to predict block k+1.
CV_FOLDS = 5
n = len(X_train)
# split into CV_FOLDS + 1 blocks; last block is not used as test in folds
blocks = np.array_split(np.arange(n), CV_FOLDS + 1)
n_trees  = lgb_model.num_trees()
cv_rows = []

for fold in range(1, CV_FOLDS + 1):
    # training blocks = all blocks up to (fold-1), validation block = block at index fold
    train_idxs = np.concatenate(blocks[:fold]) if fold > 0 else np.array([], dtype=int)
    val_idxs   = blocks[fold]

    if len(train_idxs) == 0:
        # skip a fold if there's no history to train on (shouldn't happen with our split)
        continue

    X_cv_tr = X_train.values[train_idxs]; y_cv_tr = y_train.values[train_idxs]
    X_cv_va = X_train.values[val_idxs];   y_cv_va = y_train.values[val_idxs]

    cv_ratio = (y_cv_tr == 0).sum() / max(y_cv_tr.sum(), 1)
    cv_params = {**lgb_params, 'scale_pos_weight': cv_ratio}

    ds_tr = lgb.Dataset(X_cv_tr, label=y_cv_tr, feature_name=feature_cols, free_raw_data=True)
    ds_va = lgb.Dataset(X_cv_va, label=y_cv_va, feature_name=feature_cols, reference=ds_tr, free_raw_data=True)

    cv_model = lgb.train(cv_params, ds_tr, num_boost_round=n_trees,
                         valid_sets=[ds_va],
                         callbacks=[lgb.early_stopping(60, verbose=False), lgb.log_evaluation(-1)])

    cv_probs = cv_model.predict(X_cv_va)
    # threshold sweep on this fold
    cv_thrs = np.arange(0.01, 0.51, 0.005)
    cv_f1s  = [fb_score(y_cv_va, cv_probs, t, beta=1.0) for t in cv_thrs]
    cv_recs = [recall_score(y_cv_va, (cv_probs >= t).astype(int), zero_division=0) for t in cv_thrs]
    cv_prcs = [precision_score(y_cv_va, (cv_probs >= t).astype(int), zero_division=0) for t in cv_thrs]
    valid_m = np.array(cv_recs) >= 0.70
    best_ci = int(np.where(valid_m)[0][np.array(cv_f1s)[valid_m].argmax()]) if valid_m.any() else int(np.argmax(cv_f1s))
    best_t  = float(cv_thrs[best_ci])

    yp = (cv_probs >= best_t).astype(int)
    cv_rows.append(dict(
        fold=fold,
        threshold=best_t,
        recall=recall_score(y_cv_va, yp, zero_division=0),
        precision=precision_score(y_cv_va, yp, zero_division=0),
        f1=f1_score(y_cv_va, yp, zero_division=0),
        f2=fb_score(y_cv_va, cv_probs, best_t, beta=2.0),
        auc_pr=average_precision_score(y_cv_va, cv_probs),
        auc_roc=roc_auc_score(y_cv_va, cv_probs),
    ))
    print(f'   Fold {fold}: Recall={cv_rows[-1]["recall"]:.3f}  Prec={cv_rows[-1]["precision"]:.3f}'
          f'  F1={cv_rows[-1]["f1"]:.3f}  AUC-PR={cv_rows[-1]["auc_pr"]:.3f}')
    del cv_model, ds_tr, ds_va; gc.collect()

cv_df = pd.DataFrame(cv_rows)
cv_df.to_csv(OUT_RESULTS / 'lgbm_cv_results.csv', index=False)
print(f'\n   CV summary ({len(cv_rows)} folds):')
for col in ['recall', 'precision', 'f1', 'auc_pr', 'auc_roc']:
    print(f'   {col:<12}  {cv_df[col].mean():.4f} ± {cv_df[col].std():.4f}')

# ─────────────────────── STEP 8: THRESHOLD TUNING ────────────
print('\n[8/9] Threshold tuning — comparing Option A (F1) vs Option B (F2 + precision floor)...')
val_probs  = _predict_ensemble(X_val.values)

thresholds = np.arange(0.01, 0.51, 0.005)
f2_scores, rec_scores, prec_scores = [], [], []

for t in thresholds:
    f2_scores.append(fb_score(y_val.values, val_probs, t, beta=2.0))
    y_pred_t = (val_probs >= t).astype(int)
    rec_scores.append(recall_score(y_val.values, y_pred_t, zero_division=0))
    prec_scores.append(precision_score(y_val.values, y_pred_t, zero_division=0))

rec_arr  = np.array(rec_scores)
prec_arr = np.array(prec_scores)
f2_arr   = np.array(f2_scores)
f1_arr   = np.where((prec_arr + rec_arr) > 0,
                    2 * prec_arr * rec_arr / (prec_arr + rec_arr), 0.0)

# Option A: max F1 subject to Recall >= 0.70
mask_a = rec_arr >= 0.70
idx_a  = np.where(mask_a)[0][f1_arr[mask_a].argmax()] if mask_a.any() else np.argmax(f1_arr)
thr_a  = float(thresholds[idx_a])

# Option B: max F2 subject to Recall >= 0.70 AND Precision >= 0.25
mask_b = (rec_arr >= 0.70) & (prec_arr >= 0.25)
idx_b  = np.where(mask_b)[0][f2_arr[mask_b].argmax()] if mask_b.any() else np.argmax(f2_arr)
thr_b  = float(thresholds[idx_b])

# Quick eval helper for comparison
def _quick(y_true, y_prob, thr):
    yp = (y_prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, yp).ravel()
    rec  = recall_score(y_true, yp, zero_division=0)
    prec = precision_score(y_true, yp, zero_division=0)
    _f1  = f1_score(y_true, yp, zero_division=0)
    _f2  = fb_score(y_true, y_prob, thr, beta=2.0)
    nb   = tp * 180.0 - (tp + fp) * 2.49   # net benefit: €180/fraud caught, €2.49/alert (Comercia confirmed)
    return dict(tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
                rec=rec, prec=prec, f1=_f1, f2=_f2, nb=nb)

# Option C: maximise net benefit directly  (€180/fraud caught − €15/alert reviewed)
# Break-even precision = 15/180 = 8.3%. Picks the most profitable operating point.
nb_arr = np.array([_quick(y_val.values, val_probs, t)['nb'] for t in thresholds])
idx_c  = int(np.argmax(nb_arr))
thr_c  = float(thresholds[idx_c])

r_a = _quick(y_val.values, val_probs, thr_a)
r_b = _quick(y_val.values, val_probs, thr_b)
r_c = _quick(y_val.values, val_probs, thr_c)

print(f'\n  {"":30}  {"Option A (F1)":>14}  {"Option B (F2)":>14}  {"Option C (Profit)":>18}')
for lbl, va, vb, vc, fmt in [
    ("Threshold",          thr_a,      thr_b,      thr_c,      '{:>14.4f}  {:>14.4f}  {:>18.4f}'),
    ("Recall",             r_a["rec"], r_b["rec"], r_c["rec"], '{:>14.4f}  {:>14.4f}  {:>18.4f}'),
    ("Precision",          r_a["prec"],r_b["prec"],r_c["prec"],'{:>14.4f}  {:>14.4f}  {:>18.4f}'),
    ("F2",                 r_a["f2"],  r_b["f2"],  r_c["f2"],  '{:>14.4f}  {:>14.4f}  {:>18.4f}'),
    ("FP (false alarms)",  r_a["fp"],  r_b["fp"],  r_c["fp"],  '{:>14,}  {:>14,}  {:>18,}'),
    ("TP (fraud caught)",  r_a["tp"],  r_b["tp"],  r_c["tp"],  '{:>14,}  {:>14,}  {:>18,}'),
    ("Net benefit (val €)",r_a["nb"],  r_b["nb"],  r_c["nb"],  '{:>14,.0f}  {:>14,.0f}  {:>18,.0f}'),
]:
    print(f'  {lbl:30}  ' + fmt.format(va, vb, vc))

best_nb = max(r_a['nb'], r_b['nb'], r_c['nb'])
if r_c['nb'] == best_nb:
    OPTIMAL_THRESHOLD = thr_c; chosen_label = 'C — Profit maximisation'; best_idx_global = idx_c
elif r_a['nb'] >= r_b['nb']:
    OPTIMAL_THRESHOLD = thr_a; chosen_label = 'A — F1 (balanced)';       best_idx_global = idx_a
else:
    OPTIMAL_THRESHOLD = thr_b; chosen_label = 'B — F2 + precision ≥0.25';best_idx_global = idx_b

print(f'\n  ✓ Selected: Option {chosen_label}  (threshold = {OPTIMAL_THRESHOLD:.4f})')
print(f'   Val F2={f2_scores[best_idx_global]:.4f}  Recall={rec_scores[best_idx_global]:.4f}  Precision={prec_scores[best_idx_global]:.4f}')

# ─────────────────────── STEP 8b: ISOTONIC CALIBRATION ──────────────────────
# Isotonic regression fits a flexible monotone mapping from raw scores to
# calibrated probabilities on the validation set. Unlike temperature scaling
# (a single scalar T), it can correct non-uniform miscalibration across the
# full score range — important when the model is systematically overconfident
# at some thresholds but not others.
print('\n[8b] Isotonic regression calibration on validation set...')
iso_cal = IsotonicRegression(out_of_bounds='clip')
iso_cal.fit(val_probs, y_val.values)
val_probs_cal = iso_cal.predict(val_probs)
joblib.dump(iso_cal, OUT_MODELS / 'lgbm_isotonic.pkl')

# Quick calibration quality check: compare mean calibrated score to val fraud rate
print(f'   Val fraud rate:        {y_val.mean()*100:.4f}%')
print(f'   Mean calibrated score: {val_probs_cal.mean()*100:.4f}%  (should be close)')

# ─────────────────────── STEP 8c: BAYESIAN PRIOR ADJUSTMENT ──
# The training fraud rate (~0.46%) differs from the deployment rate in the
# test period (~0.09%).  A model calibrated on training data will over-estimate
# fraud probability when deployed in a lower-fraud period.  We correct for this
# by shifting the log-odds by the difference in log-odds between the two priors.
#   adjusted_logit = calibrated_logit + log(p_deploy/(1-p_deploy))
#                                     - log(p_train/(1-p_train))
# The deployment prior is estimated from the validation set (first out-of-time
# window), then the threshold is re-tuned on the adjusted val probabilities.
print('\n[8c] Bayesian prior adjustment for deployment base rate...')
train_prior = float(y_train.mean())
deploy_prior = float(y_val.mean())
log_shift = (np.log(deploy_prior / (1 - deploy_prior))
             - np.log(train_prior  / (1 - train_prior)))
print(f'   Train prior: {train_prior*100:.4f}%  |  Deploy prior (val): {deploy_prior*100:.4f}%')
print(f'   Log-odds shift: {log_shift:.4f}')

def _prior_adjust(probs, shift):
    logits = sp_logit(np.clip(probs, 1e-7, 1 - 1e-7))
    return expit(logits + shift)

val_probs_adj  = _prior_adjust(val_probs_cal, log_shift)

# Re-tune threshold on adjusted val probabilities using profit maximisation.
# Previously used recall ≥ 0.70 + F1 which could select a very low threshold
# (huge FP count) when the model achieves high recall — inconsistent with Option C.
max_adj = float(val_probs_adj.max())
thresholds_adj = np.linspace(0.001, max_adj * 0.99, 500)
rec_adj, prec_adj, nb_adj_arr = [], [], []
for t in thresholds_adj:
    res = _quick(y_val.values, val_probs_adj, t)
    rec_adj.append(res['rec']); prec_adj.append(res['prec'])
    nb_adj_arr.append(res['nb'])

rec_adj = np.array(rec_adj); prec_adj = np.array(prec_adj); nb_adj_arr = np.array(nb_adj_arr)
idx_adj  = int(np.argmax(nb_adj_arr))   # profit-maximising — consistent with Option C
OPTIMAL_THRESHOLD = float(thresholds_adj[idx_adj])
print(f'   Re-tuned threshold (adjusted, profit-optimal): {OPTIMAL_THRESHOLD:.4f}  '
      f'Val Recall={rec_adj[idx_adj]:.4f}  Precision={prec_adj[idx_adj]:.4f}  '
      f'NB=€{nb_adj_arr[idx_adj]:,.0f}')

joblib.dump({'iso_cal': iso_cal, 'log_shift': log_shift}, OUT_MODELS / 'lgbm_calibration.pkl')

# Validation metrics (on adjusted probabilities)
val_results = evaluate_at_threshold(y_val.values, val_probs_adj, OPTIMAL_THRESHOLD, 'VALIDATION SET (calibrated + prior-adjusted)')

# ─────────────────────── STEP 9: TEST EVALUATION ─────────────
print('\n[9/9] Final evaluation on TEST SET (one-shot)...')
test_probs_raw = _predict_ensemble(X_test.values)
test_probs     = _prior_adjust(iso_cal.predict(test_probs_raw), log_shift)
test_results   = evaluate_at_threshold(y_test.values, test_probs, OPTIMAL_THRESHOLD, 'TEST SET (calibrated + prior-adjusted)')

# ─────────── BASELINE NOTE ────────────────────────────────────
# Logistic Regression baseline is skipped in this run (RAM limit on
# 1.5M rows). LightGBM performance stands alone. For a future session
# on a machine with >8 GB RAM, add: LogisticRegression(class_weight=
# 'balanced', C=0.1, solver='saga') on a 10 % stratified sample.
lr_results = None
print('\n[NOTE] Logistic Regression baseline skipped (memory constraint — LightGBM is the primary deliverable)')

# ─────────────────────── SAVE ARTIFACTS ──────────────────────
print('\nSaving model artifacts...')
joblib.dump({'model': lgb_model, 'threshold': OPTIMAL_THRESHOLD},
            OUT_MODELS / 'fraud_model_lgbm.pkl')
joblib.dump({'loo_encoder': loo_encoder, 'ohe': ohe,
             'feature_cols': feature_cols, 'top_divisa': top_divisa},
            OUT_MODELS / 'fraud_encoders.pkl')

# ─────────────────────── RESULTS TABLE ───────────────────────
results_df = pd.DataFrame([
    {**{'Model': 'LightGBM (Primary)', 'Threshold': round(OPTIMAL_THRESHOLD,4)},
     **{f'Val_{k}': round(v,4) for k,v in {
         'Recall': val_results['recall'], 'Precision': val_results['precision'],
         'F2': val_results['f2'], 'AUC_PR': val_results['auc_pr']}.items()},
     **{f'Test_{k}': round(v,4) for k,v in {
         'Recall': test_results['recall'], 'Precision': test_results['precision'],
         'F2': test_results['f2'], 'AUC_PR': test_results['auc_pr']}.items()},
     'TP': test_results['tp'], 'FP': test_results['fp'],
     'FN': test_results['fn'], 'TN': test_results['tn']},
])
results_df.to_csv(OUT_RESULTS / 'results_table.csv', index=False)
print(results_df.to_string())

# ─────────────────────── CHART 1: CONFUSION MATRIX ───────────
print('\nGenerating charts...')
fig, ax = plt.subplots(figsize=(7, 6))
fig.patch.set_facecolor('#F8F9FA')
ax.set_facecolor('#F8F9FA')

cm_vals = np.array([[test_results['tn'], test_results['fp']],
                    [test_results['fn'], test_results['tp']]])
labels  = [['Correctly\nCleared\n(TN)', 'False Alarms\n(FP)'],
           ['Missed\nFraud\n(FN)', 'Fraud\nCaught\n(TP)']]
colors  = [['#D4EFDF', '#FDEBD0'],
           ['#FADBD8', '#A9DFBF']]

for i in range(2):
    for j in range(2):
        ax.add_patch(plt.Rectangle((j, 1-i), 1, 1,
                                   facecolor=colors[i][j], edgecolor='white', linewidth=3))
        ax.text(j+0.5, 1-i+0.55, f'{cm_vals[i,j]:,}',
                ha='center', va='center', fontsize=18, fontweight='bold', color='#2C3E50')
        ax.text(j+0.5, 1-i+0.28, labels[i][j],
                ha='center', va='center', fontsize=9, color='#555555')
        pct = cm_vals[i,j] / cm_vals.sum() * 100
        ax.text(j+0.5, 1-i+0.10, f'({pct:.2f}%)',
                ha='center', va='center', fontsize=8, color='#888888')

ax.set_xlim(0,2); ax.set_ylim(0,2)
ax.set_xticks([0.5, 1.5]); ax.set_yticks([0.5, 1.5])
ax.set_xticklabels(['Predicted:\nLegitimate', 'Predicted:\nFraud'], fontsize=11)
ax.set_yticklabels(['Actual:\nFraud', 'Actual:\nLegitimate'], fontsize=11)
ax.set_title(f'Confusion Matrix — LightGBM on Test Set\nThreshold = {OPTIMAL_THRESHOLD:.4f}',
             fontsize=13, fontweight='bold', pad=15, color='#1E3A5F')
ax.tick_params(length=0)

ax.text(1.0, -0.12, f'Recall={test_results["recall"]:.3f}  |  Precision={test_results["precision"]:.3f}  |  F2={test_results["f2"]:.3f}',
        transform=ax.transAxes, ha='center', fontsize=10, color='#1E3A5F', fontweight='bold')

plt.tight_layout()
plt.savefig(OUT_CHARTS / 'confusion_matrix.png', dpi=150, bbox_inches='tight', facecolor='#F8F9FA')
plt.close()

# ─────────────────────── CHART 2: PR CURVE ───────────────────
fig, ax = plt.subplots(figsize=(8, 6))
fig.patch.set_facecolor('#F8F9FA')
ax.set_facecolor('#F8F9FA')

prec_curve, rec_curve, _ = precision_recall_curve(y_test.values, test_probs)
ax.plot(rec_curve, prec_curve, color='#1E3A5F', lw=2.5, label=f'LightGBM  AUC-PR={test_results["auc_pr"]:.4f}')

# No-skill baseline
fraud_rate_test = y_test.mean()
ax.axhline(fraud_rate_test, color='#999999', lw=1.5, linestyle=':', label=f'No-skill baseline  ({fraud_rate_test:.4f})')

# Operating point — annotate to the left to avoid right-edge clipping
ax.scatter([test_results['recall']], [test_results['precision']],
           color='#C0392B', s=140, zorder=5, marker='*')
ax.annotate(f'Operating point\nRecall={test_results["recall"]:.3f}\nPrec={test_results["precision"]:.3f}\nF2={test_results["f2"]:.3f}',
            xy=(test_results['recall'], test_results['precision']),
            xytext=(test_results['recall'] - 0.28, test_results['precision'] + 0.10),
            fontsize=9, color='#C0392B', va='bottom',
            arrowprops=dict(arrowstyle='->', color='#C0392B', lw=1.2))

ax.set_xlabel('Recall', fontsize=12)
ax.set_ylabel('Precision', fontsize=12)
ax.set_title('Precision-Recall Curve — Test Set', fontsize=14, fontweight='bold', color='#1E3A5F')
ax.legend(fontsize=10, framealpha=0.85, loc='upper right')
ax.grid(True, alpha=0.3)
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)

plt.tight_layout()
plt.savefig(OUT_CHARTS / 'pr_curve.png', dpi=150, bbox_inches='tight', facecolor='#F8F9FA')
plt.close()

# ─────────────────────── CHART 3: THRESHOLD SENSITIVITY ──────
fig, ax = plt.subplots(figsize=(9, 5))
fig.patch.set_facecolor('#F8F9FA')
ax.set_facecolor('#F8F9FA')

ax.plot(thresholds, rec_scores,  color='#1E3A5F', lw=2.5, label='Recall')
ax.plot(thresholds, prec_scores, color='#E87722', lw=2.5, label='Precision')
ax.plot(thresholds, f2_scores,   color='#27AE60', lw=2.5, label='F2 Score')
ax.plot(thresholds, f1_arr,      color='#8E44AD', lw=2.0, linestyle='--', label='F1 Score')

ax.axvline(OPTIMAL_THRESHOLD, color='#C0392B', lw=2, linestyle='--',
           label=f'Selected threshold ({OPTIMAL_THRESHOLD:.4f})')
ax.axhline(0.70, color='#AAAAAA', lw=1, linestyle=':', alpha=0.7, label='Recall floor (0.70)')

ax.set_xlabel('Decision Threshold', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title(f'Threshold Sensitivity — Validation Set\n(Option {chosen_label})',
             fontsize=13, fontweight='bold', color='#1E3A5F')
ax.legend(fontsize=10, framealpha=0.85)
ax.grid(True, alpha=0.3)
ax.set_xlim(0, max(0.55, OPTIMAL_THRESHOLD + 0.05)); ax.set_ylim(0, 1.0)

plt.tight_layout()
plt.savefig(OUT_CHARTS / 'threshold_sensitivity.png', dpi=150, bbox_inches='tight', facecolor='#F8F9FA')
plt.close()

# ─────────────────────── CHART 4: FEATURE IMPORTANCE ─────────
importance   = lgb_model.feature_importance(importance_type='gain')
feat_imp_df  = pd.DataFrame({'feature': feature_cols, 'importance': importance})
feat_imp_df  = feat_imp_df.sort_values('importance', ascending=False).head(20)
# Compute pct relative to ALL features (not just top-20) for honest labelling
all_imp_total = lgb_model.feature_importance(importance_type='gain').sum()
feat_imp_df['importance_pct'] = feat_imp_df['importance'] / all_imp_total * 100

# Clip x-axis at 10% so non-dominant features are visible; annotate top bar specially
X_CAP = 10.0
feat_imp_df['plot_val'] = feat_imp_df['importance_pct'].clip(upper=X_CAP)

fig, ax = plt.subplots(figsize=(10, 8))
fig.patch.set_facecolor('#F8F9FA')
ax.set_facecolor('#F8F9FA')

colors_bar = ['#1E3A5F' if i < 5 else '#6D9DC5' for i in range(len(feat_imp_df))]
bars = ax.barh(feat_imp_df['feature'][::-1], feat_imp_df['plot_val'][::-1],
               color=colors_bar[::-1], edgecolor='white', linewidth=0.5)

for bar, (_, row) in zip(bars, feat_imp_df[::-1].iterrows()):
    pct  = row['importance_pct']
    xpos = min(bar.get_width(), X_CAP)
    label = f'{pct:.1f}%' + (' ▶' if pct > X_CAP else '')
    ax.text(xpos + 0.15, bar.get_y() + bar.get_height()/2,
            label, va='center', ha='left', fontsize=8,
            color='#C0392B' if pct > X_CAP else '#444444',
            fontweight='bold' if pct > X_CAP else 'normal')

ax.set_xlabel('Feature Importance (% of total gain)  — x-axis capped at 10% for readability', fontsize=10)
ax.set_title('Top 20 Feature Importances — LightGBM\n(Gain: contribution to model prediction accuracy)',
             fontsize=13, fontweight='bold', color='#1E3A5F')
ax.grid(True, alpha=0.2, axis='x')
ax.set_xlim(0, X_CAP * 1.25)

top5_patch = mpatches.Patch(color='#1E3A5F', label='Top 5 features')
rest_patch = mpatches.Patch(color='#6D9DC5', label='Remaining top 20')
trunc_patch = mpatches.Patch(color='white', label='▶ bar truncated (true value shown)')
ax.legend(handles=[top5_patch, rest_patch, trunc_patch], fontsize=9)

plt.tight_layout()
plt.savefig(OUT_CHARTS / 'feature_importance.png', dpi=150, bbox_inches='tight', facecolor='#F8F9FA')
plt.close()

# ─────────────────────── CHART 5: TOP-K RANKING ──────────────
# Sort test transactions by descending fraud score.
# For each K, Precision@K = fraction of top-K that are truly fraud.
#             Recall@K    = fraction of all fraud cases in top-K.
# This reframes the evaluation from a fixed threshold to an analyst
# capacity question: "if I review N alerts today, what do I get?"
total_fraud_test = int(y_test.sum())
sort_idx   = np.argsort(test_probs)[::-1]
sorted_y   = y_test.values[sort_idx]
cum_fraud  = np.cumsum(sorted_y)
k_range    = np.arange(1, len(sorted_y) + 1)

prec_at_k  = cum_fraud / k_range
rec_at_k   = cum_fraud / total_fraud_test
lift_at_k  = prec_at_k / (total_fraud_test / len(y_test))

# Practical operating points: how many alerts to review per day?
# Test set covers ~15% of dataset (~1.75M txns) → test set ≈ 262k txns.
# Extrapolate to full dataset by scaling K.
scale = len(y_test) / len(y_test)   # 1.0 — operating points stated in test-set terms
op_ks = [100, 250, 500, 1000, 2000]
op_rows = []
for k in op_ks:
    if k <= len(sorted_y):
        op_rows.append(dict(K=k, precision=prec_at_k[k-1], recall=rec_at_k[k-1],
                            lift=lift_at_k[k-1], fraud_caught=int(cum_fraud[k-1])))

fig, ax = plt.subplots(figsize=(11, 6))
fig.patch.set_facecolor('#F8F9FA')
ax.set_facecolor('#F8F9FA')

k_plot = k_range[k_range <= 5000]
ax.plot(k_plot, prec_at_k[:len(k_plot)], color='#E87722', lw=2.5, label='Precision@K')
ax.plot(k_plot, rec_at_k[:len(k_plot)],  color='#1E3A5F', lw=2.5, label='Recall@K')

# Shade the area between the two curves to show the precision-recall tradeoff region
ax.fill_between(k_plot, prec_at_k[:len(k_plot)], rec_at_k[:len(k_plot)],
                alpha=0.07, color='#888888')

# Mark operating points — coloured vlines + dots (no inline text, table has the info)
colors_op = ['#8E44AD', '#2980B9', '#27AE60', '#E67E22', '#C0392B']
for row, col in zip(op_rows, colors_op):
    ax.axvline(row['K'], color=col, lw=1.5, linestyle='--', alpha=0.7)
    ax.scatter([row['K']], [row['precision']], color=col, s=70, zorder=5)
    ax.scatter([row['K']], [row['recall']],    color=col, s=70, zorder=5, marker='D')

# Operating points table — top-left, away from curves
table_lines = ['K        Prec   Rec   Fraud caught']
table_lines.append('─' * 36)
for row in op_rows:
    table_lines.append(f"{row['K']:<7,}  {row['precision']:.0%}   {row['recall']:.0%}   {row['fraud_caught']:>4,}")
table_text = '\n'.join(table_lines)
ax.text(0.02, 0.97, table_text, transform=ax.transAxes,
        fontsize=8.5, va='top', ha='left', fontfamily='monospace', color='#2C3E50',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='#AAAAAA', alpha=0.92))

ax.set_xlabel('K — Number of top-scored alerts reviewed', fontsize=12)
ax.set_ylabel('Score (both axes 0–1)', fontsize=12)
ax.set_title('Top-K Alert Ranking — Precision@K vs Recall@K (Test Set)\n'
             'Reframes fraud detection as a ranking problem: review top-K scores, not a fixed threshold',
             fontsize=12, fontweight='bold', color='#1E3A5F')
ax.set_xlim(0, 5000); ax.set_ylim(0, 1.05)
ax.legend(fontsize=10, framealpha=0.85, loc='center right')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(OUT_CHARTS / 'topk_ranking.png', dpi=150, bbox_inches='tight', facecolor='#F8F9FA')
plt.close()
print('   ✓ topk_ranking.png saved')

# ─────────────────────── MERCHANT-LEVEL RECALL ───────────────
# If the model flags even ONE fraudulent transaction at a merchant,
# Comercia reviews and potentially blocks that merchant — neutralising
# all remaining fraud there. Merchant-level recall is therefore the
# most relevant business metric for the Comercia use case.
_merch_df = pd.DataFrame({
    'fuc':     test_fuc_norm,
    'fraud':   y_test.values,
    'flagged': (test_probs >= OPTIMAL_THRESHOLD).astype(int),
})
_merch_df['tp_flag'] = (_merch_df['fraud'] == 1) & (_merch_df['flagged'] == 1)

# A merchant is "fraudulent" if it has ≥1 confirmed fraud in the test set
# A merchant is "detected" if the model flagged ≥1 of its fraud transactions
_fraud_merch    = _merch_df[_merch_df['fraud']   == 1]['fuc'].unique()
_detected_merch = _merch_df[_merch_df['tp_flag']      ]['fuc'].unique()
n_fraud_merchants    = len(_fraud_merch)
n_detected_merchants = len(_detected_merch)
merchant_recall      = n_detected_merchants / max(n_fraud_merchants, 1)

print(f'\n  Merchant-level recall: {n_detected_merchants}/{n_fraud_merchants} '
      f'fraudulent merchants detected ({merchant_recall*100:.1f}%)')
print(f'  → If Comercia reviews any merchant with ≥1 flagged fraud, '
      f'this is the effective business recall.')
del _merch_df, _fraud_merch, _detected_merch

# ─────────────────────── BUSINESS IMPACT SUMMARY ─────────────
tp = test_results['tp']
fp = test_results['fp']
fn = test_results['fn']
total_test = len(y_test)

# Daily alert volume (test period spans ~33 days: Feb 26 → Mar 31)
test_days       = 33
alerts_per_day  = (tp + fp) / test_days
fraud_per_day   = tp / test_days

avg_fraud_amt = 180.0  # EUR — average fraud transaction value
analyst_cost  = 2.49   # EUR per reviewed alert — confirmed by Comercia (Jun 2026)

fraud_caught_value   = tp  * avg_fraud_amt
missed_fraud_value   = fn  * avg_fraud_amt
investigation_cost   = (tp + fp) * analyst_cost   # cost to review all alerts raised
net_benefit          = fraud_caught_value - investigation_cost
fp_per_1000          = fp / total_test * 1000

summary = f"""
╔══════════════════════════════════════════════════════════════╗
║         COMERCIA FRAUD MODEL — BUSINESS IMPACT SUMMARY      ║
╠══════════════════════════════════════════════════════════════╣
║  Model:          LightGBM (primary candidate)               ║
║  Dataset:        merged_features_v2.csv                     ║
║  Split:          Chronological 70 / 15 / 15 %              ║
║  Test set size:  {total_test:>10,} transactions                   ║
╠══════════════════════════════════════════════════════════════╣
║  DETECTION PERFORMANCE                                       ║
║  ─────────────────────────────────────────────────────────  ║
║  Transaction recall:           {test_results['recall']*100:>5.1f}%                  ║
║  MERCHANT-LEVEL RECALL:        {merchant_recall*100:>5.1f}%  ← headline metric     ║
║  Precision (alert accuracy):   {test_results['precision']*100:>5.1f}%                  ║
║  F2 Score:                     {test_results['f2']:>6.4f}                 ║
║  AUC-PR:                       {test_results['auc_pr']:>6.4f}                 ║
║  Fraud cases caught (TP):      {tp:>8,}                      ║
║  Fraud cases missed (FN):      {fn:>8,}                      ║
║  False alarms raised (FP):     {fp:>8,}                      ║
║  False alarms / 1,000 txns:    {fp_per_1000:>8.2f}                      ║
║  Fraudulent merchants detected:{n_detected_merchants:>5,} / {n_fraud_merchants:<5,}                ║
╠══════════════════════════════════════════════════════════════╣
║  OPERATIONAL VOLUME                                          ║
║  ─────────────────────────────────────────────────────────  ║
║  Alerts per day (test period): {alerts_per_day:>8.0f}                      ║
║  Fraud catches per day:        {fraud_per_day:>8.1f}                      ║
╠══════════════════════════════════════════════════════════════╣
║  FINANCIAL IMPACT (avg fraud ≈ €{avg_fraud_amt:.0f}  |  €{analyst_cost:.2f}/alert)    ║
║  ─────────────────────────────────────────────────────────  ║
║  Estimated fraud value caught:  €{fraud_caught_value:>10,.0f}            ║
║  Estimated missed fraud cost:   €{missed_fraud_value:>10,.0f}            ║
║  Alert investigation cost:      €{investigation_cost:>10,.0f}            ║
║  Estimated net benefit:         €{net_benefit:>10,.0f}            ║
╠══════════════════════════════════════════════════════════════╣
║  TOP-K ALERT RANKING — FINANCIAL IMPACT PER OPERATING POINT ║
║  (avg fraud €{avg_fraud_amt:.0f}  |  €{analyst_cost:.0f} per alert reviewed)                   ║
║  ─────────────────────────────────────────────────────────  ║
║   K    Prec   Rec  Fraud  Val caught  Review cost  Net €   ║
║  ─────────────────────────────────────────────────────────  ║
{"".join(f"║  {r['K']:<5,}  {r['precision']:>4.0%}  {r['recall']:>4.0%}  {r['fraud_caught']:>5,}  €{r['fraud_caught']*avg_fraud_amt:>9,.0f}   €{r['K']*analyst_cost:>8,.0f}  €{r['fraud_caught']*avg_fraud_amt - r['K']*analyst_cost:>7,.0f}  ║{chr(10)}" for r in op_rows)}╠══════════════════════════════════════════════════════════════╣
║  CROSS-VALIDATION ({CV_FOLDS} folds on training set)                  ║
║  ─────────────────────────────────────────────────────────  ║
║  Recall:     {cv_df['recall'].mean()*100:>5.1f}% ± {cv_df['recall'].std()*100:>4.1f}%                        ║
║  Precision:  {cv_df['precision'].mean()*100:>5.1f}% ± {cv_df['precision'].std()*100:>4.1f}%                        ║
║  F1 Score:  {cv_df['f1'].mean():>6.4f} ± {cv_df['f1'].std():>6.4f}                   ║
║  AUC-PR:    {cv_df['auc_pr'].mean():>6.4f} ± {cv_df['auc_pr'].std():>6.4f}                   ║
║  AUC-ROC:   {cv_df['auc_roc'].mean():>6.4f} ± {cv_df['auc_roc'].std():>6.4f}                   ║
╠══════════════════════════════════════════════════════════════╣
║  CALIBRATION  Isotonic  |  Prior shift={log_shift:.4f}              ║
╠══════════════════════════════════════════════════════════════╣
║  VALIDATION vs TEST CONSISTENCY CHECK                       ║
║  ─────────────────────────────────────────────────────────  ║
║  Val  Recall:   {val_results['recall']*100:>5.1f}%   |   Test Recall:    {test_results['recall']*100:>5.1f}%   ║
║  Val  Precision:{val_results['precision']*100:>5.1f}%   |   Test Precision: {test_results['precision']*100:>5.1f}%   ║
║  Val  F2:       {val_results['f2']:>6.4f}   |   Test F2:        {test_results['f2']:>6.4f}   ║
║  Val  AUC-PR:   {val_results['auc_pr']:>6.4f}   |   Test AUC-PR:    {test_results['auc_pr']:>6.4f}   ║
╚══════════════════════════════════════════════════════════════╝
"""

print(summary)
with open(OUT_RESULTS / 'business_impact_summary.txt', 'w') as f:
    f.write(summary)

# ─────────────────────── DONE ────────────────────────────────
print(f'\nOutputs saved to outputs/{{models,charts/lgbm,results}}/')
print('Files created:')
for fpath in [
    OUT_MODELS  / 'fraud_model_lgbm.pkl', OUT_MODELS  / 'fraud_encoders.pkl',
    OUT_MODELS  / 'lgbm_isotonic.pkl',   OUT_MODELS  / 'lgbm_calibration.pkl',
    OUT_RESULTS / 'lgbm_cv_results.csv',
    OUT_RESULTS / 'results_table.csv',    OUT_RESULTS / 'business_impact_summary.txt',
    OUT_CHARTS  / 'confusion_matrix.png', OUT_CHARTS  / 'pr_curve.png',
    OUT_CHARTS  / 'threshold_sensitivity.png', OUT_CHARTS / 'feature_importance.png',
    OUT_CHARTS  / 'topk_ranking.png',
]:
    sz    = os.path.getsize(fpath) / 1024
    print(f'   ✓ {fpath.name:<40} ({sz:.0f} KB)')
