"""
================================================================================
PHASE 2 — GRAPH FEATURE ENGINEERING
================================================================================
Builds a PAN ↔ merchant bipartite graph from training transactions and computes
10 graph-derived features that capture network-level fraud signals invisible
to per-transaction models:

  NODE CENTRALITY
    pan_degree_global          — unique merchants this card visited (global)
    merchant_degree_global     — unique cards at this merchant (global)

  CONNECTED COMPONENTS  (ring-level exposure)
    pan_component_size         — how large is the subgraph this card belongs to
    merchant_component_size    — same, for the merchant

  FRAUD NEIGHBOURHOOD  (guilt-by-association, training labels only)
    pan_fraud_merchant_ratio   — fraction of this card's merchants with ≥1 fraud
    merchant_fraud_pan_ratio   — fraction of this merchant's cards involved in fraud
    merchant_fraud_card_count  — raw count of fraud-linked cards at this merchant

  RING DETECTION
    pan_shared_fraud_merchants — # merchants this card shares with known-fraud cards

  HITS SCORES  (bipartite authority/hub — natural for PAN ↔ merchant graphs)
    pan_hits_authority         — card authority score (high → visits fraud-hub merchants)
    merchant_hits_hub          — merchant hub score  (high → attracts fraud-authority cards)

All graph features are computed from TRAINING data only (same 70% chronological
split as fraud_model_pipeline.py) to avoid leakage, then joined to all rows
(train + val + test) via PAN / FUC_NORM dictionary lookups.

INPUT  : outputs/features/merged_features_v2.csv   (produced by phase1)
OUTPUT : outputs/features/merged_features_v3.csv   (read by fraud_model_pipeline)
================================================================================
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
IN_CSV     = SCRIPT_DIR / 'outputs' / 'features' / 'merged_features_v2.csv'
OUT_CSV    = SCRIPT_DIR / 'outputs' / 'features' / 'merged_features_v3.csv'
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

TRAIN_SIZE = 0.70   # must match fraud_model_pipeline.py

LOG = []
def log(msg, level='INFO'):
    ts   = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    line = f'[{ts}] [{level}]  {msg}'
    print(line, flush=True)
    LOG.append(line)

log('=' * 68)
log('PHASE 2 — GRAPH FEATURE ENGINEERING')
log('=' * 68)


# =============================================================================
# LOAD
# =============================================================================
log('Loading merged_features_v2.csv …')
df = pd.read_csv(IN_CSV, parse_dates=['FECHA_DT'], low_memory=False)
log(f'  {len(df):,} rows × {df.shape[1]} cols')

if 'PAN' not in df.columns:
    raise ValueError("PAN column missing — re-run phase1_merge_annotated.py first.")


# =============================================================================
# CHRONOLOGICAL TRAIN SPLIT  (same boundary as fraud_model_pipeline.py)
# =============================================================================
df.sort_values('FECHA_DT', inplace=True)
df.reset_index(drop=True, inplace=True)

n_train  = int(len(df) * TRAIN_SIZE)
train_df = df.iloc[:n_train]
log(f'  Training window: {train_df["FECHA_DT"].min().date()} → '
    f'{train_df["FECHA_DT"].max().date()}  ({len(train_df):,} rows)')


# =============================================================================
# BUILD INTEGER INDICES  (over the full dataset so val/test PANs are covered)
# =============================================================================
all_pans  = df['PAN'].unique()
all_merch = df['FUC_NORM'].unique()
pan_idx   = {p: i for i, p in enumerate(all_pans)}
merch_idx = {m: i for i, m in enumerate(all_merch)}
n_pans    = len(all_pans)
n_merch   = len(all_merch)
log(f'  Graph nodes: {n_pans:,} PANs  |  {n_merch:,} merchants')

tr_pan_i   = train_df['PAN'].map(pan_idx).values
tr_merch_i = train_df['FUC_NORM'].map(merch_idx).values


# =============================================================================
# BIPARTITE ADJACENCY MATRIX  (training only, binary)
# =============================================================================
log('Building bipartite adjacency matrix (training data) …')
A = sp.csr_matrix(
    (np.ones(len(train_df), dtype=np.float32), (tr_pan_i, tr_merch_i)),
    shape=(n_pans, n_merch)
)
A_bool = (A > 0).astype(np.float32)   # collapse repeated edges to 1
log(f'  Non-zero edges: {A_bool.nnz:,}')


# =============================================================================
# FEATURE 1 & 2 — DEGREE CENTRALITY
# =============================================================================
log('[1/3] Degree centrality …')

pan_degree   = np.array(A_bool.sum(axis=1)).ravel()   # unique merchants per card
merch_degree = np.array(A_bool.sum(axis=0)).ravel()   # unique cards per merchant

df['pan_degree_global']      = df['PAN'].map(
    dict(zip(all_pans, pan_degree))).fillna(0).astype('int32')
df['merchant_degree_global'] = df['FUC_NORM'].map(
    dict(zip(all_merch, merch_degree))).fillna(0).astype('int32')

log(f'  pan_degree      — median {np.median(pan_degree):.0f}  max {pan_degree.max():.0f}')
log(f'  merchant_degree — median {np.median(merch_degree):.0f}  max {merch_degree.max():.0f}')


# =============================================================================
# FEATURE 3 & 4 — CONNECTED COMPONENT SIZE
# Build the symmetric (n_pans + n_merch) square matrix for scipy's CC solver.
# Top-right block = A_bool  (PAN → merchant edges)
# Bottom-left     = A_bool.T (merchant → PAN edges)
# =============================================================================
log('[2/3] Connected components …')

n_total = n_pans + n_merch
sym = sp.bmat([
    [None,    A_bool ],
    [A_bool.T, None  ]
], format='csr')

n_comp, labels = connected_components(sym, directed=False)
comp_sizes     = np.bincount(labels)
log(f'  {n_comp:,} components  |  largest: {comp_sizes.max():,} nodes  '
    f'|  median: {np.median(comp_sizes):.0f}')

pan_comp_sizes   = comp_sizes[labels[:n_pans]]
merch_comp_sizes = comp_sizes[labels[n_pans:]]

df['pan_component_size']      = df['PAN'].map(
    dict(zip(all_pans, pan_comp_sizes))).fillna(1).astype('int32')
df['merchant_component_size'] = df['FUC_NORM'].map(
    dict(zip(all_merch, merch_comp_sizes))).fillna(1).astype('int32')


# NOTE: fraud-neighbourhood features (pan_fraud_merchant_ratio,
# merchant_fraud_pan_ratio, merchant_fraud_card_count, pan_shared_fraud_merchants)
# were removed because they have label leakage within training: a March 2025
# transaction by a card that commits fraud in November already "sees" those labels
# because the graph is built from the full training window. LightGBM exploits this
# in 1-2 trees, early stopping fires, and validation performance collapses.
# A leakage-safe version would require computing these incrementally (cumsum-minus-self
# at the graph level), left as future work.


# =============================================================================
# FEATURE 5 & 6 — HITS SCORES  (Hubs & Authorities)
# HITS is the natural PageRank variant for bipartite graphs:
#   Authority (PAN)     = card that visits high-hub merchants → suspicious
#   Hub       (merchant)= merchant visited by high-authority cards → risky
# Power iteration converges in ~20–30 steps.
# =============================================================================
log('[3/3] HITS authority / hub scores …')

auth = np.ones(n_pans,  dtype=np.float64)
hub  = np.ones(n_merch, dtype=np.float64)

for step in range(50):
    auth_new = A_bool.dot(hub)
    hub_new  = A_bool.T.dot(auth)
    norm_a   = np.linalg.norm(auth_new) + 1e-12
    norm_h   = np.linalg.norm(hub_new)  + 1e-12
    auth_new /= norm_a
    hub_new  /= norm_h
    delta = max(np.linalg.norm(auth_new - auth),
                np.linalg.norm(hub_new  - hub))
    auth, hub = auth_new, hub_new
    if delta < 1e-7:
        log(f'  HITS converged at step {step + 1}')
        break

df['pan_hits_authority'] = df['PAN'].map(
    dict(zip(all_pans, auth.astype(np.float32)))).fillna(0).astype('float32')
df['merchant_hits_hub']  = df['FUC_NORM'].map(
    dict(zip(all_merch, hub.astype(np.float32)))).fillna(0).astype('float32')

log(f'  authority max={auth.max():.6f}  hub max={hub.max():.6f}')


# =============================================================================
# SAVE
# =============================================================================
log('')
log(f'New features added (6):')
new_cols = [
    'pan_degree_global', 'merchant_degree_global',
    'pan_component_size', 'merchant_component_size',
    'pan_hits_authority', 'merchant_hits_hub',
]
for c in new_cols:
    log(f'  {c}')

log(f'Saving {OUT_CSV.name} …')
df.to_csv(OUT_CSV, index=False)
log(f'  Saved: {len(df):,} rows × {df.shape[1]} cols')

log_path = OUT_CSV.parent / 'graph_features_log.txt'
with open(log_path, 'w') as f:
    f.write('\n'.join(LOG))
log(f'  Log:   {log_path.name}')
log('DONE.')
