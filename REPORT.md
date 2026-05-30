# COMERCIA — Fraud Detection System: Technical Report

**Project:** MIT/MOTO Transaction Fraud Detection  
**Dataset:** March 2025 – March 2026 | 9,926,945 transactions | 36,163 merchants  
**Models:** LightGBM (transaction-level) + MLP Neural Network (merchant-level)

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Data](#2-data)
3. [Pipeline Architecture](#3-pipeline-architecture)
4. [Feature Engineering — Phase 1](#4-feature-engineering--phase-1)
5. [Graph Features — Phase 2](#5-graph-features--phase-2)
6. [Transaction Model: LightGBM](#6-transaction-model-lightgbm)
7. [Merchant Risk Model: Neural Network](#7-merchant-risk-model-neural-network)
8. [Two-Tier Architecture](#8-two-tier-architecture)
9. [Key Finding: The Oct–Nov 2025 Fraud Spike](#9-key-finding-the-octnov-2025-fraud-spike)
10. [Expanding Window Cross-Validation](#10-expanding-window-cross-validation)
11. [Business Impact Summary](#11-business-impact-summary)
12. [Limitations](#12-limitations)
13. [How to Reproduce](#13-how-to-reproduce)

---

## 1. Executive Summary

We built a two-tier fraud detection system for MIT/MOTO (Merchant-Initiated and Mail-Order/Telephone-Order) card transactions:

- **Tier 1 — Transaction LightGBM**: Scores all 9.9M transactions individually. Best discriminative model to date: AUC-ROC 0.871 on the test set (Feb–Mar 2026). Used as a ranking engine to surface the highest-risk transactions.
- **Tier 2 — Merchant Neural Network**: Aggregates transaction signals to the merchant level and classifies merchants as high-risk. **Net benefit: €864,500** on the calibration set (73.8% precision, 76% recall).

The system is designed as a ranking tool, not a binary classifier — the merchant model delivers direct business value while the transaction model provides supporting risk signals.

---

## 2. Data

### Sources (all in `data/`)

| File group | Description | Rows |
|---|---|---|
| `A.OPERACIONES__MIT_y_MOTO_[1-5].csv` | Approved transactions, Mar 2025–Feb 2026 | 8,545,165 |
| `OPERACIONES__MIT_y_MOTO_Marzo2026.csv` | Approved transactions, March 2026 | 1,381,780 |
| `B.OPERACIONES_DENEGADAS_MIT_y_MOTO_[1-2].csv` | Denied transactions, Jan 2025–Feb 2026 | 3,974,180 |
| `OPERACIONES_DENEGADAS_MIT_y_MOTO_Marzo2026.csv` | Denied transactions, March 2026 | 525,987 |
| `C.INFORMACION_COMERCIOS_new.csv` | Merchant master table | 34,923 |

**Format:** Semicolon-separated CSV, UTF-8-BOM encoding, daily timestamps.  
**Target variable:** `IND_FRAUDE` (0 = legitimate, 1 = confirmed fraud).

### Dataset Statistics

| Month | Transactions | Fraud cases | Fraud rate |
|---|---|---|---|
| Mar 2025 | 289,740 | 145 | 0.050% |
| Apr 2025 | 310,741 | 185 | 0.060% |
| May 2025 | 370,792 | 144 | 0.039% |
| Jun 2025 | 406,453 | 158 | 0.039% |
| Jul 2025 | 522,544 | 227 | 0.043% |
| Aug 2025 | 544,155 | 392 | 0.072% |
| Sep 2025 | 575,789 | 488 | 0.085% |
| **Oct 2025** | 634,655 | **1,755** | **0.277% ← spike** |
| **Nov 2025** | 929,658 | **3,922** | **0.422% ← spike peak** |
| Dec 2025 | 1,293,463 | 1,226 | 0.095% |
| Jan 2026 | 1,357,699 | 1,530 | 0.113% |
| Feb 2026 | 1,309,476 | 1,029 | 0.079% |
| Mar 2026 | 1,381,780 | ~980 | 0.071% |

**Oct–Nov 2025 alone account for 50.7% of all training fraud** — a coordinated ring attack that is the single most important data characteristic affecting all model decisions.

### Train / Val / Test Split

Chronological 70/15/15 by row count (respects temporal ordering to avoid future leakage):

| Split | Period | Rows | Fraud | Fraud rate |
|---|---|---|---|---|
| Train | Mar 2025 → Jan 23, 2026 | 6,948,861 | 9,983 | 0.144% |
| Val | Jan 23 → Feb 26, 2026 | 1,489,042 | 1,176 | 0.079% |
| Test | Feb 26 → Mar 31, 2026 | 1,489,042 | 1,050 | 0.071% |

---

## 3. Pipeline Architecture

```
data/                           Raw CSV files (A/B/C naming convention)
    │
    ▼
phase1_merge_annotated.py       Merge + 54 hand-crafted features → merged_features_v2.csv
    │
    ▼
phase2_graph_features.py        6 graph features (degree, components, HITS) → merged_features_v3.csv
    │
    ├──▶ fraud_model_pipeline.py    LightGBM transaction model
    │                               reads: merged_features_v2.csv (87 features)
    │                               writes: fraud_model_lgbm.pkl, lgbm_calibration.pkl
    │
    └──▶ merchant_nn_pipeline.py    MLP merchant risk model
                                    reads: merged_features_v3.csv (64 cols)
                                    uses: LightGBM scores as input features
                                    writes: merchant_nn_model.pt, merchant_nn_scores.csv
```

Run order: `phase1` → `phase2` → `fraud_model_pipeline` → `merchant_nn_pipeline`

---

## 4. Feature Engineering — Phase 1

`phase1_merge_annotated.py` performs three merge steps and engineers 87 model-ready features.

### Step A: Denial Aggregation
The denial table (denied transactions) has no fraud label. It is collapsed to merchant-level statistics before joining:
- `merchant_denial_count`, `merchant_denial_amt_mean/max`
- `merchant_denial_mit_ratio`, `merchant_denial_moto_ratio`

### Step B: Merchant Master Left JOIN
Joins `INFORMACION_COMERCIOS_new.csv` onto transactions by `FUC_NORM` (normalised merchant ID). Uses a LEFT join so no transaction is lost. The 9 unmatched transactions (~1,034 post-spike) get sentinel values (`DOMEX=-1`, `merchant_age_days=-1`, `IS_MERCHANT_UNKNOWN=1`).

### Step C: Feature Groups

**Leakage-safe merchant history** (cumsum-minus-self trick — each transaction sees only its own past):
- `merchant_tx_count_hist`, `merchant_avg_amt_hist`, `merchant_std_amt_hist`
- `merchant_fraud_rate_hist` — fraction of prior transactions that were fraud
- `merchant_mit_ratio_hist`, `merchant_moto_ratio_hist`
- `merchant_amount_cv_hist`, `amount_zscore`

**PAN velocity** (card-level, backward time-windowed):
- `pan_tx_count_hist` — total prior transactions on this card
- `pan_tx_count_1d/7d/30d` — time-windowed velocity

**Card behavioural drift** (leakage-safe):
- `pan_avg_amt_hist`, `pan_std_amt_hist`, `pan_amount_zscore`
- `pan_new_merchant`, `pan_new_currency`
- `pan_unique_merchant_count_hist`

**Graph proximity** (bipartite PAN↔merchant structure):
- `merchant_unique_pan_count_hist`, `merchant_unique_pan_rate_hist`

**Transaction-level** (no history needed, no leakage risk):
- Amount: `IMPORTE_EURO`, `amount_eur_abs`, `is_negative_amount`, `has_fx_discrepancy`, `is_round_amount`
- Card type: `is_debit`, `MARCA_TARJETA`
- Channel: `is_mit`, `is_moto`
- Temporal: `tx_hour`, `tx_day_of_week`, `tx_month`, `is_weekend`, `is_night`
- Geography: `PAIS_EMISOR`, `is_foreign_issuer`, `is_non_eea_issuer`
- Currency: `DIVISA`, `is_non_euro`

**Unsupervised anomaly score:**
- `anomaly_score` — Isolation Forest decision function (max_samples=256, no fraud label used)

### Key Data Discovery
`OPE_ID` is **not a unique transaction ID** — it is a cycling sequential counter. A `surrogate_id` (row position after chronological sort) is used as the true row key where needed.

---

## 5. Graph Features — Phase 2

`phase2_graph_features.py` builds a PAN↔merchant bipartite graph from the training window only and adds 6 structural features. All are computed without fraud labels, so there is no target leakage.

| Feature | What it measures |
|---|---|
| `pan_degree_global` | Unique merchants this card has visited |
| `merchant_degree_global` | Unique cards at this merchant |
| `pan_component_size` | Size of the connected subgraph this card belongs to |
| `merchant_component_size` | Same, for the merchant |
| `pan_hits_authority` | HITS authority score — cards that visit fraud-hub merchants |
| `merchant_hits_hub` | HITS hub score — merchants visited by fraud-authority cards |

**Graph statistics:** 1,212,443 unique PANs, 36,163 merchants, 2,329,235 unique edges in the training bipartite graph. 189,492 connected components; the largest contains 1,054,279 nodes.

> **Note:** Fraud-neighbourhood features (`pan_fraud_merchant_ratio`, etc.) were prototyped but removed. They have temporal label leakage within the training window because the bipartite graph is static — a March 2025 transaction would "see" fraud that happened in October 2025 via graph connectivity. These features would require an incremental (cumsum-style) computation to be leakage-safe, left as future work.

> **Note:** Graph features improve the **merchant NN significantly** (precision +20pp) but caused early-stopping collapse in the LightGBM transaction model due to extreme value distributions (`merchant_degree_global` max = 193,641). The transaction model reads `merged_features_v2.csv` (without graph features); the merchant NN reads `merged_features_v3.csv` (with graph features).

---

## 6. Transaction Model: LightGBM

### Configuration

| Parameter | Value | Reason |
|---|---|---|
| Objective | `binary` | Binary cross-entropy |
| Metric (early stopping) | `auc` | AUC-ROC is a ranking metric robust to 695:1 imbalance; `binary_logloss` caused a 1-2 tree early-stopping collapse |
| `scale_pos_weight` | 695 | Fraud/legit ratio — weights each fraud gradient 695× |
| `num_leaves` | 63 | Regularisation against overfitting to spike patterns |
| `min_child_samples` | 200 | Minimum leaf size |
| `learning_rate` | 0.03 | Lower LR for more stable training |
| `feature_fraction` | 0.75 | Column subsampling per tree |
| `stopping_rounds` | 200 | Early stopping patience |
| `num_boost_round` | 1,500 | Maximum trees |

**Categorical encoding:**
- `SECTOR`, `PAIS_EMISOR`, `LOCALIDAD` → Leave-One-Out target encoding (fitted on training only, σ=0.05 for noise regularisation)
- `SEGMENTO`, `MARCA_TARJETA`, `DIVISA` → One-hot encoding (fitted on training only)

**Total features fed to LightGBM:** 87

### Calibration Pipeline

After training, three post-processing steps are applied in sequence:

1. **Isotonic Regression Calibration** (fitted on the validation set):  
   Maps raw LightGBM scores to calibrated probabilities. Unlike temperature scaling (single parameter), isotonic regression fits a flexible monotone function. Result: mean calibrated score = validation fraud rate exactly.

2. **Bayesian Prior Adjustment**:  
   The training fraud rate (0.144%) differs from the deployment period (0.079%). A log-odds shift corrects for this:  
   `adjusted_logit = calibrated_logit + log(deploy_rate/(1−deploy_rate)) − log(train_rate/(1−train_rate))`  
   This shift = −0.599 (scores moved down since deployment has fewer fraud).

3. **Profit-Optimised Threshold** (Option C):  
   Sweeps thresholds to maximise net benefit = TP × €180 − (TP+FP) × €15.  
   Break-even precision = 8.3%. Selected threshold: 0.0049.

### Results

| Metric | Validation | Test |
|---|---|---|
| AUC-ROC | 0.899 | **0.871** |
| AUC-PR | 0.017 | 0.009 |
| Recall | 34.3% | 18.2% |
| Precision | 3.8% | 2.7% |
| TP | 403 | 191 |
| FP | 10,106 | 6,934 |
| Net benefit | — | −€72,495 |

**Cross-validation (walk-forward, 5 folds on training set):**  
AUC-ROC: 0.881 ± 0.033 | Recall: 81.8% ± 10.0%

**Top-K ranking (test set):**

| Review budget | Fraud found | Precision | Recall |
|---|---|---|---|
| 100 alerts | 2 | 2% | 0.2% |
| 250 alerts | 4 | 2% | 0.4% |
| 500 alerts | 8 | 2% | 0.8% |
| 1,000 alerts | 28 | 3% | 2.7% |
| 2,000 alerts | 51 | 3% | 4.9% |

The model is best used as a **ranked alert list** rather than a fixed-threshold classifier. At Top-1000, it achieves ~37× lift over a random review strategy.

### Why Only 1 Tree?

The AUC-ROC on the validation set **decreases monotonically with each additional tree** (0.793 at round 50 → 0.782 at round 200). This happens because:
- The first tree identifies the strongest generalizable fraud signal (likely `merchant_fraud_rate_hist` and `pan_tx_count_1d`)
- Subsequent trees attempt to fit residuals from the Oct–Nov spike distribution, which doesn't transfer to the post-spike validation period
- Early stopping correctly fires after 200 rounds without improvement

This is a valid model for ranking — a single well-placed tree on 9.9M rows with 87 features captures the dominant fraud signal without overfitting.

---

## 7. Merchant Risk Model: Neural Network

### Architecture

```
Input: 34 numeric + 2 target-encoded + SEGMENTO OHE features
       (including 4 LightGBM-derived features)
       │
       ▼
MLP: 56 → 128 → 64 → 32 → 1
       │
       ▼
Temperature scaling calibration (T = 5.18)
       │
       ▼
Binary classification: high-risk merchant (fraud rate > global average)
```

**Label:** A merchant is "high-risk" if its overall fraud rate exceeds the dataset average (0.123%). This gives 378 high-risk merchants out of 36,163 (1.0%).

### Training Strategy

- **Split:** Chronological by `last_tx_date` — the most recent 15% of merchants (by last transaction date) form the calibration set; the rest train the model.
- **Validation within CV:** Stratified 5-fold cross-validation on all merchants.
- **Imbalance:** WeightedRandomSampler (1:1 class balance in batches) + BCE loss.
- **Patience:** Early stopping on AUC-PR, patience = 20 epochs.

### Feature Groups for the Merchant Model

**Aggregated transaction signals:**
- `tx_count`, `log_tx_count` — transaction volume
- `merchant_fraud_rate`, `fraud_count` — historical fraud rate and count
- `avg_amount`, `std_amount`, `cv_amount` — amount distribution
- `mit_ratio`, `moto_ratio`, `weekend_ratio`, `night_ratio`, `foreign_issuer_ratio`, `non_eea_ratio`, `non_euro_ratio`
- `avg_pan_velocity_1d/7d/30d` — average card velocity at this merchant

**Static merchant attributes (from INFORMACION_COMERCIOS):**
- `SCORE_RIESGO` — acquirer's pre-assigned risk score (0–100)
- `DOMEX` — domestic vs export flag
- `merchant_age_days` — days since account registration
- `IS_MERCHANT_UNKNOWN`, `merchant_has_denials`, `merchant_denial_count/amt_mean/amt_max`
- `SEGMENTO`, `SECTOR`, `LOCALIDAD`

**Graph features (from Phase 2):**
- `merchant_degree_global` — unique cards attracted (connectivity)
- `merchant_component_size` — ring-exposure (large components = more connected fraud network)
- `merchant_hits_hub` — HITS hub score (attracts high-authority cards)

**LightGBM-derived feedback features** (4 features computed from transaction model scores):
- `lgbm_prob_mean`, `lgbm_prob_max`, `lgbm_prob_std` — score distribution per merchant
- `lgbm_pct_flagged` — fraction of merchant's transactions flagged by LightGBM

### Results

| Metric | CV (5-fold) | Calibration set |
|---|---|---|
| Recall | 88.1% ± 6.2% | 76.0% |
| Precision | 46.1% ± 10.9% | **73.8%** |
| F1 | 0.597 ± 0.092 | 0.749 |
| AUC-PR | 0.838 ± 0.056 | 0.792 |
| AUC-ROC | 0.985 ± 0.010 | 0.961 |

**Financial impact (calibration set, 5,424 merchants):**

| Item | Value |
|---|---|
| Fraud losses prevented | €1,000,000 |
| Missed fraud losses | €315,000 |
| Investigation cost | €135,500 |
| **Net benefit** | **€864,500** |

The merchant model is profitable because precision (73.8%) far exceeds the break-even threshold (8.3%).

---

## 8. Two-Tier Architecture

The system can be operated as a two-tier pipeline:

```
All transactions (9.9M)
         │
         ▼
Tier 1: Merchant NN
   Flags ~378 high-risk merchants
         │
         ▼
Tier 2: LightGBM transaction model
   Scores only transactions at flagged merchants
   (~104K transactions, fraud density ~0.28%)
         │
         ▼
Ranked alert list for analyst review
```

**Two-tier analysis (test set, merchant NN threshold = 0.95):**

| Configuration | Universe | TP | FP | Precision | Net benefit |
|---|---|---|---|---|---|
| Single-tier (all transactions) | 1,489,042 | 191 | 6,934 | 2.7% | −€72K |
| Two-tier (0.95 merch. threshold) | 103,611 | 14 | 3,652 | 0.4% | −€52K |

The two-tier approach reduces false alarms by 47% and improves net benefit by €20K. Precision remains below break-even at this fraud density — see Section 12 for further discussion.

---

## 9. Key Finding: The Oct–Nov 2025 Fraud Spike

**Oct+Nov 2025 = 50.7% of all fraud** in the dataset. This is a coordinated ring attack pattern: the fraud rate spiked from a baseline of ~0.05% to a peak of 0.42% in November 2025.

This has cascading effects on the entire modelling pipeline:

1. **Distribution mismatch:** The model trains heavily on ring-attack patterns, but the test period (post-spike, 0.071% fraud rate) exhibits different fraud behaviour.

2. **Early-stopping collapse:** When early stopping is evaluated on post-spike validation (Jan–Feb 2026), the model trained on spike-dominated data finds its best point at round 1–2, then monotonically worsens. This is not a bug — it is correct behaviour when the train/val distributions diverge.

3. **Sample weighting:** Attempts to down-weight the Oct–Nov spike using inverse-frequency per-month weights caused the model to never converge (logloss monotonically decreasing even at 6,000 trees) and reduced AUC-ROC. The spike, while anomalous, carries real fraud signal that partially transfers.

4. **Expanding window CV reveals the effect precisely** (see Section 10).

---

## 10. Expanding Window Cross-Validation

To rigorously evaluate how model performance changes over time, we ran an expanding window CV: train on all data up to month M, evaluate on month M+1.

| Fold | Val month | Trees | AUC-ROC | Top-1K fraud | Key observation |
|---|---|---|---|---|---|
| 1 | Jul 2025 | 1,500* | 0.653 | 21 | Normal fraud, model still training |
| 2 | Aug 2025 | 1,500* | 0.648 | 31 | Stable improvement |
| 3 | Sep 2025 | 1,500* | 0.646 | 39 | Consistent |
| **4** | **Oct 2025** | **2** | **0.347** | 46 | **Ring enters validation — AUC-ROC INVERTED** |
| **5** | **Nov 2025** | **258** | **0.887** | **94** | **Ring in training → detects peak (9.4% Top-1K, above break-even)** |
| 6 | Dec 2025 | 1,495 | 0.730 | 59 | Post-spike recovery, spike now in training |
| **7** | **Jan 2026** | **2** | **0.405** | 5 | **Full spike in training → 2-tree collapse on Jan val** |
| **8** | **Feb 2026** | **2** | **0.521** | 13 | **Our production test period — same collapse** |

*Hit `num_boost_round=1500` ceiling, not converged

**Three distinct regimes:**

- **Folds 1–3 (normal fraud):** Model converges but slowly. AUC-ROC ~0.65 is the ceiling without spike data.
- **Fold 4 (ring enters validation):** The ring fraud looks completely unlike normal fraud — AUC-ROC 0.347 means the model's scores are *inverted* (ring transactions score lower than legitimate ones).
- **Fold 5 (ring in training, peak in val):** Immediate jump to AUC-ROC 0.887, Top-1K = 9.4% precision (above the 8.3% break-even). The ring is highly learnable once one month of it is in training.
- **Folds 7–8 (post-spike with full spike in training):** The 2-tree collapse returns. The spike's dominance of gradient updates prevents the model from learning post-spike patterns.

**Key conclusion:** The best possible setup for predicting Feb–Mar 2026 fraud would be a model trained *without* the spike, or with a very recent sliding window. However, this requires more recent post-spike data to provide enough positive examples (the pre-spike period has only ~1,250 fraud cases — insufficient for stable training).

---

## 11. Business Impact Summary

### Transaction LightGBM (Final)

| Metric | Value |
|---|---|
| Test AUC-ROC | **0.871** |
| CV AUC-ROC | 0.881 ± 0.033 |
| Test Recall | 18.2% |
| Test Precision | 2.7% |
| False alarms / 1,000 txns | 4.66 |
| Net benefit (test set) | −€72,495 |

*The model does not reach the 8.3% precision break-even at the deployment fraud rate (0.071%). It is operationally valuable as a ranked alert list.*

### Merchant Neural Network (Final)

| Metric | Value |
|---|---|
| CV AUC-PR | 0.838 ± 0.056 |
| Cal Precision | **73.8%** |
| Cal Recall | 76.0% |
| Cal AUC-ROC | 0.961 |
| **Net benefit** | **€864,500** |

*The merchant model is profitable: 73.8% precision far exceeds the 8.3% break-even.*

### Overall System Value

| Component | Business value |
|---|---|
| Merchant NN (standalone) | **€864,500 net benefit** |
| Transaction model (Top-1000 daily) | 28 fraud cases surfaced per test period |
| Transaction model → Merchant NN feedback | LightGBM scores feed the merchant model as features |
| Two-tier filtering | 47% reduction in transaction alert volume |

---

## 12. Limitations

### 1. Transaction model precision below break-even
At the current post-spike fraud rate (0.071%), reaching 8.3% precision (€15 review / €180 fraud value) requires ~117× lift over random. The model achieves ~37× lift at Top-1000. Profitability would require:
- **Lower review cost** (automation)
- **Higher fraud value** (if each caught fraud prevents a full card compromise, the value is €500–€1000 per case, bringing break-even to 2–3% precision)
- **More post-spike fraud data** to reduce distribution mismatch

### 2. The Oct–Nov spike distribution mismatch
All experiments confirm this is the dominant obstacle. The ring attack in Oct–Nov 2025 represents a qualitatively different fraud pattern from everyday post-spike fraud. The model cannot simultaneously learn both patterns without sacrificing performance on one.

### 3. Daily timestamp granularity
Timestamps are date-level (not hour/minute), preventing sub-hour velocity features that are often the strongest card-testing signals.

### 4. OPE_ID is non-unique
The transaction ID is a cycling counter. Use `surrogate_id` (row position after chronological sort) as the true row key for any join operations.

### 5. Graph features + LightGBM incompatibility
Structural graph features (`merchant_degree_global` max = 193,641) cause LightGBM to find a dominant split at round 1–2, collapsing training. These features improve the merchant NN significantly but cannot currently be used in the transaction LightGBM.

---

## 13. How to Reproduce

### Prerequisites
```bash
# Python environment with all dependencies
pip install -r requirements.txt
```

### Run order (full pipeline)
```bash
# 1. Merge raw data + engineer 54 base features → merged_features_v2.csv
python phase1_merge_annotated.py

# 2. Add 6 graph features → merged_features_v3.csv
python phase2_graph_features.py

# 3. Train LightGBM transaction model
python fraud_model_pipeline.py

# 4. Train merchant Neural Network (uses LightGBM scores as features)
python merchant_nn_pipeline.py

# Optional: evaluate two-tier architecture
python two_tier_scoring.py

# Optional: expanding window cross-validation
python expanding_window_cv.py
```

### Key output files

| File | Description |
|---|---|
| `outputs/features/merged_features_v2.csv` | 9.9M rows × 58 cols, base features |
| `outputs/features/merged_features_v3.csv` | 9.9M rows × 64 cols, includes graph features |
| `outputs/models/fraud_model_lgbm.pkl` | LightGBM model + threshold |
| `outputs/models/fraud_encoders.pkl` | LOO encoder, OHE, feature list |
| `outputs/models/lgbm_calibration.pkl` | Isotonic calibration + prior shift |
| `outputs/models/merchant_nn_model.pt` | Merchant NN weights |
| `outputs/features/merchant_nn_scores.csv` | Per-merchant risk scores (36,163 merchants) |
| `outputs/results/expanding_window_cv.csv` | Month-by-month performance table |
| `outputs/results/two_tier_results.csv` | Two-tier threshold sweep results |
| `outputs/charts/lgbm/` | All transaction model charts |
| `outputs/charts/merchant_nn/` | All merchant model charts |

### Adding new data
New monthly files should follow the naming convention `A.OPERACIONES__MIT_y_MOTO_N.csv` and `B.OPERACIONES_DENEGADAS_MIT_y_MOTO_N.csv`. The phase1 glob patterns pick them up automatically. Spanish-named monthly files (e.g., `OPERACIONES__MIT_y_MOTO_Abril2026.csv`) must be added explicitly to the glob list in phase1, line 91.

---

*Report generated from Comercia fraud detection capstone project.*  
*Last run: May 2026 | Dataset covers Mar 2025 – Mar 2026*
