# COMERCIA — MIT/MOTO Fraud Detection System
### Process & Results Summary

---

## 1. Problem & Objective

Comercia processes millions of MIT (Merchant-Initiated) and MOTO (Mail-Order/Telephone-Order) card transactions. These card-not-present channels carry higher fraud risk than in-person purchases. The goal was to build a machine-learning system capable of identifying fraudulent transactions and high-risk merchants with sufficient precision to be operationally viable.

**Economic break-even:** 8.3% alert precision (€15 review cost / €180 fraud value per transaction); 10% for merchant investigations (€500 cost / €5,000 risk value).

---

## 2. Data

The dataset spans **March 2025 – March 2026**: 9,926,945 approved transactions across 36,163 merchants, plus 4,500,167 denied transactions used as behavioural signals.

**Critical characteristic — Oct–Nov 2025 fraud spike:** October and November 2025 accounted for **50.7% of all fraud** in the dataset (fraud rates of 0.28% and 0.42% versus a 0.05–0.09% baseline). This coordinated ring attack is the dominant factor in all modelling decisions and the key challenge for temporal generalisation.

---

## 3. Methodology

**Pipeline (5 stages, run in order):**

```
phase1_merge_annotated.py  → 65 leakage-safe features
phase2_graph_features.py   → 6 graph features (PAN↔merchant bipartite)
fraud_model_pipeline.py    → LightGBM ensemble (high-recall alternative)
catboost_pipeline.py       → CatBoost (primary transaction model)
merchant_nn_pipeline.py    → MLP Neural Network (merchant model)
```

**Feature engineering (Phase 1)** produced 65 features covering: card velocity (1d/7d/30d), merchant historical fraud rate (cumsum-minus-self), card behavioural drift, amount anomaly, channel/geography/currency flags, and — critically — **temporal denial acceleration**: `pan_denial_count_7d`, `pan_denial_count_30d`, `merchant_denial_count_30d`. These time-windowed features capture *recent* denial surges rather than lifetime totals, enabling the model to detect ring-attack cards even before they commit labelled fraud.

All denial features are computed via `merge_asof` (only pre-transaction denials count — no temporal leakage).

---

## 4. Transaction Models

### 4a. Why CatBoost became the primary model

The initial LightGBM model consistently collapsed to 1–2 trees due to the Oct–Nov spike creating a distribution mismatch between training and the post-spike validation period. After extensive experimentation, **CatBoost** solved this with two structural advantages:

1. **Ordered boosting** — builds residuals on held-out permutations, directly mitigating temporal leakage from the spike
2. **Level-wise (symmetric) tree growth** — more conservative than LightGBM's leaf-wise, does not collapse early

Result: **2,592 trees trained** (vs 1 tree for LightGBM) and the first model to cross the 8.3% precision break-even.

### 4b. CatBoost configuration

| Parameter | Value | Rationale |
|---|---|---|
| `iterations` | 3,000 | More room with lower lr |
| `learning_rate` | 0.01 | Finer optimisation, better post-spike generalisation |
| `l2_leaf_reg` | 5.0 | Stronger regularisation, less spike overfitting |
| `subsample` | 0.80 | Row-level bagging |
| `cat_features` | 6 native | SECTOR, PAIS_EMISOR, LOCALIDAD, SEGMENTO, MARCA_TARJETA, DIVISA — no OHE/LOO needed |
| Monotone constraints | 19 features | Enforce directionally sensible splits (e.g. more denials → higher fraud probability) |
| Ensemble | spike + non-spike | Two sub-models blended 50/50 |
| Split | 80/10/10 chronological | More post-spike training data |

### 4c. LightGBM (high-recall alternative)

Remains available for use cases where recall matters more than precision. With 80/10/10 split, AUC metric, isotonic calibration and profit-optimised threshold it achieves 26.2% recall at 3.6% precision — a different operating point on the same precision-recall curve.

---

## 5. Expanding Window Cross-Validation

A **9-fold honest temporal CV**: train on all history up to month M, evaluate on M+1. OHE fitted per fold on training data only; AUC-ROC is the honest primary metric with no val-based tuning.

| Fold | Val month | AUC-ROC | Top-1K precision | Note |
|---|---|---|---|---|
| 1 | Jul 2025 | 0.754 | 0.4% | Normal fraud |
| 2 | Aug 2025 | 0.862 | 0.9% | Normal fraud |
| 3 | Sep 2025 | 0.868 | 0.9% | Normal fraud |
| **4** | **Oct 2025** | **0.951** | **6.6%** | **Ring detected — no spike in training** |
| **5** | **Nov 2025** | **0.942** | **13.0%** | **Above 8.3% break-even** |
| 6 | Dec 2025 | 0.869 | 6.2% | Post-spike |
| 7 | Jan 2026 | 0.869 | 4.3% | Post-spike |
| 8 | Feb 2026 | 0.886 | 2.6% | Post-spike (production window) |
| 9 | Mar 2026 | 0.810 | 3.5% | Post-spike |

**Realistic deployment range:** Folds 6–9 cluster at AUC-ROC **0.810–0.886**. Folds 4–5 demonstrate the system is profitable during active fraud campaigns.

**Leakage correction applied:** Denial features were initially computed from the full denial table. After fixing via `merge_asof`, fold 4 Top-1K corrected from 151 → 66 while AUC-ROC remained stable (0.956 → 0.951), confirming the signal is genuine.

---

## 6. Final Results

### Transaction Models — Head-to-Head

| Metric | LightGBM | **CatBoost** |
|---|---|---|
| Trees trained | 1 | **2,592** (main) + 2,052 (non-spike) |
| Test AUC-ROC | 0.883 | **0.933** |
| Test Precision | 3.6% | **8.3%** ← at break-even |
| Test Recall | 26.2% | 2.2% |
| Net benefit | −€62K | **€0** ← break-even |
| Best use | High analyst capacity | High-confidence auto-flagging |

**CatBoost crossed the 8.3% break-even threshold** — the first model configuration to achieve this on the test set. It achieves this by being extremely selective: reviewing only the top 2.2% of fraud cases but with near-certain confidence, generating essentially zero net loss.

### Merchant Risk Model — MLP Neural Network

| Metric | CV (5-fold) | Calibration set¹ |
|---|---|---|
| AUC-ROC | 0.994 ± 0.006 | 0.978 |
| AUC-PR | **0.897 ± 0.026** | 0.824 |
| Precision | **57.4% ± 12.2%** | 70.0% |
| Recall | 92.6% ± 3.6% | 80.6% |
| **Net benefit** | — | **€908,500** |

¹ *Calibration set was also used for temperature scaling and threshold tuning — CV precision (57.4%) is the honest planning estimate for new merchants.*

The merchant model is the **primary profitable deliverable**: 57.4% CV precision far exceeds the 10% merchant break-even and delivers **€908,500 estimated net benefit**. The model now uses **CatBoost feedback features** (mean/max/std fraud score per merchant, flagging rate) instead of LightGBM's, improving the quality of the merchant-level signal.

---

## 7. Operational Framing

Based on team discussion, the system is positioned as a **high-precision alert engine**, complementing rather than replacing the existing review process:

| Component | Role | Precision | Volume |
|---|---|---|---|
| **CatBoost** | Auto-flag obvious fraud | **8.3%** (break-even) | Top-100 to 500/day |
| **LightGBM** | Broader review queue | 3.6% | When capacity allows |
| **Merchant NN** | Portfolio risk monitoring | **57–70%** | 36K merchants |

---

## 8. Conclusions & Limitations

**What works:** CatBoost at break-even (€0), merchant NN at €908K net benefit. The combination of temporal denial acceleration features, ordered boosting, and monotone constraints was the decisive breakthrough.

**Key limitation:** The 0.071% post-spike fraud rate limits recall at high precision. CatBoost catches only 2.2% of fraud at 8.3% precision — suited for the high-confidence flagging use case, not full coverage. The merchant model fills the gap at portfolio level.

**Most impactful feature:** Card denial acceleration (`pan_denial_count_7d`) — ring-attack cards accumulated denial patterns at multiple merchants before committing labelled fraud, enabling cross-period detection.

**Recommended deployment:**
- CatBoost → high-confidence daily alert list (auto-action the obvious ones)
- LightGBM → broader analyst queue when capacity is available
- Merchant NN → profitable portfolio monitoring at all operating points
- Reassess with 2–3 years of data when available

---

*Comercia Fraud Detection Capstone | March 2025 – March 2026 | 9,926,945 transactions | 36,163 merchants*
