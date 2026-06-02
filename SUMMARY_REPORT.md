# Comercia: MIT/MOTO Fraud Detection
*Process and Results Summary, March 2025 to March 2026*

---

This report summarises the development and results of a two-tier fraud detection system for Comercia's MIT and MOTO card transactions. The short version: after working through a significant data challenge, we built a system where the merchant-level model delivers an estimated net benefit of €908,500 and the transaction-level model reaches the economic break-even threshold for the first time.

---

## The Problem

MIT (Merchant-Initiated) and MOTO (Mail-Order/Telephone-Order) transactions are the highest-risk segment of card payments. There is no cardholder present, so traditional authentication signals don't apply. The goal was a system precise enough to be economically worth running.

The maths is straightforward: at €15 per alert reviewed and €180 average fraud value, the break-even is 8.3% precision. For merchant investigations, it's 10% (€500 cost, €5,000 risk prevented).

---

## Data

We worked with 9,926,945 approved transactions across 36,163 merchants from March 2025 to March 2026, plus 4.5 million denied transactions used as behavioural signals.

The most important thing to understand about this dataset is what happened in October and November 2025. Fraud rates jumped from a baseline of roughly 0.05-0.09% to 0.28% in October and 0.42% in November. Those two months account for 50.7% of all fraud in the dataset. This was a coordinated ring attack, a group of fraudulent merchants and cards acting together.

This created a real problem for modelling. Any model trained on this data learns the ring's patterns, but then gets evaluated on post-spike normal fraud, which looks quite different. Every standard approach we tried broke down on this split.

---

## What We Built

**Features.** The pipeline produces 65 leakage-safe features covering card velocity, merchant fraud history, behavioural drift, graph-based centrality scores and more. The most important addition was time-windowed denial counts: how many times a card or merchant was denied in the last 7 and 30 days, not just lifetime totals. A card denied three times last week is a much stronger signal than one denied three times over the past year, and the ring-attack cards were accumulating denial patterns across merchants before any fraud was labelled. This is why the model can detect the ring in October without ever having trained on it.

All denial features are computed using only past data relative to each transaction, so there's no leakage.

**Why we moved from LightGBM to CatBoost.** LightGBM kept collapsing to one or two trees. The spike-dominated training set and the post-spike validation set were just too different, and the model found its best point in the first couple of rounds and stopped. CatBoost's ordered boosting builds residuals on held-out permutations, which directly addresses this kind of temporal shift. It also handles categorical features natively, cutting out a source of encoding noise. The result: 2,592 trees trained properly versus 1 tree with LightGBM.

The final CatBoost setup uses a learning rate of 0.01 with 3,000 iterations, L2 regularisation of 5, row subsampling of 80%, and monotone constraints on 19 features that have a known direction (more denials should mean more fraud, not less). Two sub-models are blended equally, one trained on spike months and one on non-spike months.

**Merchant Neural Network.** The merchant model aggregates transaction signals to merchant level and adds four feedback features from the CatBoost model (average and maximum fraud scores, score variance, flagging rate). It's a 59-feature MLP trained with 5-fold stratified cross-validation.

---

## Validation

The most honest way to evaluate a temporal model is to train on everything up to month M and predict month M+1, repeating this across the full period. Here's what that showed:

| Period | AUC-ROC | Top-1,000 precision | What it means |
|---|---|---|---|
| Jul-Sep 2025 | 0.754-0.868 | 0.4-0.9% | Normal fraud, model improving |
| Oct 2025 | 0.951 | 6.6% | Ring attack detected, not in training data |
| Nov 2025 | 0.942 | 13.0% | Above break-even during the campaign |
| Dec 2025-Mar 2026 | 0.810-0.886 | 2.6-6.2% | Post-spike, realistic deployment conditions |

Two things stand out. The model spots the fraud ring in October despite never training on spike data. The denial acceleration features carried that signal. And when a fraud campaign is actively running, the system is profitable (13% precision in November is well above the 8.3% break-even). The realistic range for normal operations is AUC-ROC 0.81 to 0.89.

---

## Results

**Transaction models.** CatBoost and LightGBM sit at different points on the precision-recall curve. CatBoost is selective and precise; LightGBM casts a wider net.

| | CatBoost | LightGBM |
|---|---|---|
| Trees trained | 2,592 + 2,052 | 1 |
| AUC-ROC | 0.933 | 0.883 |
| Precision | 8.3% | 3.6% |
| Recall | 2.2% | 26.2% |
| Net benefit | €0 (break-even) | -€62K |

CatBoost is the first model configuration to reach break-even on the test set. It gets there by being very selective, only flagging the cases it's most confident about.

**Merchant Neural Network.** Cross-validation precision of 57.4% is 5.7 times the 10% break-even threshold. The calibration set (used for temperature scaling and threshold selection) shows 70% precision and 80.6% recall.

| | 5-fold CV | Calibration set |
|---|---|---|
| Precision | 57.4% ± 12.2% | 70.0% |
| Recall | 92.6% ± 3.6% | 80.6% |
| AUC-PR | 0.897 ± 0.026 | 0.824 |
| Net benefit | | €908,500 |

The CV precision is the more honest planning number; the calibration set figures should be treated as directional given that set was also used for tuning.

---

## How to Use It

The system works best as a complement to existing fraud operations, not a replacement for human review. Three layers make sense:

CatBoost handles the highest-confidence cases. The flagging volume is small (Top-100 to 500 per day) but precision is at or above break-even, making these candidates for near-automatic action. LightGBM produces a broader pool when analyst capacity is available. The merchant model is for portfolio-level monitoring, identifying high-risk merchants for proactive investigation.

One thing worth being direct about: outside of active fraud campaigns, the test period fraud rate is 0.071%, and at that density CatBoost only catches 2.2% of cases. It is not designed for full coverage. The merchant model fills the portfolio gap, and both models become more valuable during the periods when they matter most, particularly when fraud is actively elevated.

With two to three years of data, the architecture would improve considerably. The one-year window we worked with was enough to demonstrate the approach, but the temporal signal will be more stable with a longer history.

---

*Comercia Fraud Detection Capstone · 9,926,945 transactions · 36,163 merchants · March 2025 to March 2026*
