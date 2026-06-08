"""
================================================================================
PHASE 1 — THE PERFECT MERGE
Steps A → B → C  |  Feature Engineering  |  Quality Gates

PURPOSE:
    Take the raw CSV files from data/ and combine them into one clean,
    ready-to-model table enriched with merchant info, denial history,
    and behavioural features.

OUTPUT:
    merged_features_v2.csv  — the final feature table
    merge_audit_log.txt     — a timestamped log of every step and quality check

HOW TO READ THIS FILE:
    The script runs top-to-bottom in five logical blocks:
        1. Load the three source files
        2. STEP A  — summarise the denied-transactions table
        3. STEP B  — join merchant info onto approved transactions
        4. STEP C  — build features (merchant history, card velocity, denial stats)
        5. Quality gates — 6 automated checks before saving

DISCOVERY NOTES (findings made during this work):
    • FUC (merchant ID) had silent leading-zero truncation — fixed here
    • OPE_ID is NOT a unique transaction ID — it's a cycling counter
      → surrogate_id was added as the real row identifier
    • Several features would have caused "data leakage" (model cheating)
      → all fixed using hi storical-only calculations (see STEP C-1 and C-2)
================================================================================
"""

import pandas as pd
import numpy as np
import warnings, gc
from datetime import datetime
from pathlib import Path

# Suppress pandas warnings that aren't relevant to our work
warnings.filterwarnings("ignore")

# ── File paths and format settings ───────────────────────────────────────────
# SCRIPT_DIR = the folder this script lives in (Code/)
# DATA_DIR   = the data/ subfolder next to this script (Code/data/)
# SEP        = semicolon delimiter (Spanish CSV convention, not comma)
# ENC        = utf-8-sig handles the invisible BOM byte at the start of these files
SCRIPT_DIR  = Path(__file__).parent
DATA_DIR    = SCRIPT_DIR / "data"
OUT_FEAT    = SCRIPT_DIR / "outputs" / "features"
OUT_FEAT.mkdir(parents=True, exist_ok=True)
SEP  = ";"
ENC  = "utf-8-sig"

# These two lists collect log messages and any failed quality checks
LOG    = []
ISSUES = []


# ── Helper: write a timestamped log line ─────────────────────────────────────
def log(msg, level="INFO"):
    ts   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [{level}]  {msg}"
    print(line, flush=True)   # show in terminal as it runs
    LOG.append(line)          # also store for the audit log file at the end


# ── Helper: run a quality check and record pass/fail ─────────────────────────
def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    lvl    = "INFO" if condition else "ERROR"
    log(f"QA | {status} | {name}  {detail}", level=lvl)
    if not condition:
        ISSUES.append(name)   # collect failures so we can report them at the end


log("=" * 68)
log("PHASE 1 — THE PERFECT MERGE  (Steps A–C + Feature Engineering)")
log("=" * 68)


# =============================================================================
# LOAD THE THREE SOURCE FILES
# =============================================================================
# We load all three at once before doing anything else.
# sep=";"       — these files use semicolons, not commas, to separate columns
# encoding=ENC  — handles the BOM header byte present in all three files
# low_memory=False — prevents pandas from guessing column types mid-file
# =============================================================================
log("Loading tables …")

# Load all A.OPERACIONES parts — glob covers both naming conventions:
#   A.OPERACIONES__MIT_y_MOTO_N.csv  (original numbered files, Mar 2025 - Feb 2026)
#   OPERACIONES__MIT_y_MOTO_Marzo2026.csv  (new monthly file, Mar 2026, no A. prefix)
# Enero/Febrero monthly files are skipped — they overlap with the numbered files.
ops_parts = sorted(
    list(DATA_DIR.glob("A.OPERACIONES__MIT_y_MOTO_*.csv")) +
    list(DATA_DIR.glob("OPERACIONES__MIT_y_MOTO_Marzo2026.csv"))
)
if not ops_parts:
    raise FileNotFoundError(f"No A.OPERACIONES files found in {DATA_DIR}")
ops = pd.concat(
    [pd.read_csv(p, sep=SEP, encoding=ENC, low_memory=False) for p in ops_parts],
    ignore_index=True
)
ops.drop(columns=["rn"], errors="ignore", inplace=True)
log(f"Transactions: {len(ops_parts)} file(s) → {len(ops):,} rows")

# Load denied tables — same dual-pattern approach, Marzo2026 only for monthly files
DENY_COLS = ["OPD_ID", "FUC", "FECHA", "PAIS_EMISOR", "BANCO_EMISOR",
             "IMPORTE_EURO", "PAN", "IND_MIT", "IND_MOTO"]
deny_parts = sorted(
    list(DATA_DIR.glob("B.OPERACIONES_DENEGADAS_MIT_y_MOTO_*.csv")) +
    list(DATA_DIR.glob("OPERACIONES_DENEGADAS_MIT_y_MOTO_Marzo2026.csv"))
)
if not deny_parts:
    raise FileNotFoundError(f"No B.OPERACIONES_DENEGADAS files found in {DATA_DIR}")
deny = pd.concat(
    [pd.read_csv(p, sep=SEP, encoding=ENC, low_memory=False, usecols=DENY_COLS) for p in deny_parts],
    ignore_index=True
)
log(f"Denial table: {len(deny_parts)} file(s) → {len(deny):,} rows")

# Use the larger merchant file (C.INFORMACION_COMERCIOS_new.csv has more merchants)
merch_path = DATA_DIR / "C.INFORMACION_COMERCIOS_new.csv"
if not merch_path.exists():
    merch_path = DATA_DIR / "C.INFORMACION_COMERCIOS.csv"
merch = pd.read_csv(merch_path, sep=SEP, encoding=ENC, low_memory=False)
log(f"Merchants: {len(merch):,} rows from {merch_path.name}")

# Save the original row count and fraud rate now, before any transformations.
# We'll use these at the end to confirm the merge didn't accidentally change them.
RAW_ROWS       = len(ops)
RAW_FRAUD_RATE = ops["IND_FRAUDE"].mean()
log(f"ops={RAW_ROWS:,}  deny={len(deny):,}  merch={len(merch):,}  fraud_rate={RAW_FRAUD_RATE*100:.4f}%")


# =============================================================================
# DISCOVERY FIX 1: FUC (MERCHANT ID) NORMALISATION
#
# Problem found during the Phase 1.2 audit:
#   The FUC column loads as an integer, which silently drops leading zeros.
#   e.g. merchant "034805432" becomes 34805432 — a completely different string.
#   This caused ~350,000 denial rows and ~62,000 approved rows to fail to match.
#
# Fix:
#   Convert to string, strip whitespace, then zero-pad to the longest value's
#   length (9 digits). We apply this to all three tables before any join.
# =============================================================================
def norm_fuc(s):
    s2 = s.astype(str).str.strip()          # cast to string, remove spaces
    return s2.str.zfill(s2.str.len().max()) # pad with leading zeros to max length

ops["FUC_NORM"]   = norm_fuc(ops["FUC"])
deny["FUC_NORM"]  = norm_fuc(deny["FUC"])
merch["FUC_NORM"] = norm_fuc(merch["FUC"])


# ── Parse date columns into proper datetime objects ───────────────────────────
# The FECHA columns arrive as strings like "2025-07-30 00:00:00.000".
# errors="coerce" turns any unparseable value into NaT (blank date) rather than crashing.
ops["FECHA_DT"]        = pd.to_datetime(ops["FECHA"],                 errors="coerce")
deny["FECHA_DT"]       = pd.to_datetime(deny["FECHA"],                errors="coerce")
merch["FECHA_ALTA_DT"] = pd.to_datetime(merch["FECHA_CONTABLE_ALTA"], errors="coerce")


# =============================================================================
# STEP A — DENIAL AGGREGATION
#
# WHY:
#   The denial table (OPERACIONES_DENEGADAS) has no fraud label and no direct
#   link to individual approved transactions. We cannot join it row-by-row —
#   that would create a many-to-many relationship and multiply our rows.
#
# WHAT WE DO INSTEAD:
#   Collapse all 752,371 denial rows into one summary row per merchant (FUC).
#   The result is a small table of 3,327 merchant-level denial statistics.
#   This gets joined in Step C after the main merge is done.
#
# COLUMNS PRODUCED:
#   merchant_denial_count      — total denials ever recorded for this merchant
#   merchant_denial_amt_mean   — average euro amount of denied transactions
#   merchant_denial_amt_max    — largest single denial amount
#   merchant_has_denials       — simple flag: 1 if merchant had any denials
#   merchant_denial_mit_ratio  — what fraction of denials were MIT channel
#   merchant_denial_moto_ratio — what fraction of denials were MOTO channel
# =============================================================================
log(""); log("STEP A — Temporal Denial Aggregation (leakage-safe)")
# Fix: denial features are now computed per-transaction using only denials
# with FECHA_DT < transaction FECHA_DT.  The previous static groupby used
# the full denial table (Jan 2025 – Mar 2026), so a March 2025 transaction
# incorrectly saw November 2025 denial counts (temporal leakage).
# merge_asof performs a sorted range join in O(n log m) — efficient at scale.

# ── Merchant-level temporal denial features ───────────────────────────────────
deny_m = deny.sort_values(["FUC_NORM", "FECHA_DT"]).copy()
deny_m["_cnt"]  = deny_m.groupby("FUC_NORM").cumcount() + 1
deny_m["_sum"]  = deny_m.groupby("FUC_NORM")["IMPORTE_EURO"].cumsum()
deny_m["_max"]  = deny_m.groupby("FUC_NORM")["IMPORTE_EURO"].cummax()
deny_m["_mit"]  = deny_m.groupby("FUC_NORM")["IND_MIT"].cumsum()
deny_m["_moto"] = deny_m.groupby("FUC_NORM")["IND_MOTO"].cumsum()
deny_m = deny_m.drop_duplicates(["FUC_NORM", "FECHA_DT"], keep="last")[
    ["FUC_NORM", "FECHA_DT", "_cnt", "_sum", "_max", "_mit", "_moto"]]

# merge_asof requires the on-column (FECHA_DT) to be globally sorted —
# sort by FECHA_DT only for the join; cumulative stats were computed with
# the [group, date] sort above and are already in deny_m.
ops_m = ops[["FUC_NORM", "FECHA_DT"]].copy()
ops_m["_oi"] = np.arange(len(ops), dtype=np.int64)
merch_j = pd.merge_asof(
    ops_m.sort_values("FECHA_DT"),
    deny_m.sort_values("FECHA_DT"),
    on="FECHA_DT", by="FUC_NORM", direction="backward",
    allow_exact_matches=False          # exclude same-day denials (all timestamps = midnight)
).sort_values("_oi").reset_index(drop=True)

# ── Card-level temporal denial features ──────────────────────────────────────
deny_p = deny.sort_values(["PAN", "FECHA_DT"]).copy()
deny_p["_cnt"]   = deny_p.groupby("PAN").cumcount() + 1
deny_p["_sum"]   = deny_p.groupby("PAN")["IMPORTE_EURO"].cumsum()
deny_p["_first"] = (deny_p.groupby(["PAN", "FUC_NORM"]).cumcount() == 0).astype("int8")
deny_p["_uniq"]  = deny_p.groupby("PAN")["_first"].cumsum()
deny_p = deny_p.drop_duplicates(["PAN", "FECHA_DT"], keep="last")[
    ["PAN", "FECHA_DT", "_cnt", "_sum", "_uniq"]].copy()
deny_p["_deny_dt"] = deny_p["FECHA_DT"]   # preserve denial date for recency feature

ops_p = ops[["PAN", "FECHA_DT"]].copy()
ops_p["_oi"] = np.arange(len(ops), dtype=np.int64)
pan_j = pd.merge_asof(
    ops_p.sort_values("FECHA_DT"),
    deny_p.sort_values("FECHA_DT"),
    on="FECHA_DT", by="PAN", direction="backward",
    allow_exact_matches=False          # exclude same-day denials (all timestamps = midnight)
).sort_values("_oi").reset_index(drop=True)

# ── Assign lifetime temporal denial features ──────────────────────────────────
ops["merchant_denial_count"]     = merch_j["_cnt"].fillna(0).astype("int32")
ops["merchant_denial_amt_mean"]  = (merch_j["_sum"] / merch_j["_cnt"]).fillna(0).astype("float32")
ops["merchant_denial_amt_max"]   = merch_j["_max"].fillna(0).astype("float32")
ops["merchant_has_denials"]      = (merch_j["_cnt"].fillna(0) > 0).astype("int8")
ops["merchant_denial_mit_ratio"] = (merch_j["_mit"] / merch_j["_cnt"]).fillna(0).astype("float32")
ops["merchant_denial_moto_ratio"]= (merch_j["_moto"] / merch_j["_cnt"]).fillna(0).astype("float32")
ops["pan_has_denial"]            = (pan_j["_cnt"].fillna(0) > 0).astype("int8")
ops["pan_denial_count"]          = pan_j["_cnt"].fillna(0).astype("int32")
ops["pan_denial_amt_mean"]       = (pan_j["_sum"] / pan_j["_cnt"]).fillna(0).astype("float32")
ops["pan_denial_unique_merch"]   = pan_j["_uniq"].fillna(0).astype("int32")

# Days since last denial — how recent was the most recent denial for this card?
# Low value = denial very recent → high fraud risk.
# Cards with no prior denial get sentinel 999 (no denial history).
ops["pan_days_since_last_denial"] = (
    ops["FECHA_DT"] - pd.to_datetime(pan_j["_deny_dt"])
).dt.days.fillna(999).astype("float32")

# ── Time-windowed denial features (7d and 30d) ────────────────────────────────
# A card denied 3 times last week is a much stronger signal than one denied
# 3 times over the past year.  We compute windowed counts by joining at
# T-7d and T-30d and subtracting from the cumulative count at T.
ops_p_base = ops[["PAN", "FECHA_DT"]].copy()
ops_p_base["_oi"] = np.arange(len(ops), dtype=np.int64)
ops_m_base = ops[["FUC_NORM", "FECHA_DT"]].copy()
ops_m_base["_oi"] = np.arange(len(ops), dtype=np.int64)

for window_name, days in [("7d", 7), ("30d", 30)]:
    td = pd.Timedelta(days=days)

    # Card-level window
    ops_pw = ops_p_base.copy()
    ops_pw["FECHA_DT"] = ops_pw["FECHA_DT"] - td
    pan_jw = pd.merge_asof(
        ops_pw.sort_values("FECHA_DT"),
        deny_p[["PAN", "FECHA_DT", "_cnt"]].sort_values("FECHA_DT"),
        on="FECHA_DT", by="PAN", direction="backward",
        allow_exact_matches=False
    ).sort_values("_oi").reset_index(drop=True)
    ops[f"pan_denial_count_{window_name}"] = (
        ops["pan_denial_count"].values - pan_jw["_cnt"].fillna(0).values
    ).clip(0).astype("int32")

    # Merchant-level window (30d only — 7d merchant window is very sparse)
    if window_name == "30d":
        ops_mw = ops_m_base.copy()
        ops_mw["FECHA_DT"] = ops_mw["FECHA_DT"] - td
        merch_jw = pd.merge_asof(
            ops_mw.sort_values("FECHA_DT"),
            deny_m[["FUC_NORM", "FECHA_DT", "_cnt"]].sort_values("FECHA_DT"),
            on="FECHA_DT", by="FUC_NORM", direction="backward",
            allow_exact_matches=False
        ).sort_values("_oi").reset_index(drop=True)
        ops["merchant_denial_count_30d"] = (
            ops["merchant_denial_count"].values - merch_jw["_cnt"].fillna(0).values
        ).clip(0).astype("int32")

    del pan_jw
    gc.collect()

del ops_p_base, ops_m_base
log(f"Windowed card denials (7d):  max={ops['pan_denial_count_7d'].max()}")
log(f"Windowed card denials (30d): max={ops['pan_denial_count_30d'].max()}")
log(f"Windowed merch denials (30d):max={ops['merchant_denial_count_30d'].max()}")

log(f"Temporal merchant denials: {(ops['merchant_has_denials']>0).sum():,} txns at merchants with prior denials")
log(f"Temporal card denials:     {(ops['pan_has_denial']>0).sum():,} txns by cards with prior denials")

del deny_m, deny_p, ops_m, ops_p, merch_j, pan_j
del deny; gc.collect()


# =============================================================================
# STEP B — MERCHANT MASTER LEFT JOIN
#
# WHY LEFT JOIN (not INNER JOIN):
#   An INNER join would silently drop any transaction whose merchant doesn't
#   appear in the merchant table. We confirmed 9 such transactions exist.
#   Dropping them would bias the fraud rate calculation downward.
#   A LEFT join keeps ALL transactions and fills missing merchant fields with
#   null, which we then replace with safe sentinel values (see below).
#
# NULL-FILL STRATEGY (for the 9 unmatched transactions):
#   SEGMENTO / SECTOR / LOCALIDAD  → "Unknown"  (category placeholder)
#   SCORE_RIESGO                   → median of all matched merchants (20.40)
#   DOMEX                          → -1  (sentinel: means "data unavailable")
#   merchant_age_days              → -1  (sentinel: not zero age, just unknown)
#   IS_MERCHANT_UNKNOWN            →  1  (flag so the model knows data is missing)
# =============================================================================
log(""); log("STEP B — Merchant Master LEFT JOIN")

# Only bring in the columns we actually need from the merchant table
merch_cols = ["FUC_NORM", "NOMBRE_COMERCIO", "NIF", "SEGMENTO", "SECTOR",
              "DOMEX", "FECHA_ALTA_DT", "SCORE_RIESGO", "LOCALIDAD"]

df = ops.merge(merch[merch_cols], on="FUC_NORM", how="left")

# Free memory — raw tables no longer needed
# (denial features were pre-computed in STEP A and are already in ops)
del ops, merch; gc.collect()

# Immediately verify the join didn't add or drop rows
check("Step B: Row count unchanged",
      len(df) == RAW_ROWS, f"(expected={RAW_ROWS:,}, actual={len(df):,})")

# Identify which rows had no match in the merchant table
unmatched_mask  = df["SEGMENTO"].isnull()  # any merchant column works as a proxy
n_unmatched     = unmatched_mask.sum()

# Calculate the median risk score BEFORE filling nulls, so we use real data
median_risk = df["SCORE_RIESGO"].median()

# Apply null-fill strategy
df["SEGMENTO"]    = df["SEGMENTO"].fillna("Unknown")
df["SECTOR"]      = df["SECTOR"].fillna("Unknown")
df["LOCALIDAD"]   = df["LOCALIDAD"].fillna("Unknown")
df["SCORE_RIESGO"]= df["SCORE_RIESGO"].fillna(median_risk)
df["DOMEX"]       = df["DOMEX"].fillna(-1)

# Binary flag: 1 = this transaction's merchant was not in the merchant table
df["IS_MERCHANT_UNKNOWN"] = unmatched_mask.astype("int8")

# How long has the merchant been active at the time of this transaction?
# (transaction date) minus (merchant registration date) = age in days
# If registration date is missing, use -1 as a sentinel (not zero)
df["merchant_age_days"] = (
    (df["FECHA_DT"] - df["FECHA_ALTA_DT"]).dt.days
    .where(df["FECHA_ALTA_DT"].notna(), other=-1)
    .fillna(-1)
    .astype(int)
)

log(f"Null-fill done. Unmatched={n_unmatched:,}  median_risk_fill={median_risk:.2f}")


# =============================================================================
# STEP C-1 — TEMPORAL MERCHANT AGGREGATES  (LEAKAGE-SAFE)
#
# WHAT IS DATA LEAKAGE?
#   If we compute "this merchant's fraud rate" using ALL transactions including
#   the one we're trying to predict, the model indirectly sees its own answer.
#   Example: a fraudulent transaction makes the merchant's fraud rate go up,
#   and the model learns "high fraud rate = fraud" — but that rate already
#   included this transaction's fraud label. This inflates test scores and
#   produces models that fail in production.
#
# HOW WE FIX IT — the "cumsum minus self" trick:
#   1. Sort all transactions by [merchant, date]
#   2. For each row, the cumulative sum UP TO AND INCLUDING the current row
#      minus the current row's value = the sum of ALL PRIOR rows
#   This gives every transaction a view of only its own historical record,
#   with nothing from the future and nothing from itself.
#
# COLUMNS PRODUCED (all end in _hist to signal they are historical):
#   merchant_tx_count_hist    — how many prior transactions for this merchant
#   merchant_avg_amt_hist     — average amount of prior transactions
#   merchant_std_amt_hist     — standard deviation of prior amounts
#   merchant_fraud_rate_hist  — fraction of prior transactions that were fraud
#   merchant_mit_ratio_hist   — fraction of prior transactions that were MIT
#   merchant_moto_ratio_hist  — fraction of prior transactions that were MOTO
#   merchant_amount_cv_hist   — coefficient of variation (std/mean) of amounts
#   amount_zscore             — how unusual is this transaction's amount
#                               relative to this merchant's history?
# =============================================================================
log(""); log("STEP C-1 — Temporal merchant aggregates (leakage-safe)")

# CRITICAL: must sort by merchant then date before any cumulative calculation
df.sort_values(["FUC_NORM", "FECHA_DT"], inplace=True)
df.reset_index(drop=True, inplace=True)

# cumcount() gives 0 for the first transaction of a merchant, 1 for second, etc.
# This IS the count of prior transactions (before the current one)
df["merchant_tx_count_hist"] = df.groupby("FUC_NORM").cumcount()

# cumsum() - current_value = sum of all PRIOR values (the leakage-safe trick)
cs_amt   = df.groupby("FUC_NORM")["IMPORTE_EURO"].cumsum() - df["IMPORTE_EURO"]
cs_sq    = df.groupby("FUC_NORM")["IMPORTE_EURO"].transform(lambda x: (x**2).cumsum()) - df["IMPORTE_EURO"]**2
cs_fraud = df.groupby("FUC_NORM")["IND_FRAUDE"].cumsum()   - df["IND_FRAUDE"]
cs_mit   = df.groupby("FUC_NORM")["IND_MIT"].cumsum()      - df["IND_MIT"]
cs_moto  = df.groupby("FUC_NORM")["IND_MOTO"].cumsum()     - df["IND_MOTO"]

# Replace 0 with NaN for division — avoids dividing by zero on first transactions
# (first transaction has no history, so all _hist features will be 0 via fillna)
n_hist = df["merchant_tx_count_hist"].replace(0, np.nan)

df["merchant_avg_amt_hist"]    = (cs_amt   / n_hist).fillna(0)
df["merchant_fraud_rate_hist"] = (cs_fraud / n_hist).fillna(0)
df["merchant_mit_ratio_hist"]  = (cs_mit   / n_hist).fillna(0)
df["merchant_moto_ratio_hist"] = (cs_moto  / n_hist).fillna(0)

# Standard deviation via the variance formula: Var(X) = E[X²] - E[X]²
# clip(lower=0) prevents tiny floating-point negatives from causing sqrt errors
e_sq = (cs_sq  / n_hist).fillna(0)
e_x  = df["merchant_avg_amt_hist"]
var  = (e_sq - e_x**2).clip(lower=0)
df["merchant_std_amt_hist"] = np.sqrt(var)

# Coefficient of variation = std / mean  (measures relative spread of amounts)
df["merchant_amount_cv_hist"] = (
    df["merchant_std_amt_hist"] / df["merchant_avg_amt_hist"].replace(0, np.nan)
).fillna(0)

# Amount z-score: how many standard deviations is this transaction from the
# merchant's historical average? 0 for the first transaction (no history yet)
df["amount_zscore"] = (
    (df["IMPORTE_EURO"] - df["merchant_avg_amt_hist"])
    / df["merchant_std_amt_hist"].replace(0, np.nan)
).fillna(0)

# Free intermediate calculation columns from memory
del cs_amt, cs_sq, cs_fraud, cs_mit, cs_moto, n_hist, e_sq, e_x, var
gc.collect()
log("Temporal merchant aggregates complete.")


# =============================================================================
# STEP C-2 — PAN VELOCITY FEATURES  (LEAKAGE-SAFE, TIME-WINDOWED)
#
# WHY:
#   Card velocity (how frequently a card is being used) is one of the strongest
#   signals of card testing and rapid sequential fraud.
#   A card used 50 times in 24 hours is suspicious; once a month is not.
#
# LEAKAGE ISSUE WITH A GLOBAL COUNT:
#   "Total transactions on this card across the whole dataset" is future-leaking
#   for any early transaction — it would include transactions from the future.
#
# HOW WE FIX IT:
#   For each transaction, we count only prior transactions on the same card
#   within a backward-looking time window (1 day, 7 days, 30 days).
#
# TECHNICAL METHOD:
#   Sort by [card, date]. Convert dates to nanoseconds (integers).
#   For each card group, use binary search (searchsorted) to find how many
#   prior transactions fall within the window. This is O(n log n) — fast enough
#   for 1.75M rows without any Python loops over individual transactions.
#
# COLUMNS PRODUCED:
#   pan_tx_count_hist  — total prior transactions on this card (all time)
#   pan_tx_count_1d    — prior transactions on this card in the last 1 day
#   pan_tx_count_7d    — prior transactions on this card in the last 7 days
#   pan_tx_count_30d   — prior transactions on this card in the last 30 days
# =============================================================================
log(""); log("STEP C-2 — PAN velocity features")

# Sort by card then date for the cumcount and searchsorted to work correctly
df.sort_values(["PAN", "FECHA_DT"], inplace=True)
df.reset_index(drop=True, inplace=True)

# Total prior transactions on this card (same cumcount trick as above)
df["pan_tx_count_hist"] = df.groupby("PAN").cumcount()

# Days since this card's last transaction — dormant cards suddenly reactivated
# are a strong fraud signal (high value). Rapid successive use is also suspicious
# (low value). First transaction per card gets sentinel 999.
_prev_date = df.groupby("PAN")["FECHA_DT"].shift(1)
df["pan_days_since_last_tx"] = (df["FECHA_DT"] - _prev_date).dt.days.fillna(999).astype("float32")
del _prev_date

# Convert all dates to nanoseconds (int64) once — much faster for comparisons
ts_ns = df["FECHA_DT"].values.astype(np.int64)

for label, days in [("1d", 1), ("7d", 7), ("30d", 30)]:
    win_ns = int(pd.Timedelta(days=days).total_seconds() * 1e9)  # window size in nanoseconds
    col    = f"pan_tx_count_{label}"
    result = np.zeros(len(df), dtype=np.int32)

    # Process one card at a time — within each group, use vectorised binary search
    for _, grp in df.groupby("PAN", sort=False):
        idx = grp.index.values   # row positions of this card's transactions
        t   = ts_ns[idx]         # timestamps for this card (already sorted)

        # For each row i, find the leftmost row whose timestamp >= (t[i] - window)
        # That's the start of the window. Everything from that index to i-1 is "in window".
        lo = np.searchsorted(t, t - win_ns, side='left')

        # row number within group (0, 1, 2...) minus the window start = count in window
        # This automatically excludes the current row (rn[i] = i, not i+1)
        rn = np.arange(len(t))
        result[idx] = rn - lo

    df[col] = result
    log(f"  {col} complete.")

gc.collect()
log("PAN velocity complete.")


# =============================================================================
# STEP C-2b — CARD-LEVEL BEHAVIOURAL DRIFT FEATURES  (LEAKAGE-SAFE)
#
# The existing PAN features only count transactions (velocity).
# These features capture *what is unusual for this card*:
#   pan_avg_amt_hist    — card's historical average amount
#   pan_std_amt_hist    — card's historical std of amounts
#   pan_amount_zscore   — how unusual is this amount for THIS card
#                         (complements amount_zscore which is merchant-relative)
#   pan_new_merchant    — 1 if this card has never transacted at this merchant before
#   pan_new_currency    — 1 if this card has never transacted in this currency before
#
# All use the "cumsum minus self" trick — no future information used.
# =============================================================================
log(""); log("STEP C-2b — Card-level behavioural drift features")

# df is already sorted by [PAN, FECHA_DT] from Step C-2 — no re-sort needed
cs_pan_amt  = df.groupby("PAN")["IMPORTE_EURO"].cumsum() - df["IMPORTE_EURO"]
cs_pan_sq   = df.groupby("PAN")["IMPORTE_EURO"].transform(lambda x: (x**2).cumsum()) - df["IMPORTE_EURO"]**2
n_pan       = df["pan_tx_count_hist"].replace(0, np.nan)

pan_avg     = (cs_pan_amt / n_pan).fillna(0)
pan_esq     = (cs_pan_sq  / n_pan).fillna(0)
pan_var     = (pan_esq - pan_avg**2).clip(lower=0)
df["pan_avg_amt_hist"] = pan_avg
df["pan_std_amt_hist"] = np.sqrt(pan_var)
df["pan_amount_zscore"] = (
    (df["IMPORTE_EURO"] - pan_avg) / df["pan_std_amt_hist"].replace(0, np.nan)
).fillna(0)

# First time this card appears at this merchant (prior transactions = 0)
df["pan_new_merchant"] = (
    df.groupby(["PAN", "FUC_NORM"]).cumcount() == 0
).astype("int8")

# First time this card is used with this currency
df["pan_new_currency"] = (
    df.groupby(["PAN", "DIVISA"]).cumcount() == 0
).astype("int8")

del cs_pan_amt, cs_pan_sq, n_pan, pan_avg, pan_esq, pan_var
gc.collect()
# Card-level drift features done
log("Card-level drift features complete.")


# =============================================================================
# STEP C-2c — GRAPH-DERIVED FEATURES (LEAKAGE-SAFE)
#
# Add simple graph/relational statistics derived from the merchant<->PAN
# bipartite structure. All features are computed in a leakage-safe way using
# cumulative-count tricks on merchant/date and pan/date orderings.
# Columns added:
#   - merchant_unique_pan_count_hist : number of distinct PANs that transacted
#       at this merchant prior to the current transaction (merchant degree)
#   - pan_unique_merchant_count_hist  : number of distinct merchants this PAN
#       has used prior to the current transaction (card degree)
#   - merchant_unique_pan_rate_hist   : unique_pan_count_hist / merchant_tx_count_hist
#
# These are lightweight graph proxies that often capture network-level risk.
# =============================================================================
log(""); log("STEP C-2c — Graph-derived features (merchant<->PAN bipartite)")

# Merchant-side unique PANs historically (leakage-safe): compute on a
# merchant-ordered view then align back to the main dataframe by index.
tmp = df.sort_values(["FUC_NORM", "FECHA_DT"]).copy()
tmp["_pan_first_at_merchant"] = (tmp.groupby(["FUC_NORM", "PAN"]).cumcount() == 0).astype("int8")
tmp["_merchant_unique_pan_cum_incl"] = tmp.groupby("FUC_NORM")["_pan_first_at_merchant"].cumsum()
tmp["merchant_unique_pan_count_hist"] = (tmp["_merchant_unique_pan_cum_incl"] - tmp["_pan_first_at_merchant"]).astype("int32")
df.loc[tmp.index, "merchant_unique_pan_count_hist"] = tmp["merchant_unique_pan_count_hist"].astype("int32")

# PAN-side unique merchants historically (leakage-safe): compute on a
# PAN-ordered view then align back to the main dataframe by index.
tmp2 = df.sort_values(["PAN", "FECHA_DT"]).copy()
tmp2["_merchant_first_for_pan"] = (tmp2.groupby(["PAN", "FUC_NORM"]).cumcount() == 0).astype("int8")
tmp2["_pan_unique_merchant_cum_incl"] = tmp2.groupby("PAN")["_merchant_first_for_pan"].cumsum()
tmp2["pan_unique_merchant_count_hist"] = (tmp2["_pan_unique_merchant_cum_incl"] - tmp2["_merchant_first_for_pan"]).astype("int32")
df.loc[tmp2.index, "pan_unique_merchant_count_hist"] = tmp2["pan_unique_merchant_count_hist"].astype("int32")

# Rate: unique PANs per historical merchant txn (robust division)
df["merchant_unique_pan_rate_hist"] = (
    df["merchant_unique_pan_count_hist"] / df["merchant_tx_count_hist"].replace(0, np.nan)
).fillna(0)

# cleanup
del tmp, tmp2
gc.collect()
log("Graph-derived features complete: added merchant_unique_pan_count_hist, pan_unique_merchant_count_hist, merchant_unique_pan_rate_hist")


# =============================================================================
# STEP C-3 — RE-SORT TO CHRONOLOGICAL ORDER
#
# Denial features were computed temporally in STEP A and are already in df
# (inherited from ops via the STEP B merge). No additional join needed.
# =============================================================================
log(""); log("STEP C-3 — Re-sort to chronological order")

df.sort_values("FECHA_DT", inplace=True)
df.reset_index(drop=True, inplace=True)

check("Step C: Row count unchanged",
      len(df) == RAW_ROWS, f"(expected={RAW_ROWS:,}, actual={len(df):,})")
log(f"Shape after C-3: {df.shape}")
gc.collect()


# =============================================================================
# FEATURE ENGINEERING — TRANSACTION-LEVEL FEATURES
#
# These are simple features derived directly from each transaction's own fields.
# No aggregation, no history needed — so no leakage risk.
# =============================================================================
log(""); log("FEATURE ENGINEERING")

# ── Amount features ───────────────────────────────────────────────────────────
# Absolute value of amount (handles negative/reversal transactions cleanly)
df["amount_eur_abs"] = df["IMPORTE_EURO"].abs()

# Flag: is this a refund or reversal? (negative amounts can mask fraud)
df["is_negative_amount"] = (df["IMPORTE_EURO"] < 0).astype("int8")

# Flag: does the EUR amount differ from the original currency amount?
# A mismatch can indicate FX-rate probing, a known fraud technique
df["has_fx_discrepancy"] = (
    df["IMPORTE_EURO"].notna() & df["IMPORTE_ORIGINAL"].notna() &
    (df["IMPORTE_EURO"].abs() != df["IMPORTE_ORIGINAL"].abs())
).astype("int8")

# ── Channel flags ─────────────────────────────────────────────────────────────
# MIT = Merchant-Initiated Transaction (no cardholder present)
# MOTO = Mail Order / Telephone Order (card details given remotely)
# Both are "card not present" — historically higher fraud channels
df["is_mit"]  = df["IND_MIT"].astype("int8")
df["is_moto"] = df["IND_MOTO"].astype("int8")

# ── Temporal features ─────────────────────────────────────────────────────────
# Fraud clusters at off-hours and weekends when fraud teams are understaffed
df["tx_hour"]        = df["FECHA_DT"].dt.hour          # 0–23
df["tx_day_of_week"] = df["FECHA_DT"].dt.dayofweek     # 0=Monday, 6=Sunday
df["tx_month"]       = df["FECHA_DT"].dt.month         # 1–12
df["is_weekend"]     = (df["tx_day_of_week"] >= 5).astype("int8")  # Sat or Sun
df["is_night"]       = ((df["tx_hour"] >= 23) | (df["tx_hour"] < 6)).astype("int8")

# ── Geography features ────────────────────────────────────────────────────────
# Cards issued outside Spain (and especially outside the EEA) have higher fraud
# rates on card-not-present transactions processed by a Spanish acquirer
EEA = {
    "España","Francia","Alemania","Italia","Portugal","Países Bajos (los)","Bélgica",
    "Austria","Suecia","Dinamarca","Finlandia","Irlanda","Grecia","Polonia","Chequia",
    "Hungría","Rumania","Bulgaria","Eslovaquia","Eslovenia","Croacia","Lituania",
    "Letonia","Estonia","Chipre","Malta","Luxemburgo","Noruega","Islandia",
    "Liechtenstein","Suiza","Reino Unido (el)"
}
df["is_foreign_issuer"] = (df["PAIS_EMISOR"] != "España").astype("int8")
df["is_non_eea_issuer"] = (~df["PAIS_EMISOR"].isin(EEA)).astype("int8")

# ── Currency feature ──────────────────────────────────────────────────────────
# Non-Euro transactions add FX risk and are more common in cross-border fraud
df["is_non_euro"] = (df["DIVISA"] != "Euro").astype("int8")

# ── Card type ─────────────────────────────────────────────────────────────────
# Debit and credit cards have different fraud exposure profiles
df["is_debit"] = df["IND_DEBITO"].fillna(0).astype("int8")

# Card brand (VISA / MASTERCARD / other) — kept as categorical for OHE downstream
df["MARCA_TARJETA"] = df["MARCA_TARJETA"].astype(str).str.strip().str.upper().fillna("UNKNOWN")

# ── Amount rounding ───────────────────────────────────────────────────────────
# Round multiples of €10 are over-represented in card-testing fraud
# (attackers often use €10, €50, €100, €200 to probe card validity)
df["is_round_amount"] = (df["IMPORTE_EURO"].abs() % 10 == 0).astype("int8")

log("All features engineered.")


# =============================================================================
# STEP C-4 — ISOLATION FOREST ANOMALY SCORE
#
# WHY:
#   Isolation Forest detects transactions that are structurally isolated from
#   the majority — they require very few splits to separate in a random tree.
#   This captures anomalous patterns that hand-crafted features might miss
#   (unusual combinations of channel, amount, velocity, geography).
#   It is unsupervised (never sees IND_FRAUDE), so there is zero leakage.
#
# IMPLEMENTATION NOTES:
#   max_samples=256  — each tree is built from only 256 random rows regardless
#                      of dataset size, keeping memory and runtime negligible.
#   decision_function — continuous output (more negative = more anomalous).
#                      LightGBM learns how much weight to assign it.
# =============================================================================
log(""); log("STEP C-4 — Isolation Forest anomaly score")
from sklearn.ensemble import IsolationForest

IF_FEATURES = [
    "IMPORTE_EURO", "amount_eur_abs", "is_negative_amount", "has_fx_discrepancy",
    "is_mit", "is_moto", "tx_hour", "tx_day_of_week", "tx_month",
    "is_weekend", "is_night", "is_foreign_issuer", "is_non_eea_issuer", "is_non_euro",
    "pan_tx_count_hist", "pan_tx_count_1d", "pan_tx_count_7d", "pan_tx_count_30d",
    "SCORE_RIESGO", "DOMEX", "merchant_age_days",
    "merchant_tx_count_hist", "merchant_avg_amt_hist", "merchant_std_amt_hist",
    "merchant_fraud_rate_hist", "merchant_mit_ratio_hist", "merchant_moto_ratio_hist",
    "merchant_amount_cv_hist", "amount_zscore",
    "merchant_denial_count", "merchant_denial_amt_mean", "merchant_denial_amt_max",
    "pan_days_since_last_tx", "pan_days_since_last_denial",
]

# Fit IsolationForest on training rows only (first 70% by chronological order).
# df is sorted by FECHA_DT at this point — the 70% boundary matches the
# chronological split used in fraud_model_pipeline.py.
X_if     = df[IF_FEATURES].fillna(0).values
n_train  = int(len(df) * 0.70)
iso      = IsolationForest(n_estimators=100, max_samples=256, n_jobs=-1, random_state=42)
iso.fit(X_if[:n_train])                    # fit on training rows only — no val/test leakage
df["anomaly_score"] = iso.decision_function(X_if)   # score all rows with training-fitted model
log(f"Isolation Forest done.  anomaly_score range: "
    f"[{df['anomaly_score'].min():.4f}, {df['anomaly_score'].max():.4f}]")
del X_if; gc.collect()


# =============================================================================
# FINAL FEATURE MATRIX — select and order the columns we want to keep
#
# Three groups of columns exist in the final file:
#   AUDIT ONLY  — identifiers, kept for tracing but NOT fed into the model
#   TARGET      — IND_FRAUDE, the label we are trying to predict
#   MODEL INPUT — everything else (42 features)
# =============================================================================
FEATURE_COLS = [
    # ── Audit identifiers (do NOT include in model training) ──────────────────
    "OPE_ID",       # original transaction ID from source system (NOT unique — see notes)
    "FUC_NORM",     # normalised merchant ID
    "FECHA_DT",     # transaction date
    "PAN",          # masked card number — audit only, used as join key for graph features

    # ── Target label ──────────────────────────────────────────────────────────
    "IND_FRAUDE",   # 0 = legitimate, 1 = confirmed fraud

    # ── Amount features ───────────────────────────────────────────────────────
    "IMPORTE_EURO",         # raw transaction amount in euros
    "amount_eur_abs",       # absolute value (handles negative/reversals)
    "is_negative_amount",   # 1 if this is a refund/reversal
    "has_fx_discrepancy",   # 1 if EUR amount differs from original currency amount

    # ── Card type ─────────────────────────────────────────────────────────────
    "is_debit",        # 1 = debit card, 0 = credit
    "MARCA_TARJETA",   # VISA / MASTERCARD / other (OHE downstream)

    # ── Channel ───────────────────────────────────────────────────────────────
    "is_mit",    # 1 = merchant-initiated (no cardholder present)
    "is_moto",   # 1 = mail/telephone order

    # ── Temporal ──────────────────────────────────────────────────────────────
    "tx_hour",          # hour of day (0–23)
    "tx_day_of_week",   # day of week (0=Mon, 6=Sun)
    "tx_month",         # month (1–12)
    "is_weekend",       # 1 if Saturday or Sunday
    "is_night",         # 1 if between 11pm and 6am

    # ── Geography ─────────────────────────────────────────────────────────────
    "PAIS_EMISOR",       # issuing country (raw text)
    "is_foreign_issuer", # 1 if card was issued outside Spain
    "is_non_eea_issuer", # 1 if card was issued outside the EEA

    # ── Currency ──────────────────────────────────────────────────────────────
    "DIVISA",      # currency name (raw text)
    "is_non_euro",    # 1 if transaction was not in euros
    "is_round_amount",# 1 if amount is a multiple of €10 (card-testing signal)

    # ── PAN velocity (leakage-safe: backward-looking time windows) ────────────
    "pan_tx_count_hist",  # all prior transactions on this card
    "pan_tx_count_1d",    # prior transactions on this card in last 1 day
    "pan_tx_count_7d",    # prior transactions on this card in last 7 days
    "pan_tx_count_30d",   # prior transactions on this card in last 30 days

    # ── Merchant master (static, from INFORMACION_COMERCIOS) ─────────────────
    "SEGMENTO",             # merchant category (e.g. Restaurants, Supermarkets)
    "SECTOR",               # sub-sector label
    "SCORE_RIESGO",         # risk score pre-assigned by the acquirer (0–100)
    "DOMEX",                # 0=domestic merchant, 1=export, -1=unknown
    "LOCALIDAD",            # town/locality of the merchant
    "merchant_age_days",    # days since merchant account was registered
    "IS_MERCHANT_UNKNOWN",  # 1 if this merchant had no record in the dimension table

    # ── Merchant aggregates (leakage-safe: history only, current row excluded) ─
    "merchant_tx_count_hist",    # how many transactions this merchant had before this one
    "merchant_avg_amt_hist",     # average transaction amount for this merchant (historical)
    "merchant_std_amt_hist",     # standard deviation of amounts (historical)
    "merchant_fraud_rate_hist",  # fraction of prior transactions that were fraud
    "merchant_mit_ratio_hist",   # fraction of prior transactions that were MIT
    "merchant_moto_ratio_hist",  # fraction of prior transactions that were MOTO
    "merchant_amount_cv_hist",   # coefficient of variation of amounts (historical)
    "merchant_unique_pan_count_hist",  # # distinct PANs seen by this merchant (historical)
    "merchant_unique_pan_rate_hist",   # unique_pan_count_hist / merchant_tx_count_hist

    # ── Amount anomaly (leakage-safe, derived from historical merchant stats) ─
    "amount_zscore",      # how many std deviations this amount is from merchant history

    # ── Card-level behavioural drift (leakage-safe) ───────────────────────────
    "pan_avg_amt_hist",   # card's historical average amount
    "pan_std_amt_hist",   # card's historical std of amounts
    "pan_amount_zscore",  # how unusual this amount is for THIS card (card-relative)
    "pan_new_merchant",   # 1 = first time this card transacts at this merchant
    "pan_new_currency",   # 1 = first time this card transacts in this currency
    "pan_unique_merchant_count_hist",  # # distinct merchants this PAN used historically

    # ── Isolation Forest anomaly score (unsupervised, no leakage) ─────────────
    "anomaly_score",   # IF decision_function: more negative = more anomalous

    # ── Merchant denial features (from Step A aggregation) ───────────────────
    "merchant_has_denials",       # 1 if this merchant ever had a denied transaction
    "merchant_denial_count",      # total number of denials recorded for this merchant
    "merchant_denial_amt_mean",   # average euro amount of denied transactions
    "merchant_denial_amt_max",    # largest single denial amount
    "merchant_denial_mit_ratio",  # fraction of denials that were MIT channel
    "merchant_denial_moto_ratio", # fraction of denials that were MOTO channel

    # ── Card-level denial features (from Step A aggregation) ─────────────────
    "pan_has_denial",            # 1 if this card has ever been denied anywhere
    "pan_denial_count",          # total lifetime denials for this card
    "pan_denial_amt_mean",       # average denied amount for this card
    "pan_denial_unique_merch",   # distinct merchants that denied this card
    "pan_denial_count_7d",        # denials on this card in the last 7 days ← acceleration signal
    "pan_denial_count_30d",       # denials on this card in the last 30 days
    "merchant_denial_count_30d",  # denials at this merchant in the last 30 days

    # ── Card recency features (leakage-safe) ──────────────────────────────────
    "pan_days_since_last_tx",      # days since card's last approved transaction (999 if first)
    "pan_days_since_last_denial",  # days since card's last denial (999 if no prior denial)
]

# Select only the columns listed above (in the order listed above)
final = df[[c for c in FEATURE_COLS if c in df.columns]].copy()
log(f"Final matrix: {final.shape[0]:,} rows × {final.shape[1]} columns")


# =============================================================================
# SECTION 1.6 — MERGE QUALITY CHECKLIST
#
# Six automated checks that must all pass before we save the output.
# If any fail, the problem is logged and listed in ISSUES at the end.
#
# Gate 1: Did we lose or multiply any rows?
# Gate 2: Does the target label have any missing values?
# Gate 3: Did at least 95% of transactions match a merchant record?
# Gate 4: Are transaction IDs unique? (DISCOVERY: they are not — see below)
# Gate 5: Is the fraud rate the same as in the source file?
# Gate 6: Are the column data types what the model will expect?
# =============================================================================
log(""); log("=" * 68)
log("1.6  MERGE QUALITY CHECKLIST")
log("=" * 68)

# Gate 1 — row count must be exactly the same as the raw source
check("Gate 1: Row count preserved",
      len(final) == RAW_ROWS,
      f"(expected={RAW_ROWS:,}, actual={len(final):,})")

# Gate 2 — the fraud label must have zero missing values
null_target = final["IND_FRAUDE"].isnull().sum()
check("Gate 2: No null target labels",
      null_target == 0,
      f"(null IND_FRAUDE={null_target})")

# Gate 3 — what fraction of transactions successfully matched a merchant record?
cov_pct = (1 - final["IS_MERCHANT_UNKNOWN"].mean()) * 100
check("Gate 3: FUC coverage >= 95%",
      cov_pct >= 95, f"({cov_pct:.4f}%)")

# Gate 4 — are transaction IDs unique?
# ⚠️ DISCOVERY: OPE_ID is NOT unique in the source data.
#    345,749 rows share an OPE_ID with at least one other transaction.
#    It appears to be a cycling sequential counter, not a true primary key.
#    This gate will WARN (not fail) — we confirmed the merge did not add new
#    duplicates. A surrogate_id column was added elsewhere as the real row ID.
dup_ids = final["OPE_ID"].duplicated().sum()
check("Gate 4: No duplicate transaction IDs",
      dup_ids == 0, f"(duplicates={dup_ids:,})")

# Gate 5 — the fraud rate must not change during the merge process
# Any change would indicate rows were accidentally dropped or duplicated
merged_fr = final["IND_FRAUDE"].mean()
fr_delta  = abs(merged_fr - RAW_FRAUD_RATE)
check("Gate 5: Fraud rate within 0.001% of source",
      fr_delta < 0.00001,
      f"(source={RAW_FRAUD_RATE*100:.4f}%, merged={merged_fr*100:.4f}%, delta={fr_delta*100:.6f}%)")

# Gate 6 — column data types: amounts=float, dates=datetime, flags=int
amt_ok  = str(final["IMPORTE_EURO"].dtype).startswith("float")
date_ok = str(final["FECHA_DT"].dtype).startswith("datetime")
flag_ok = all(str(final[c].dtype) in ["int8","int16","int32","int64"]
              for c in ["is_mit","is_moto","is_weekend","is_night",
                        "is_negative_amount","merchant_has_denials","IS_MERCHANT_UNKNOWN"])
check("Gate 6a: IMPORTE_EURO is float",    amt_ok,  f"(dtype={final['IMPORTE_EURO'].dtype})")
check("Gate 6b: FECHA_DT is datetime",     date_ok, f"(dtype={final['FECHA_DT'].dtype})")
check("Gate 6c: Binary flag cols are int", flag_ok)


# =============================================================================
# SAVE OUTPUTS
# =============================================================================
log("")

# Save the final feature matrix — this is the file that goes into modelling
out_csv = OUT_FEAT / "merged_features_v2.csv"
final.to_csv(out_csv, index=False)
log(f"Saved: outputs/features/merged_features_v2.csv  ({final.shape[0]:,} rows × {final.shape[1]} cols)")

# Save the full timestamped audit log — every step and every gate result
log_path = OUT_FEAT / "merge_audit_log.txt"
with open(log_path, "w") as f:
    f.write("\n".join(LOG))
log(f"Saved: merge_audit_log.txt")


# ── Final summary printed to terminal ────────────────────────────────────────
print("\n=== GATE SUMMARY ===")
print(f"Issues: {ISSUES if ISSUES else 'NONE — all gates passed'}")

print(f"\n=== FEATURE NULL SUMMARY (non-zero only) ===")
ns = final.isnull().sum()
ns = ns[ns > 0]
print(ns.to_string() if len(ns) else "No nulls in feature matrix")

print(f"\n=== FINAL SHAPE ===  {final.shape}")
print(f"\n=== FRAUD RATE ===  source={RAW_FRAUD_RATE*100:.4f}%  merged={merged_fr*100:.4f}%")
print(f"\n=== DENIAL COVERAGE ===  See log above for merchant denial stats")
print("\nDONE.")
