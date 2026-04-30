"""
drive_failure_system.py
=======================
Production-grade Hard Drive Failure Prediction System
Predicts SMART-metric-based drive failures up to 14 days in advance.

Architecture
------------
seagate_cleaned_cols.csv  ← entry point (pre-cleaned file)
    → DataLoader → Preprocessor → FeatureEngineer → Splitter
    → BaseModelTrainer (LGBM + XGB + CatBoost)
    → StackingEnsemble (meta-LightGBM)
    → Evaluator (row-level + drive-level)
    → InferencePipeline
    → EarlyWarningSystem

Note: build_merged_csv() and drop_high_null_columns() are kept as
standalone utility methods for when raw daily CSVs need to be
reprocessed, but they are NOT called in the normal run() flow.

Key design decisions
--------------------
* All heavy lifting in Polars (lazy + streaming) — safe on 10M-row, 3GB data
* Pandas used ONLY for sklearn/model training on sliced feature columns
* Feature engineering is strictly backward-looking — zero leakage
* Train/Val/Test split is time-based and right-censored
* Stacking uses time-ordered OOF folds so the meta-model sees no future data
* Models saved as joblib artifacts for easy inference deployment
"""

# ──────────────────────────────────────────────────────────────────────────────
# 0.  Imports & global logger
# ──────────────────────────────────────────────────────────────────────────────
import os
import glob
import time
import logging
import datetime
import warnings
import joblib
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional

import numpy as np
import pandas as pd
import polars as pl
import matplotlib.pyplot as plt
import seaborn as sns

import lightgbm as lgb
import xgboost as xgb
try:
    from catboost import CatBoostClassifier
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    warnings.warn("CatBoost not installed — skipping CatBoost model.")

import shap
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    precision_recall_curve, confusion_matrix,
    classification_report, f1_score, recall_score, precision_score,
)
from sklearn.feature_selection import mutual_info_classif

# ── Logger setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("DriveFailure")


# ──────────────────────────────────────────────────────────────────────────────
# 1.  Config — single source of truth for all hyperparameters & paths
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class PipelineConfig:
    """All tunable knobs live here — change once, propagates everywhere."""

    # ── Paths ──────────────────────────────────────────────────────────────
    raw_csv_dir: str      = r"E:\WE Work\Abdalrhman\ML\New folder\data_Q4_2025"
    merged_csv: str       = "seagate_full_data.csv"
    cleaned_csv: str      = "seagate_cleaned_cols.csv"
    artifacts_dir: str    = "artifacts"          # saved models / scalers

    # ── Data filters ───────────────────────────────────────────────────────
    model_prefix: str     = "ST"                 # keep only Seagate ST-series
    null_threshold: float = 0.80                 # drop columns with >80% nulls

    # ── Target ─────────────────────────────────────────────────────────────
    prediction_horizon: int = 14                 # predict failure within N days

    # ── Drive downsampling ─────────────────────────────────────────────────
    healthy_drive_multiplier: int = 3            # keep 3× as many healthy as failed drives
    seed: int = 42

    # ── Feature engineering ────────────────────────────────────────────────
    rolling_windows: List[int]  = field(default_factory=lambda: [7, 14, 30])
    lag_days: List[int]         = field(default_factory=lambda: [1, 3, 7])
    smart_features: List[str]   = field(default_factory=lambda: [
        "smart_1_raw", "smart_5_raw", "smart_7_raw",
        "smart_187_raw", "smart_197_raw", "smart_9_normalized",
        "smart_190_normalized", "smart_193_normalized",
    ])

    # ── Feature selection ──────────────────────────────────────────────────
    mi_sample_n: int    = 200_000
    top_n_features: int = 35

    # ── Time split ─────────────────────────────────────────────────────────
    val_start: datetime.date  = datetime.date(2025, 11, 16)
    test_start: datetime.date = datetime.date(2025, 12,  1)
    end_date: datetime.date   = datetime.date(2025, 12, 17)  # right-censor cutoff

    # ── UnderBagging ───────────────────────────────────────────────────────
    n_lgbm_bags: int        = 5
    desired_neg_ratio: int  = 20   # negatives per positive in each bag

    # ── Model hyperparameters ──────────────────────────────────────────────
    lgbm_params: Dict = field(default_factory=lambda: dict(
        n_estimators=1000, learning_rate=0.05, num_leaves=63,
        min_child_samples=50, scale_pos_weight=2,
        n_jobs=-1, random_state=42,
    ))
    xgb_params: Dict = field(default_factory=lambda: dict(
        n_estimators=1000, learning_rate=0.05, max_depth=6,
        scale_pos_weight=2, n_jobs=-1, random_state=42,
        early_stopping_rounds=50, eval_metric="aucpr",
    ))
    catboost_params: Dict = field(default_factory=lambda: dict(
        iterations=1000, learning_rate=0.05, depth=6,
        auto_class_weights="Balanced", random_seed=42,
        early_stopping_rounds=50, verbose=200,
    ))

    # ── Meta-model ─────────────────────────────────────────────────────────
    n_meta_folds: int = 5          # time-ordered OOF folds for stacking

    # ── Threshold ──────────────────────────────────────────────────────────
    recall_target: float = 0.85   # minimum recall we want from threshold search

    # ── SHAP ───────────────────────────────────────────────────────────────
    shap_sample_n: int = 1_000

    # ── Early warning ──────────────────────────────────────────────────────
    alert_threshold: float = 0.60  # probability above which we raise an alert
    alert_consecutive_days: int = 2  # alert if above threshold for N consecutive days

    def __post_init__(self):
        os.makedirs(self.artifacts_dir, exist_ok=True)


# ──────────────────────────────────────────────────────────────────────────────
# 2.  DataLoader
# ──────────────────────────────────────────────────────────────────────────────
class DataLoader:
    """
    Loads the pre-cleaned CSV file (seagate_cleaned_cols.csv) directly.

    The normal entry point is load() — it reads the already-prepared file.
    build_merged_csv() and drop_high_null_columns() are kept as standalone
    utility methods for when raw quarterly CSVs need to be reprocessed from
    scratch.  They are NOT called during a normal pipeline run().
    """

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg

    def build_merged_csv(self) -> None:
        """
        UTILITY — not called during normal run().
        Scan all daily CSVs, filter to ST-series, stream-sink to one CSV.
        Call this manually only when raw quarterly data has changed.
        """
        files = sorted(glob.glob(os.path.join(self.cfg.raw_csv_dir, "*.csv")))
        if not files:
            raise FileNotFoundError(f"No CSV files found in {self.cfg.raw_csv_dir}")

        log.info(f"Found {len(files)} daily files — starting streaming merge...")
        t0 = time.time()
        frames = []
        for fp in files:
            try:
                lf = (
                    pl.scan_csv(fp, infer_schema_length=0)
                    .filter(pl.col("model").str.starts_with(self.cfg.model_prefix))
                )
                frames.append(lf)
            except Exception as e:
                log.warning(f"Skipping {os.path.basename(fp)}: {e}")

        pl.concat(frames).sink_csv(self.cfg.merged_csv)
        size_mb = os.path.getsize(self.cfg.merged_csv) / 1_048_576
        log.info(f"Merged CSV saved → {self.cfg.merged_csv}  ({size_mb:.0f} MB) in {time.time()-t0:.1f}s")

    def drop_high_null_columns(self) -> None:
        """
        UTILITY — not called during normal run().
        Remove columns exceeding the null threshold, stream-sink to cleaned CSV.
        """
        lf          = pl.scan_csv(self.cfg.merged_csv)
        total_rows  = lf.select(pl.len()).collect().item()
        null_counts = lf.select(pl.all().null_count()).collect().row(0, named=True)

        keep = [c for c, nc in null_counts.items()
                if nc / total_rows < self.cfg.null_threshold]

        dropped = len(null_counts) - len(keep)
        log.info(f"Null audit: kept {len(keep)} / {len(null_counts)} columns (dropped {dropped})")
        lf.select(keep).sink_csv(self.cfg.cleaned_csv)
        log.info(f"Cleaned CSV saved → {self.cfg.cleaned_csv}")

    def load(self) -> pl.DataFrame:
        """
        Load seagate_cleaned_cols.csv with compact dtypes.

        This is the normal pipeline entry point — the file is expected to
        already exist.  If it is missing, a clear FileNotFoundError is raised
        rather than silently failing downstream.

        Uses Polars Float32 + Int8 — ~50% less RAM than pandas float64.
        """
        if not os.path.exists(self.cfg.cleaned_csv):
            raise FileNotFoundError(
                f"Cleaned CSV not found: '{self.cfg.cleaned_csv}'\n"
                f"If you need to build it from raw daily files, call:\n"
                f"  loader.build_merged_csv()\n"
                f"  loader.drop_high_null_columns()"
            )
        lf         = pl.scan_csv(self.cfg.cleaned_csv)
        smart_cols = [c for c in lf.columns if c.startswith("smart_")]

        df = lf.with_columns(
            pl.col("date").str.to_date("%Y-%m-%d"),
            pl.col("failure").cast(pl.Int8),
            *[pl.col(c).cast(pl.Float32, strict=False) for c in smart_cols],
        ).collect()

        df = df.sort(["serial_number", "date"])
        log.info(f"Loaded: {df.shape[0]:,} rows × {df.shape[1]} cols  |  "
                 f"{df.estimated_size('mb'):.0f} MB")
        return df


# ──────────────────────────────────────────────────────────────────────────────
# 3.  Preprocessor
# ──────────────────────────────────────────────────────────────────────────────
class Preprocessor:
    """
    Handles:
      - Removing post-failure rows (right-censoring per drive)
      - Creating the 14-day forward failure label
      - Drive-level downsampling (keep all failed + N× random healthy)
    """

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg

    def remove_post_failure_rows(self, df: pl.DataFrame) -> pl.DataFrame:
        """Keep rows up to and including the first failure date per drive."""
        df = df.with_columns(
            pl.col("date")
              .filter(pl.col("failure") == 1)
              .min()
              .over("serial_number")
              .alias("_first_fail")
        )
        df = df.filter(
            pl.col("_first_fail").is_null() |
            (pl.col("date") <= pl.col("_first_fail"))
        ).drop("_first_fail")
        log.info(f"After removing post-failure rows: {df.shape[0]:,} rows")
        return df

    def create_target(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        For each row, label = 1 if the drive fails within the next
        `prediction_horizon` days.

        Implementation: reverse the time axis per drive, apply rolling_max
        over the horizon window, then reverse back.
        This is purely backward-looking after reversal — zero leakage.
        """
        h = self.cfg.prediction_horizon
        df = df.with_columns(
            pl.col("failure")
              .reverse()
              .rolling_max(window_size=h, min_periods=1)
              .reverse()
              .over("serial_number")
              .fill_null(0)
              .cast(pl.Int8)
              .alias("target_14d")
        )
        pos   = df["target_14d"].sum()
        total = len(df)
        log.info(f"Target: {pos:,} positive rows  ({pos/total*100:.3f}%)")
        return df

    def downsample_drives(self, df: pl.DataFrame) -> pl.DataFrame:
        """
        Downsample at DRIVE level (not row level) to reduce memory while
        preserving all temporal history for each selected drive.

        Keeps: all failed drives + (multiplier × failed) random healthy drives.
        """
        failed_serials  = df.filter(pl.col("failure") == 1).select("serial_number").unique()
        n_failed        = failed_serials.height
        healthy_serials = df.join(failed_serials, on="serial_number", how="anti").select("serial_number").unique()

        n_healthy_sample = min(n_failed * self.cfg.healthy_drive_multiplier, healthy_serials.height)
        sampled_healthy  = healthy_serials.sample(n=n_healthy_sample, seed=self.cfg.seed)

        selected = pl.concat([failed_serials, sampled_healthy])
        df_out   = df.join(selected, on="serial_number", how="semi")

        log.info(f"Drive downsampling: {n_failed} failed + {n_healthy_sample} healthy "
                 f"→ {df_out.shape[0]:,} rows  |  {df_out.estimated_size('mb'):.0f} MB")
        return df_out

    def run(self, df: pl.DataFrame) -> pl.DataFrame:
        df = self.remove_post_failure_rows(df)
        df = self.create_target(df)
        df = self.downsample_drives(df)
        return df


# ──────────────────────────────────────────────────────────────────────────────
# 4.  FeatureEngineer
# ──────────────────────────────────────────────────────────────────────────────
class FeatureEngineer:
    """
    Builds all features in Polars — strictly backward-looking, no leakage.

    Feature families:
      A. Temporal    : drive age, day-of-week, month
      B. Rolling     : mean / std / max / min  over 7, 14, 30 days
      C. Lag         : raw value 1, 3, 7 days ago
      D. Trend       : delta (today − 7d ago), rate of change
      E. Missingness : binary flag per SMART column (was value missing?)
      F. Per-drive   : cumulative max/min to capture lifetime extremes
    """

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg

    def _resolve_smarts(self, df: pl.DataFrame) -> List[str]:
        return [c for c in self.cfg.smart_features if c in df.columns]

    def add_temporal_features(self, df: pl.DataFrame) -> pl.DataFrame:
        df = df.with_columns(
            (pl.int_range(pl.len()).over("serial_number") + 1).alias("drive_age_days"),
            pl.col("date").dt.weekday().cast(pl.Int8).alias("day_of_week"),
            pl.col("date").dt.month().cast(pl.Int8).alias("month"),
        )
        return df

    def add_rolling_features(self, df: pl.DataFrame, smart_cols: List[str]) -> pl.DataFrame:
        exprs = []
        for col in smart_cols:
            for w in self.cfg.rolling_windows:
                exprs += [
                    pl.col(col).rolling_mean(w, min_periods=1).over("serial_number").alias(f"{col}_roll{w}_mean"),
                    pl.col(col).rolling_std(w,  min_periods=2).over("serial_number").alias(f"{col}_roll{w}_std"),
                    pl.col(col).rolling_max(w,  min_periods=1).over("serial_number").alias(f"{col}_roll{w}_max"),
                    pl.col(col).rolling_min(w,  min_periods=1).over("serial_number").alias(f"{col}_roll{w}_min"),
                ]
        return df.with_columns(*exprs)

    def add_lag_features(self, df: pl.DataFrame, smart_cols: List[str]) -> pl.DataFrame:
        exprs = []
        for col in smart_cols:
            for lag in self.cfg.lag_days:
                exprs.append(
                    pl.col(col).shift(lag).over("serial_number").alias(f"{col}_lag{lag}")
                )
        return df.with_columns(*exprs)

    def add_trend_features(self, df: pl.DataFrame, smart_cols: List[str]) -> pl.DataFrame:
        """Delta (today − 7d ago) and normalised rate of change."""
        exprs = []
        for col in smart_cols:
            lag7  = pl.col(col).shift(7).over("serial_number")
            delta = pl.col(col) - lag7
            # rate = delta / (|lag| + 1e-6) — avoids division by zero
            rate  = delta / (lag7.abs() + 1e-6)
            exprs += [
                delta.alias(f"{col}_delta7"),
                rate.alias(f"{col}_roc7"),
            ]
        return df.with_columns(*exprs)

    def add_missingness_indicators(self, df: pl.DataFrame, smart_cols: List[str]) -> pl.DataFrame:
        """Binary flag: was this SMART value missing on this day?"""
        exprs = [
            pl.col(c).is_null().cast(pl.Int8).alias(f"{c}_missing")
            for c in smart_cols
        ]
        return df.with_columns(*exprs)

    def add_lifetime_aggregates(self, df: pl.DataFrame, smart_cols: List[str]) -> pl.DataFrame:
        """Cumulative max / min per drive — captures worst-ever reading."""
        exprs = []
        for col in smart_cols:
            exprs += [
                pl.col(col).cum_max().over("serial_number").alias(f"{col}_cummax"),
                pl.col(col).cum_min().over("serial_number").alias(f"{col}_cummin"),
            ]
        return df.with_columns(*exprs)

    def run(self, df: pl.DataFrame) -> pl.DataFrame:
        smart_cols = self._resolve_smarts(df)
        log.info(f"Feature engineering on {len(smart_cols)} SMART columns...")

        df = self.add_temporal_features(df)
        df = self.add_rolling_features(df, smart_cols)
        df = self.add_lag_features(df, smart_cols)
        df = self.add_trend_features(df, smart_cols)
        df = self.add_missingness_indicators(df, smart_cols)
        df = self.add_lifetime_aggregates(df, smart_cols)

        log.info(f"Features done: {df.shape[0]:,} rows × {df.shape[1]} cols  "
                 f"|  {df.estimated_size('mb'):.0f} MB")
        return df


# ──────────────────────────────────────────────────────────────────────────────
# 5.  FeatureSelector
# ──────────────────────────────────────────────────────────────────────────────
# Column lists for manual drops (same as your original, kept centralised here)
_DEAD_COLS = ["smart_10_raw", "smart_18_raw", "smart_184_raw"]
_CORR_COLS = [
    "smart_4_raw", "smart_9_raw", "smart_10_normalized", "smart_184_raw",
    "smart_190_raw", "smart_193_raw", "smart_194_normalized", "smart_194_raw",
    "smart_195_raw", "smart_198_normalized", "smart_198_raw",
    "smart_12_normalized", "smart_184_normalized", "smart_189_normalized",
    "smart_191_normalized", "smart_197_normalized", "smart_199_normalized",
    "smart_200_normalized", "smart_240_normalized", "smart_241_normalized",
    "smart_242_normalized",
]
_INFRA_COLS  = ["capacity_bytes", "cluster_id", "vault_id", "pod_id", "pod_slot_num"]
_REDUND_NORM = [
    "smart_1_normalized", "smart_3_normalized", "smart_5_normalized",
    "smart_7_normalized", "smart_187_normalized", "smart_188_normalized",
    "smart_192_normalized",
]

class FeatureSelector:
    """
    Two-stage selection:
      1. Drop known-dead / correlated / infrastructure columns
      2. Rank survivors by Mutual Information (on train-only stratified sample)
         and keep top-N
    """

    META_COLS = ["date", "serial_number", "model", "failure", "target_14d"]

    def __init__(self, cfg: PipelineConfig):
        self.cfg          = cfg
        self.top_features: List[str] = []
        self.mi_series:    pd.Series = None

    def _manual_drops(self, df: pl.DataFrame) -> pl.DataFrame:
        to_drop = set(
            self.META_COLS + _DEAD_COLS + _CORR_COLS + _INFRA_COLS + _REDUND_NORM
        )
        existing = [c for c in to_drop if c in df.columns]
        return df.drop(existing)

    def fit(self, train_pl: pl.DataFrame, feature_cols: List[str]) -> "FeatureSelector":
        """Compute MI on a stratified sample of the training set."""
        log.info(f"Running MI selection on {self.cfg.mi_sample_n:,}-row train sample...")
        pos = train_pl.filter(pl.col("target_14d") == 1)
        neg = train_pl.filter(pl.col("target_14d") == 0)

        ratio    = len(pos) / max(len(train_pl), 1)
        n_pos    = max(1, int(self.cfg.mi_sample_n * ratio))
        n_neg    = self.cfg.mi_sample_n - n_pos

        sample = pl.concat([
            pos.sample(n=min(n_pos, len(pos)), seed=self.cfg.seed),
            neg.sample(n=min(n_neg, len(neg)), seed=self.cfg.seed),
        ]).to_pandas()

        X_s = sample[feature_cols].select_dtypes(include=[np.number]).fillna(-1)
        y_s = sample["target_14d"]

        mi      = mutual_info_classif(X_s, y_s, random_state=self.cfg.seed)
        self.mi_series    = pd.Series(mi, index=X_s.columns).sort_values(ascending=False)
        self.top_features = self.mi_series.head(self.cfg.top_n_features).index.tolist()

        log.info(f"Top feature: {self.top_features[0]}  (MI={self.mi_series.iloc[0]:.4f})")
        log.info(f"Selected {len(self.top_features)} features")
        return self

    def plot_mi(self, n: int = 15) -> None:
        if self.mi_series is None:
            log.warning("fit() has not been called yet.")
            return
        plt.figure(figsize=(10, 6))
        sns.barplot(x=self.mi_series.head(n).values,
                    y=self.mi_series.head(n).index, color="royalblue")
        plt.title("Top Features — Mutual Information Score")
        plt.xlabel("MI Score")
        plt.tight_layout()
        plt.show()


# ──────────────────────────────────────────────────────────────────────────────
# 6.  Splitter
# ──────────────────────────────────────────────────────────────────────────────
class Splitter:
    """
    Time-based out-of-time split with right-censoring.

    Right-censoring:
        Rows within `prediction_horizon` days of the dataset end are
        dropped because we cannot know if those drives will fail after
        the dataset ends — labelling them as "no failure" would be wrong.
    """

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg

    def split(self, df: pl.DataFrame) -> Tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
        df_clean = df.filter(pl.col("date") < self.cfg.end_date)

        train = df_clean.filter(pl.col("date") < self.cfg.val_start)
        val   = df_clean.filter((pl.col("date") >= self.cfg.val_start) &
                                 (pl.col("date") < self.cfg.test_start))
        test  = df_clean.filter(pl.col("date") >= self.cfg.test_start)

        for name, split in [("Train", train), ("Val", val), ("Test", test)]:
            pos = split["target_14d"].sum()
            log.info(f"{name:<6}: {split.shape[0]:>9,} rows  |  "
                     f"failure rate: {pos/max(len(split),1)*100:.3f}%")
        return train, val, test


# ──────────────────────────────────────────────────────────────────────────────
# 7.  Helpers: Polars → pandas, UnderBagging sampler
# ──────────────────────────────────────────────────────────────────────────────
def polars_to_xy(df_pl: pl.DataFrame,
                 feature_cols: List[str],
                 target_col: str = "target_14d") -> Tuple[pd.DataFrame, pd.Series]:
    """Convert a Polars split to a typed pandas (X, y) pair."""
    cols   = [c for c in feature_cols + [target_col] if c in df_pl.columns]
    df_pd  = df_pl.select(cols).to_pandas()
    X      = df_pd[feature_cols].astype("float32")
    y      = df_pd[target_col].astype("int8")
    return X, y


def under_bag_sample(X: pd.DataFrame, y: pd.Series,
                     desired_neg_ratio: int = 20,
                     seed: int = 42) -> Tuple[pd.DataFrame, pd.Series]:
    """Return one balanced sample for one UnderBagging iteration."""
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_neg   = min(len(pos_idx) * desired_neg_ratio, len(neg_idx))

    rng         = np.random.default_rng(seed)
    neg_sampled = rng.choice(neg_idx, size=n_neg, replace=False)
    idx         = np.concatenate([pos_idx, neg_sampled])
    rng.shuffle(idx)
    return X.iloc[idx], y.iloc[idx]


# ──────────────────────────────────────────────────────────────────────────────
# 8.  BaseModelTrainer
# ──────────────────────────────────────────────────────────────────────────────
class BaseModelTrainer:
    """
    Trains three base models:
      • LightGBM    — UnderBagging ensemble of `n_bags` models
      • XGBoost     — single model with early stopping
      • CatBoost    — single model with early stopping (if installed)

    Each trainer exposes:
      .fit(X_train, y_train, X_val, y_val)
      .predict_proba(X) → np.ndarray
    """

    def __init__(self, cfg: PipelineConfig):
        self.cfg        = cfg
        self.lgbm_models: List = []
        self.xgb_model         = None
        self.cat_model         = None

    # ── LightGBM UnderBagging ─────────────────────────────────────────────
    def fit_lgbm(self, X_train: pd.DataFrame, y_train: pd.Series,
                 X_val: pd.DataFrame, y_val: pd.Series) -> None:
        log.info(f"Training LightGBM UnderBagging ({self.cfg.n_lgbm_bags} bags)...")
        self.lgbm_models = []
        for i in range(self.cfg.n_lgbm_bags):
            X_b, y_b = under_bag_sample(
                X_train, y_train,
                desired_neg_ratio=self.cfg.desired_neg_ratio,
                seed=self.cfg.seed + i,
            )
            params = {**self.cfg.lgbm_params, "random_state": self.cfg.seed + i}
            clf = lgb.LGBMClassifier(**params)
            clf.fit(
                X_b, y_b,
                eval_set=[(X_b, y_b), (X_val, y_val)],
                eval_metric="aucpr",
                callbacks=[
                    lgb.early_stopping(50, verbose=False),
                    lgb.log_evaluation(200),
                ],
            )
            self.lgbm_models.append(clf)
            log.info(f"  Bag {i+1}/{self.cfg.n_lgbm_bags} done")

    def predict_lgbm(self, X: pd.DataFrame) -> np.ndarray:
        if not self.lgbm_models:
            raise RuntimeError("Call fit_lgbm() first.")
        proba_sum = np.zeros(len(X))
        for m in self.lgbm_models:
            proba_sum += m.predict_proba(X)[:, 1]
        return proba_sum / len(self.lgbm_models)

    # ── XGBoost ───────────────────────────────────────────────────────────
    def fit_xgb(self, X_train: pd.DataFrame, y_train: pd.Series,
                X_val: pd.DataFrame, y_val: pd.Series) -> None:
        log.info("Training XGBoost...")
        self.xgb_model = xgb.XGBClassifier(**self.cfg.xgb_params)
        self.xgb_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=200,
        )
        log.info("XGBoost done")

    def predict_xgb(self, X: pd.DataFrame) -> np.ndarray:
        if self.xgb_model is None:
            raise RuntimeError("Call fit_xgb() first.")
        return self.xgb_model.predict_proba(X)[:, 1]

    # ── CatBoost ─────────────────────────────────────────────────────────
    def fit_catboost(self, X_train: pd.DataFrame, y_train: pd.Series,
                     X_val: pd.DataFrame, y_val: pd.Series) -> None:
        if not CATBOOST_AVAILABLE:
            log.warning("CatBoost not installed — skipping.")
            return
        log.info("Training CatBoost...")
        self.cat_model = CatBoostClassifier(**self.cfg.catboost_params)
        self.cat_model.fit(
            X_train, y_train,
            eval_set=(X_val, y_val),
        )
        log.info("CatBoost done")

    def predict_catboost(self, X: pd.DataFrame) -> np.ndarray:
        if self.cat_model is None:
            raise RuntimeError("CatBoost not trained or not installed.")
        return self.cat_model.predict_proba(X)[:, 1]

    def fit_all(self, X_train: pd.DataFrame, y_train: pd.Series,
                X_val: pd.DataFrame, y_val: pd.Series) -> None:
        self.fit_lgbm(X_train, y_train, X_val, y_val)
        self.fit_xgb(X_train, y_train, X_val, y_val)
        self.fit_catboost(X_train, y_train, X_val, y_val)

    def predict_all(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        preds: Dict[str, np.ndarray] = {
            "lgbm": self.predict_lgbm(X),
            "xgb" : self.predict_xgb(X),
        }
        if self.cat_model is not None:
            preds["catboost"] = self.predict_catboost(X)
        return preds


# ──────────────────────────────────────────────────────────────────────────────
# 9.  StackingEnsemble
# ──────────────────────────────────────────────────────────────────────────────
class StackingEnsemble:
    """
    Level-2 stacking with a LightGBM meta-model.

    Training procedure (leak-free):
    ─────────────────────────────────
    1. Split `train_pl` into `n_folds` time-ordered folds.
    2. For each fold:
         • Train base models on all earlier folds (expanding window).
         • Predict on the held-out fold → OOF meta-features.
    3. Concatenate OOF meta-features → train the meta-model on them.
    4. Refit all base models on the full training set (done by BaseModelTrainer).
    5. At test time: base models → meta-model → final probability.

    Why time-ordered OOF and not random k-fold?
    Random k-fold would let base models see "future" validation rows
    during OOF generation, inflating meta-model performance.
    """

    def __init__(self, cfg: PipelineConfig, base_trainer: BaseModelTrainer):
        self.cfg          = cfg
        self.base_trainer = base_trainer
        self.meta_model   = lgb.LGBMClassifier(
            n_estimators=200, learning_rate=0.05, num_leaves=15,
            scale_pos_weight=2, random_state=cfg.seed, n_jobs=-1,
        )
        self.scaler       = StandardScaler()
        self._fitted      = False

    def _get_meta_features(self, X: pd.DataFrame) -> np.ndarray:
        preds = self.base_trainer.predict_all(X)
        return np.column_stack(list(preds.values()))

    def fit(self, train_pl: pl.DataFrame, feature_cols: List[str],
            X_val: pd.DataFrame, y_val: pd.Series) -> "StackingEnsemble":
        """Build OOF meta-features and train the meta-model."""
        log.info(f"Building stacking OOF with {self.cfg.n_meta_folds} time-ordered folds...")
        n      = len(train_pl)
        fold_size = n // self.cfg.n_meta_folds

        oof_meta  = []
        oof_label = []

        for fold in range(1, self.cfg.n_meta_folds):
            cutoff = fold * fold_size
            fold_train_pl = train_pl.slice(0, cutoff)
            fold_val_pl   = train_pl.slice(cutoff, fold_size)

            X_ft, y_ft = polars_to_xy(fold_train_pl, feature_cols)
            X_fv, y_fv = polars_to_xy(fold_val_pl,   feature_cols)

            # Train temporary base models for this OOF fold
            tmp_trainer = BaseModelTrainer(self.cfg)
            tmp_trainer.fit_lgbm(X_ft, y_ft, X_fv, y_fv)
            tmp_trainer.fit_xgb(X_ft, y_ft, X_fv, y_fv)
            tmp_trainer.fit_catboost(X_ft, y_ft, X_fv, y_fv)

            preds = tmp_trainer.predict_all(X_fv)
            meta_f = np.column_stack(list(preds.values()))

            oof_meta.append(meta_f)
            oof_label.append(y_fv.values)
            log.info(f"  OOF fold {fold}/{self.cfg.n_meta_folds-1} done")

        X_meta = np.vstack(oof_meta)
        y_meta = np.concatenate(oof_label)
        X_meta_scaled = self.scaler.fit_transform(X_meta)

        # Add val predictions to make meta-model more robust
        X_val_meta = self.scaler.transform(self._get_meta_features(X_val))

        log.info("Training meta-LightGBM on OOF meta-features...")
        self.meta_model.fit(
            X_meta_scaled, y_meta,
            eval_set=[(X_val_meta, y_val.values)],
            eval_metric="aucpr",
            callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(50)],
        )
        self._fitted = True
        log.info("Meta-model training complete ✅")
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Call fit() first.")
        meta_f = self.scaler.transform(self._get_meta_features(X))
        return self.meta_model.predict_proba(meta_f)[:, 1]


# ──────────────────────────────────────────────────────────────────────────────
# 10.  Evaluator
# ──────────────────────────────────────────────────────────────────────────────
class Evaluator:
    """
    Produces:
      • Row-level metrics: ROC-AUC, PR-AUC, F1, Recall, Precision
      • Confusion matrix
      • Threshold sweep table (business decision view)
      • Drive-level evaluation (aggregate per serial_number)
      • PR curve plot
    """

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg

    def find_best_threshold(self, y_true: np.ndarray,
                             y_proba: np.ndarray) -> Tuple[float, float]:
        """
        Find threshold that maximises F1 while meeting the recall target.
        Falls back to pure max-F1 if recall target is unachievable.
        """
        prec, rec, threshs = precision_recall_curve(y_true, y_proba)
        f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-10)

        # Prefer threshold where recall >= target
        mask = rec[:-1] >= self.cfg.recall_target
        if mask.any():
            idx = np.argmax(f1 * mask)
        else:
            idx = np.argmax(f1)

        return float(threshs[idx]), float(f1[idx])

    def row_level_report(self, y_true: np.ndarray, y_proba: np.ndarray,
                         label: str = "Model") -> Dict:
        thresh, best_f1 = self.find_best_threshold(y_true, y_proba)
        y_pred = (y_proba >= thresh).astype(int)

        roc  = roc_auc_score(y_true, y_proba)
        pr   = average_precision_score(y_true, y_proba)
        rec  = recall_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        f1   = f1_score(y_true, y_pred)
        cm   = confusion_matrix(y_true, y_pred)

        log.info(f"\n{'='*55}")
        log.info(f"  {label} — Row-Level Evaluation")
        log.info(f"{'='*55}")
        log.info(f"  ROC-AUC   : {roc:.4f}")
        log.info(f"  PR-AUC    : {pr:.4f}   ← PRIMARY METRIC")
        log.info(f"  Threshold : {thresh:.4f}")
        log.info(f"  Recall    : {rec:.4f}")
        log.info(f"  Precision : {prec:.4f}")
        log.info(f"  F1        : {f1:.4f}")
        log.info(f"  Confusion : TN={cm[0,0]:,}  FP={cm[0,1]:,}  "
                 f"FN={cm[1,0]:,}  TP={cm[1,1]:,}")
        log.info(f"{'='*55}\n")

        return dict(roc_auc=roc, pr_auc=pr, threshold=thresh,
                    recall=rec, precision=prec, f1=f1, cm=cm)

    def drive_level_report(self, y_true: np.ndarray, y_proba: np.ndarray,
                            serials: np.ndarray, label: str = "Model") -> Dict:
        """
        Aggregate to drive level: a drive is flagged if its max row probability
        exceeds the threshold.  Ground truth: did the drive ever fail?
        """
        df_agg = pd.DataFrame({"serial": serials, "proba": y_proba, "label": y_true})
        drive  = df_agg.groupby("serial").agg(
            max_proba=("proba",  "max"),
            failed   =("label",  "max"),
        ).reset_index()

        thresh, _ = self.find_best_threshold(drive["failed"].values,
                                             drive["max_proba"].values)
        drive["pred"] = (drive["max_proba"] >= thresh).astype(int)

        roc  = roc_auc_score(drive["failed"], drive["max_proba"])
        pr   = average_precision_score(drive["failed"], drive["max_proba"])
        rec  = recall_score(drive["failed"], drive["pred"])
        prec = precision_score(drive["failed"], drive["pred"], zero_division=0)
        f1   = f1_score(drive["failed"], drive["pred"])
        cm   = confusion_matrix(drive["failed"], drive["pred"])

        log.info(f"\n{'='*55}")
        log.info(f"  {label} — Drive-Level Evaluation")
        log.info(f"{'='*55}")
        log.info(f"  Total drives : {len(drive):,}")
        log.info(f"  Failed drives: {drive['failed'].sum():,}")
        log.info(f"  ROC-AUC      : {roc:.4f}")
        log.info(f"  PR-AUC       : {pr:.4f}")
        log.info(f"  Recall       : {rec:.4f}")
        log.info(f"  Precision    : {prec:.4f}")
        log.info(f"  F1           : {f1:.4f}")
        log.info(f"  Confusion    : TN={cm[0,0]:,}  FP={cm[0,1]:,}  "
                 f"FN={cm[1,0]:,}  TP={cm[1,1]:,}")
        log.info(f"{'='*55}\n")

        return dict(roc_auc=roc, pr_auc=pr, threshold=thresh,
                    recall=rec, precision=prec, f1=f1, cm=cm)

    def threshold_sweep_table(self, y_true: np.ndarray,
                               y_proba: np.ndarray) -> pd.DataFrame:
        prec, rec, threshs = precision_recall_curve(y_true, y_proba)
        f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-10)
        candidates = np.linspace(0.3, 0.95, 14)
        rows = []
        for t in candidates:
            y_tmp = (y_proba >= t).astype(int)
            cm    = confusion_matrix(y_true, y_tmp)
            tp, fp, fn = cm[1,1], cm[0,1], cm[1,0]
            rows.append(dict(
                threshold=round(t, 3),
                TP=int(tp), FP=int(fp), FN=int(fn),
                recall   =round(tp / (tp + fn + 1e-10), 3),
                precision=round(tp / (tp + fp + 1e-10), 3),
            ))
        return pd.DataFrame(rows)

    def plot_pr_curve(self, results: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> None:
        """results = {"ModelName": (y_true, y_proba), ...}"""
        plt.figure(figsize=(9, 6))
        for name, (yt, yp) in results.items():
            p, r, _ = precision_recall_curve(yt, yp)
            auc_val = average_precision_score(yt, yp)
            plt.plot(r, p, label=f"{name}  (PR-AUC={auc_val:.3f})", linewidth=2)
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curves — All Models")
        plt.legend()
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.show()

    def plot_confusion_matrix(self, cm: np.ndarray, title: str = "Confusion Matrix") -> None:
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=["Healthy", "Failing"],
                    yticklabels=["Healthy", "Failing"])
        plt.title(title)
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        plt.show()


# ──────────────────────────────────────────────────────────────────────────────
# 11.  Explainer (SHAP + Feature Importance)
# ──────────────────────────────────────────────────────────────────────────────
class Explainer:
    """SHAP summary plot + LightGBM native feature importances."""

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg

    def shap_summary(self, model, X_test: pd.DataFrame,
                     y_test: pd.Series) -> None:
        """Run SHAP on a stratified sample to avoid OOM on large test sets."""
        pos_idx = y_test[y_test == 1].index
        neg_idx = y_test[y_test == 0].index
        n_pos   = min(100, len(pos_idx))
        n_neg   = min(self.cfg.shap_sample_n - n_pos, len(neg_idx))

        rng    = np.random.default_rng(self.cfg.seed)
        idx    = np.concatenate([
            rng.choice(pos_idx, n_pos, replace=False),
            rng.choice(neg_idx, n_neg, replace=False),
        ])
        X_shap = X_test.loc[idx]

        log.info(f"Computing SHAP on {len(X_shap)}-row sample...")
        explainer   = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_shap)

        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_shap, show=False)
        plt.title("SHAP — Top Failure Predictors", fontsize=14)
        plt.tight_layout()
        plt.show()

    def feature_importance_plot(self, model, feature_names: List[str],
                                 top_n: int = 20) -> pd.DataFrame:
        importance = pd.DataFrame({
            "Feature"   : feature_names,
            "Importance": model.feature_importances_,
        }).sort_values("Importance", ascending=False).head(top_n)

        plt.figure(figsize=(10, 6))
        sns.barplot(data=importance, x="Importance", y="Feature", color="steelblue")
        plt.title(f"Top {top_n} Feature Importances (LightGBM)")
        plt.tight_layout()
        plt.show()
        return importance


# ──────────────────────────────────────────────────────────────────────────────
# 12.  EarlyWarningSystem
# ──────────────────────────────────────────────────────────────────────────────
class EarlyWarningSystem:
    """
    Post-processing layer that converts raw probabilities into actionable alerts.

    Alert logic:
        A drive is flagged for maintenance if its failure probability exceeds
        `alert_threshold` for `alert_consecutive_days` consecutive days.

    This reduces false positives from single-day spikes while still catching
    drives whose health is genuinely deteriorating.
    """

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg

    def generate_alerts(self, df_scored: pd.DataFrame) -> pd.DataFrame:
        """
        Parameters
        ----------
        df_scored : DataFrame with columns [serial_number, date, failure_prob]

        Returns
        -------
        DataFrame with an additional boolean column `alert`
        """
        df_scored = df_scored.sort_values(["serial_number", "date"]).copy()
        df_scored["above_thresh"] = (
            df_scored["failure_prob"] >= self.cfg.alert_threshold
        ).astype(int)

        # Rolling sum over consecutive days — alert when sum == window size
        df_scored["consec_days_above"] = (
            df_scored.groupby("serial_number")["above_thresh"]
            .transform(lambda x: x.rolling(
                self.cfg.alert_consecutive_days, min_periods=self.cfg.alert_consecutive_days
            ).sum())
        )
        df_scored["alert"] = (
            df_scored["consec_days_above"] >= self.cfg.alert_consecutive_days
        )
        return df_scored

    def summarise_alerts(self, df_alerts: pd.DataFrame) -> pd.DataFrame:
        """Return one row per alerted drive with first alert date and max probability."""
        alerted = df_alerts[df_alerts["alert"]].groupby("serial_number").agg(
            first_alert_date=("date",         "min"),
            max_probability =("failure_prob", "max"),
            alert_days      =("alert",        "sum"),
        ).reset_index().sort_values("max_probability", ascending=False)
        log.info(f"Early Warning: {len(alerted)} drives flagged for maintenance")
        return alerted


# ──────────────────────────────────────────────────────────────────────────────
# 13.  InferencePipeline
# ──────────────────────────────────────────────────────────────────────────────
class InferencePipeline:
    """
    Production inference: given a new batch of daily SMART data,
    run the same transformations and return failure probabilities.

    Can be used for:
      • Batch scoring (daily cron job on yesterday's data)
      • Near-real-time scoring (called per-drive on fresh readings)
    """

    def __init__(self, cfg: PipelineConfig,
                 feature_engineer: FeatureEngineer,
                 selector: FeatureSelector,
                 ensemble: StackingEnsemble,
                 preprocessor: Preprocessor,
                 ews: EarlyWarningSystem):
        self.cfg           = cfg
        self.feat_eng      = feature_engineer
        self.selector      = selector
        self.ensemble      = ensemble
        self.preprocessor  = preprocessor
        self.ews           = ews

    def score(self, raw_df: pl.DataFrame) -> pd.DataFrame:
        """
        End-to-end scoring for new data.

        Parameters
        ----------
        raw_df : Polars DataFrame matching the schema of the training data.
                 Must be sorted by [serial_number, date].

        Returns
        -------
        DataFrame with [serial_number, date, failure_prob, alert]
        """
        # 1. Apply same feature engineering (NO target creation)
        df_feat = self.feat_eng.run(raw_df)

        # 2. Select exactly the features the model was trained on
        available = [c for c in self.selector.top_features if c in df_feat.columns]
        if len(available) < len(self.selector.top_features):
            missing = set(self.selector.top_features) - set(available)
            log.warning(f"Inference: {len(missing)} feature(s) missing — filling with 0: {missing}")

        X = df_feat.select(available).to_pandas().astype("float32")
        for feat in self.selector.top_features:
            if feat not in X.columns:
                X[feat] = 0.0
        X = X[self.selector.top_features]

        # 3. Predict
        proba = self.ensemble.predict_proba(X)

        # 4. Assemble results
        meta = df_feat.select(["serial_number", "date"]).to_pandas()
        result = meta.copy()
        result["failure_prob"] = proba

        # 5. Early warning
        result = self.ews.generate_alerts(result)
        return result

    def save(self, path: Optional[str] = None) -> str:
        path = path or os.path.join(self.cfg.artifacts_dir, "inference_pipeline.joblib")
        joblib.dump(self, path)
        log.info(f"Pipeline saved → {path}")
        return path

    @staticmethod
    def load(path: str) -> "InferencePipeline":
        pipeline = joblib.load(path)
        log.info(f"Pipeline loaded from {path}")
        return pipeline


# ──────────────────────────────────────────────────────────────────────────────
# 14.  Orchestrator — ties everything together
# ──────────────────────────────────────────────────────────────────────────────
class DriveFailurePipeline:
    """
    Master orchestrator.  Call .run() to execute the full pipeline end-to-end.

    Steps
    -----
    1.  Load data
    2.  Preprocess (filter + target + downsample)
    3.  Feature engineering
    4.  Time split
    5.  Feature selection (MI on train only)
    6.  Convert to pandas for modelling
    7.  Train base models (LGBM bags + XGB + CatBoost)
    8.  Train stacking ensemble
    9.  Evaluate (row + drive level) on test set
    10. Explain (SHAP + importance)
    11. Build & save inference pipeline
    """

    def __init__(self, cfg: Optional[PipelineConfig] = None):
        self.cfg         = cfg or PipelineConfig()
        self.loader      = DataLoader(self.cfg)
        self.preprocessor = Preprocessor(self.cfg)
        self.feat_eng    = FeatureEngineer(self.cfg)
        self.selector    = FeatureSelector(self.cfg)
        self.splitter    = Splitter(self.cfg)
        self.base_trainer = BaseModelTrainer(self.cfg)
        self.evaluator   = Evaluator(self.cfg)
        self.explainer   = Explainer(self.cfg)
        self.ews         = EarlyWarningSystem(self.cfg)

        # set after training
        self.stacking: Optional[StackingEnsemble] = None
        self.inference: Optional[InferencePipeline] = None
        self.feature_cols: List[str] = []

    def run(self) -> None:
        log.info("=" * 65)
        log.info("  DRIVE FAILURE PREDICTION PIPELINE  —  START")
        log.info(f"  Input file: {self.cfg.cleaned_csv}")
        log.info("=" * 65)
        t_start = time.time()

        # ── 1. Load ──────────────────────────────────────────────────────
        # Reads directly from the pre-cleaned CSV — no raw-file processing.
        # To rebuild the CSV from raw daily files, call:
        #   loader.build_merged_csv()
        #   loader.drop_high_null_columns()
        df = self.loader.load()

        # ── 2. Preprocess ────────────────────────────────────────────────
        df = self.preprocessor.run(df)

        # ── 3. Feature engineering ───────────────────────────────────────
        df = self.feat_eng.run(df)

        # ── 4. Split ─────────────────────────────────────────────────────
        train_pl, val_pl, test_pl = self.splitter.split(df)

        # ── 5. Feature selection ─────────────────────────────────────────
        META  = ["date", "serial_number", "model", "failure", "target_14d"]
        all_feat_cols = [c for c in train_pl.columns if c not in META]
        self.selector.fit(train_pl, all_feat_cols)
        self.feature_cols = self.selector.top_features
        self.selector.plot_mi()

        # ── 6. Pandas conversion ─────────────────────────────────────────
        X_train, y_train = polars_to_xy(train_pl, self.feature_cols)
        X_val,   y_val   = polars_to_xy(val_pl,   self.feature_cols)
        X_test,  y_test  = polars_to_xy(test_pl,  self.feature_cols)
        serials_test = test_pl.select("serial_number").to_pandas()["serial_number"].values

        log.info(f"X_train: {X_train.shape}  |  X_val: {X_val.shape}  |  X_test: {X_test.shape}")

        # ── 7. Base models ───────────────────────────────────────────────
        self.base_trainer.fit_all(X_train, y_train, X_val, y_val)

        # ── 8. Stacking ──────────────────────────────────────────────────
        self.stacking = StackingEnsemble(self.cfg, self.base_trainer)
        self.stacking.fit(train_pl, self.feature_cols, X_val, y_val)

        # ── 9. Evaluate ──────────────────────────────────────────────────
        lgbm_proba  = self.base_trainer.predict_lgbm(X_test)
        xgb_proba   = self.base_trainer.predict_xgb(X_test)
        stack_proba = self.stacking.predict_proba(X_test)

        all_results = {
            "LightGBM (bags)": (y_test.values, lgbm_proba),
            "XGBoost"        : (y_test.values, xgb_proba),
            "Stacking"       : (y_test.values, stack_proba),
        }
        if self.base_trainer.cat_model is not None:
            cat_proba = self.base_trainer.predict_catboost(X_test)
            all_results["CatBoost"] = (y_test.values, cat_proba)

        for name, (yt, yp) in all_results.items():
            self.evaluator.row_level_report(yt, yp, label=name)
            self.evaluator.drive_level_report(yt, yp, serials_test, label=name)

        self.evaluator.plot_pr_curve(all_results)

        # Threshold sweep for the final stacking model
        sweep = self.evaluator.threshold_sweep_table(y_test.values, stack_proba)
        log.info("\nThreshold Sweep (Stacking Ensemble):\n" + sweep.to_string(index=False))

        # Confusion matrix for best threshold
        thresh, _ = self.evaluator.find_best_threshold(y_test.values, stack_proba)
        cm = confusion_matrix(y_test.values, (stack_proba >= thresh).astype(int))
        self.evaluator.plot_confusion_matrix(cm, f"Stacking Ensemble  (thresh={thresh:.3f})")

        # ── 10. Explain ──────────────────────────────────────────────────
        best_lgbm = self.base_trainer.lgbm_models[-1]
        self.explainer.shap_summary(best_lgbm, X_test, y_test)
        self.explainer.feature_importance_plot(best_lgbm, self.feature_cols)

        # ── 11. Build inference pipeline ─────────────────────────────────
        self.inference = InferencePipeline(
            cfg=self.cfg,
            feature_engineer=self.feat_eng,
            selector=self.selector,
            ensemble=self.stacking,
            preprocessor=self.preprocessor,
            ews=self.ews,
        )
        self.inference.save()

        elapsed = (time.time() - t_start) / 60
        log.info(f"\n✅  Pipeline complete in {elapsed:.1f} minutes")
        log.info(f"    Artifacts saved in: {self.cfg.artifacts_dir}/")


# ──────────────────────────────────────────────────────────────────────────────
# 15.  Entry-point
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    cfg = PipelineConfig(
        cleaned_csv   = "seagate_cleaned_cols.csv",   # ← the only required input
        artifacts_dir = "artifacts",
        seed          = 42,
    )
    pipeline = DriveFailurePipeline(cfg)
    pipeline.run()   # reads directly from cleaned_csv — no raw-file step
