"""Central configuration: paths, constants and analysis settings.

Keeping configuration separate from analytical logic means a split date or
horizon can be changed in one place without editing any model code.
"""
from __future__ import annotations

from pathlib import Path

# --- Paths ---------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DATA_RAW: Path = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED: Path = PROJECT_ROOT / "data" / "processed"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"
TABLES_DIR: Path = REPORTS_DIR / "tables"
MODEL_RESULTS_DIR: Path = REPORTS_DIR / "model_results"
METRICS_DIR: Path = REPORTS_DIR / "metrics"
DOCS_DIR: Path = PROJECT_ROOT / "docs"

DAY_CSV: Path = DATA_RAW / "day.csv"
HOUR_CSV: Path = DATA_RAW / "hour.csv"
README_TXT: Path = DATA_RAW / "Readme.txt"
CHECKSUM_FILE: Path = DATA_RAW / "checksums.json"

# --- Dataset facts (verified in Phase 0; re-verified by tests) -------------
DAY_SHAPE: tuple[int, int] = (731, 16)
HOUR_SHAPE: tuple[int, int] = (17_379, 17)
DATA_START: str = "2011-01-01"
DATA_END: str = "2012-12-31"

# Readme.txt divisors used to convert normalised weather back to physical units.
NORMALISATION_DIVISORS: dict[str, float] = {
    "temp": 41.0,       # degrees Celsius
    "atemp": 50.0,      # degrees Celsius ("feels like")
    "hum": 100.0,       # percent
    "windspeed": 67.0,  # speed units as defined by the dataset authors
}

# --- Modelling settings (decisions agreed at the end of Phase 0) ----------
RANDOM_SEED: int = 42
REGRESSION_HOLDOUT_START: str = "2012-09-01"   # chronological hold-out window
REGRESSION_HOLDOUT_END: str = DATA_END
FORECAST_HORIZONS: tuple[int, ...] = (7, 14, 30)
FORECAST_MAX_HORIZON: int = max(FORECAST_HORIZONS)
SEASONAL_PERIOD_DAILY: int = 7                  # weekly seasonality
SIGNIFICANCE_LEVEL: float = 0.05

# Columns that must never be used to predict `cnt` (cnt = casual + registered).
LEAKAGE_COLUMNS: tuple[str, ...] = ("casual", "registered")

# --- Processed outputs (written by `python main.py process-data`) -----------
DAY_CLEAN_CSV: Path = DATA_PROCESSED / "day_clean.csv"
HOUR_CLEAN_CSV: Path = DATA_PROCESSED / "hour_clean.csv"
HOUR_ZERO_FILLED_CSV: Path = DATA_PROCESSED / "hour_grid_zero_filled.csv"
ABSENT_SLOTS_CSV: Path = DATA_PROCESSED / "absent_hourly_slots.csv"
DATA_QUALITY_JSON: Path = METRICS_DIR / "data_quality.json"

# --- Label maps -----------------------------------------------------------
# NOTE: the Readme labels season 1 "springer", but the dates in the data show code 1 =
# Jan 1-Mar 20 and Dec 21-31 (astronomical winter). Codes are never altered; labels follow
# the dates (verified by validation check `season_follows_date_rule`).
SEASON_LABELS: dict[int, str] = {1: "Winter", 2: "Spring", 3: "Summer", 4: "Fall"}
WEATHER_LABELS: dict[int, str] = {
    1: "1 Clear/Few clouds",
    2: "2 Mist/Cloudy",
    3: "3 Light snow/rain",
    4: "4 Heavy rain/snow/fog",
}
# Verified: weekday 0 = Sunday (matches pandas day_of_week + 1 mod 7 on every row).
WEEKDAY_LABELS: dict[int, str] = {0: "Sun", 1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat"}

# --- Regression (Phase 4) ------------------------------------------------------------------
REGRESSION_FEATURES: tuple[str, ...] = ("hr", "season", "yr", "mnth", "holiday", "weekday", "workingday",
                                        "weathersit", "temp", "hum", "windspeed")
REGRESSION_TARGET: str = "cnt"
# Columns that must never be model inputs: the target and its components (leakage), identifiers, and `atemp`
# (r ~ 0.99 with temp; dropping it keeps temperature scenarios coherent).
REGRESSION_FORBIDDEN: frozenset[str] = frozenset({"cnt", "casual", "registered", "instant", "dteday", "atemp"})
CV_FOLDS: int = 5
CV_TEST_MONTHS: int = 2
PARSIMONY_TOLERANCE: float = 0.05   # choose the simplest model within 5% of the best CV RMSE
# Dates covered by the 36-hour absent run and the two flagged outlier days; the Readme names 2012-10-30 as the
# Hurricane Sandy event. Hold-out metrics are reported with and without these days (nothing is deleted).
EVENT_WINDOW: tuple[str, str] = ("2012-10-29", "2012-10-30")
DETAIL_WINDOW: tuple[str, str] = ("2012-09-24", "2012-10-07")   # fortnight shown in the hourly detail chart
REGRESSION_MODEL_FILE: Path = MODELS_DIR / "regression_final_full.joblib"        # refit on all data (dashboard, sensitivity)
REGRESSION_EVAL_MODEL_FILE: Path = MODELS_DIR / "regression_final_trainonly.joblib"  # the model that was evaluated
REGRESSION_METADATA_FILE: Path = MODELS_DIR / "regression_metadata.json"

# --- Forecasting (Phase 5) -----------------------------------------------------------------
FORECAST_ANNUAL_LAG: int = 364                # 52 whole weeks: same weekday one year earlier
FORECAST_GROWTH_WINDOW: int = 28              # days used to estimate year-over-year growth
FORECAST_FIRST_ORIGIN_INDEX: int = FORECAST_ANNUAL_LAG + FORECAST_GROWTH_WINDOW   # 392 = 2012-01-27: first origin where every model can run
FORECAST_ORIGIN_STEP: int = 7                 # a new forecast origin every week
FORECAST_LEVELS: tuple[float, float] = (0.80, 0.95)
FORECAST_PARSIMONY_TOLERANCE: float = 0.05    # simplest model within 5% of the best average MASE
FORECAST_MIN_COMPLETENESS: float = 0.90       # a model must produce forecasts at >= 90% of origins to be selectable
FORECAST_SCALE: float = 1000.0                # raw counts are divided by this before fitting (optimiser stability)
FORECAST_CALIBRATION_BUCKETS: tuple[tuple[int, int], ...] = ((1, 7), (8, 14), (15, 30))
FORECAST_METADATA_FILE: Path = MODELS_DIR / "forecast_metadata.json"
