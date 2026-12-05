"""Build the processed datasets. Raw data is read-only; nothing is deleted or imputed."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src import config
from src.data_processing import gap_analysis as ga
from src.data_processing import validation as val
from src.data_processing.loaders import load_day, load_hour
from src.io_utils import write_csv, write_json
from src.logging_config import get_logger

log = get_logger(__name__)

TREATMENT_DECISIONS: list[str] = [
    "Raw CSV files are never modified; checksums are verified by `python main.py verify-data`.",
    "Absent hourly slots are NOT imputed and NOT silently zero-filled in the modelling table.",
    "hour_clean.csv contains exactly the observed hourly records plus derived/flag columns.",
    "hour_grid_zero_filled.csv (absent slots set to 0 rentals, weather left blank) is used only for "
    "count-based sensitivity checks of the hourly KPIs.",
    "Suspicious values (hum = 0, windspeed = 0, atemp at 0 or 1) are flagged, not altered or removed.",
    "Outliers are investigated and annotated, never deleted.",
    "Season codes are unchanged; labels follow the calendar dates (the Readme labels are inconsistent).",
    "Daily forecasting uses day.csv (complete calendar); hourly regression uses observed hourly records.",
]


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add labels, physical-unit conversions and flags. Original columns are left untouched."""
    out = df.copy()
    out["year"] = 2011 + out["yr"]
    out["season_label"] = out["season"].map(config.SEASON_LABELS)
    out["weekday_label"] = out["weekday"].map(config.WEEKDAY_LABELS)
    out["weather_label"] = out["weathersit"].map(config.WEATHER_LABELS)
    out["is_weekend"] = out["weekday"].isin([0, 6]).astype(int)
    out["daytype"] = np.where(out["holiday"] == 1, "Holiday", np.where(out["workingday"] == 1, "Working day", "Weekend"))

    div = config.NORMALISATION_DIVISORS
    out["temp_c"] = out["temp"] * div["temp"]
    out["atemp_c"] = out["atemp"] * div["atemp"]
    out["hum_pct"] = out["hum"] * div["hum"]
    # Readme gives the divisor (67) but not the unit, so the column name carries no unit.
    out["windspeed_x67"] = out["windspeed"] * div["windspeed"]

    out["registered_share"] = out["registered"] / out["cnt"]
    out["hum_zero_flag"] = (out["hum"] == 0).astype(int)
    out["windspeed_zero_flag"] = (out["windspeed"] == 0).astype(int)
    out["atemp_extreme_flag"] = out["atemp"].isin([0.0, 1.0]).astype(int)
    return out


def build_day_clean(day: pd.DataFrame, absent: pd.DataFrame) -> pd.DataFrame:
    out = add_derived_columns(day)
    counts = absent.groupby("dteday").size()
    out["n_absent_hours"] = out["dteday"].map(counts).fillna(0).astype(int)
    out["has_absent_hours"] = (out["n_absent_hours"] > 0).astype(int)
    return out


def build_hour_clean(hour: pd.DataFrame, absent: pd.DataFrame) -> pd.DataFrame:
    out = add_derived_columns(hour)
    out["datetime"] = out["dteday"] + pd.to_timedelta(out["hr"], unit="h")
    out["n_observed_hours_in_day"] = out.groupby("dteday")["hr"].transform("size")
    out["day_has_absent_hours"] = out["dteday"].isin(set(absent["dteday"])).astype(int)
    return out


def _resolve_dirs(out_root: Path | None) -> dict[str, Path]:
    if out_root is None:
        return {"processed": config.DATA_PROCESSED, "tables": config.TABLES_DIR,
                "metrics": config.METRICS_DIR, "docs": config.DOCS_DIR}
    return {"processed": out_root / "data" / "processed", "tables": out_root / "reports" / "tables",
            "metrics": out_root / "reports" / "metrics", "docs": out_root / "docs"}


def run_pipeline(out_root: Path | None = None) -> dict[str, object]:
    """Load, validate, investigate gaps, write processed data/tables/metrics/report."""
    from src.data_processing.report import render_data_quality_report  # local import avoids a cycle

    dirs = _resolve_dirs(out_root)
    day, hour = load_day(), load_hour()
    log.info("Loaded day %s and hour %s", day.shape, hour.shape)

    checks = {"day": val.run_checks(day, "day"), "hour": val.run_checks(hour, "hour")}
    failed = [f"{k}:{c.name}" for k, cs in checks.items() for c in cs if not c.passed]
    if failed:
        log.warning("Validation checks failed: %s", failed)

    absent = ga.find_absent_slots(hour, day)
    runs = ga.absent_runs(absent)
    recon_diff, recon = ga.reconcile_daily_hourly(day, hour)
    grid = ga.build_zero_filled_grid(hour, day, absent)
    comparison = ga.hourly_mean_comparison(hour, grid)

    peak_obs = comparison.loc[comparison["mean_observed"].idxmax()]
    peak_zf = comparison.loc[comparison["mean_zero_filled"].idxmax()]
    worst = comparison.loc[comparison["pct_difference"].abs().idxmax()]

    metrics: dict[str, object] = {
        "datasets": {
            "day": {"rows": len(day), "columns": day.shape[1], "date_min": day["dteday"].min(), "date_max": day["dteday"].max()},
            "hour": {"rows": len(hour), "columns": hour.shape[1], "date_min": hour["dteday"].min(), "date_max": hour["dteday"].max()},
        },
        "validation": {k: [vars(c) for c in cs] for k, cs in checks.items()},
        "quality_flags": {"day": val.quality_flag_counts(day), "hour": val.quality_flag_counts(hour)},
        "gaps": ga.summarize_gaps(hour, day, absent, runs),
        "gap_evidence": ga.gap_context_evidence(hour, day, absent, runs),
        "reconciliation": recon,
        "zero_fill_sensitivity": {
            "peak_hour_observed_only": int(peak_obs["hr"]),
            "peak_mean_observed_only": float(peak_obs["mean_observed"]),
            "peak_n_observed": int(peak_obs["n_observed"]),
            "peak_hour_zero_filled": int(peak_zf["hr"]),
            "peak_mean_zero_filled": float(peak_zf["mean_zero_filled"]),
            "hour_with_largest_difference": int(worst["hr"]),
            "largest_abs_pct_difference": float(abs(worst["pct_difference"])),
            "mean_hourly_observed_only": float(hour["cnt"].mean()),
            "mean_hourly_zero_filled": float(grid["cnt"].mean()),
        },
        "treatment_decisions": TREATMENT_DECISIONS,
    }

    day_clean, hour_clean = build_day_clean(day, absent), build_hour_clean(hour, absent)
    write_csv(day_clean, dirs["processed"] / "day_clean.csv")
    write_csv(hour_clean, dirs["processed"] / "hour_clean.csv")
    write_csv(grid, dirs["processed"] / "hour_grid_zero_filled.csv")
    write_csv(absent, dirs["processed"] / "absent_hourly_slots.csv")
    write_csv(ga.gap_by_hour(absent), dirs["tables"] / "gap_by_hour.csv")
    write_csv(ga.gap_by_date(absent, day), dirs["tables"] / "gap_by_date.csv")
    write_csv(runs, dirs["tables"] / "gap_runs.csv")
    write_csv(comparison, dirs["tables"] / "hourly_mean_observed_vs_zero_filled.csv")
    write_csv(recon_diff, dirs["tables"] / "reconciliation_daily_vs_hourly.csv")
    for kind, cs in checks.items():
        write_csv(val.checks_to_frame(cs), dirs["tables"] / f"validation_checks_{kind}.csv")
    write_json(dirs["metrics"] / "data_quality.json", metrics)

    report_path = dirs["docs"] / "DATA_QUALITY_REPORT.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_data_quality_report(metrics), encoding="utf-8")
    log.info("Pipeline complete. Processed files in %s", dirs["processed"])
    return metrics
