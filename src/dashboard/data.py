"""Dashboard data layer: loads the results saved by the pipeline commands. Nothing is computed or invented here.

If an artifact is missing, MissingArtifact says which command creates it, so the dashboard shows an explanation instead of
fabricated numbers.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src import config

COMMANDS: list[tuple[str, str]] = [
    ("day_clean", "process-data"), ("hour_clean", "process-data"), ("absent_hourly", "process-data"), ("data_quality", "process-data"), ("gap_", "process-data"),
    ("hourly_mean_observed", "process-data"), ("reconciliation", "process-data"), ("validation_checks", "process-data"),
    ("eda_", "eda"), ("descriptive_", "stats"), ("categorical_modes", "stats"), ("frequency_", "stats"), ("group_descriptives", "stats"),
    ("inferential", "stats"), ("posthoc", "stats"), ("weather_by_season", "stats"), ("kpi", "kpis"),
    ("regression_", "train-regression"), ("forecast_", "forecast"), ("sensitivity_", "sensitivity"), ("scenario_", "scenarios")]


class MissingArtifact(FileNotFoundError):
    """A saved result the dashboard needs does not exist yet."""

    def __init__(self, path: Path, command: str):
        self.path, self.command = path, command
        super().__init__(f"{path.name} was not found. Create it with:  python main.py {command}")


def command_for(path: Path) -> str:
    name = path.name
    if path.suffix == ".joblib":
        return "train-regression"
    for prefix, cmd in COMMANDS:
        if name.startswith(prefix):
            return cmd
    return "process-data"


class Store:
    """Reads saved artifacts from a project root (default: this project)."""

    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root else config.PROJECT_ROOT
        self.processed = self.root / "data" / "processed"
        self.tables = self.root / "reports" / "tables"
        self.results = self.root / "reports" / "model_results"
        self.metrics = self.root / "reports" / "metrics"
        self.models = self.root / "models"

    # ---- generic readers --------------------------------------------------------------------
    def _csv(self, path: Path, **kw) -> pd.DataFrame:
        if not path.exists():
            raise MissingArtifact(path, command_for(path))
        return pd.read_csv(path, **kw)

    def _json(self, path: Path) -> Any:
        if not path.exists():
            raise MissingArtifact(path, command_for(path))
        return json.loads(path.read_text(encoding="utf-8"))

    def table(self, name: str, **kw) -> pd.DataFrame:
        return self._csv(self.tables / f"{name}.csv", **kw)

    def result(self, name: str, **kw) -> pd.DataFrame:
        return self._csv(self.results / f"{name}.csv", **kw)

    def metric(self, name: str) -> Any:
        return self._json(self.metrics / f"{name}.json")

    # ---- processed data ---------------------------------------------------------------------
    def day(self) -> pd.DataFrame:
        return self._csv(self.processed / "day_clean.csv", parse_dates=["dteday"])

    def hour(self) -> pd.DataFrame:
        return self._csv(self.processed / "hour_clean.csv", parse_dates=["dteday", "datetime"])

    def absent_slots(self) -> pd.DataFrame:
        return self._csv(self.processed / "absent_hourly_slots.csv", parse_dates=["dteday", "timestamp"])

    def eda_findings(self) -> list[str]:
        p = self.metrics / "eda_findings.md"
        if not p.exists():
            raise MissingArtifact(p, "eda")
        return [ln[2:].strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.startswith("- ")]

    # ---- regression -------------------------------------------------------------------------
    def regression_predictions(self) -> pd.DataFrame:
        return self.result("regression_holdout_predictions", parse_dates=["datetime", "dteday"])

    def regression_ranges(self) -> dict:
        return self._json(self.results / "regression_feature_ranges.json")

    def regression_model_path(self) -> Path:
        p = self.models / config.REGRESSION_MODEL_FILE.name
        if not p.exists():
            raise MissingArtifact(p, "train-regression")
        return p

    def regression_model(self):
        import joblib
        return joblib.load(self.regression_model_path())

    # ---- forecasting ------------------------------------------------------------------------
    def forecast_validation(self) -> pd.DataFrame:
        return self.result("forecast_validation_forecasts", parse_dates=["train_end", "date"])

    def forecast_future_selected(self) -> pd.DataFrame:
        return self.result("forecast_future_selected", parse_dates=["date"])

    def forecast_future_all(self) -> pd.DataFrame:
        return self.result("forecast_future_all_models", parse_dates=["date"])

    def forecast_stress(self) -> pd.DataFrame:
        return self.result("forecast_stress_test_post_holiday")

    # ---- status -----------------------------------------------------------------------------
    def required_artifacts(self) -> dict[str, Path]:
        return {
            "Processed daily data": self.processed / "day_clean.csv", "Processed hourly data": self.processed / "hour_clean.csv",
            "Data-quality metrics": self.metrics / "data_quality.json", "EDA tables": self.tables / "eda_hourly_profile.csv",
            "KPIs": self.metrics / "kpis.json", "Statistical results": self.tables / "inferential_results.csv",
            "Regression results": self.metrics / "regression_metrics.json", "Regression model": self.models / config.REGRESSION_MODEL_FILE.name,
            "Forecast results": self.metrics / "forecast_metrics.json", "Forecast projection": self.results / "forecast_future_selected.csv",
            "Sensitivity tables": self.tables / "sensitivity_scenarios.csv", "Scenario comparison": self.metrics / "scenario_summary.json"}

    def status(self) -> pd.DataFrame:
        rows = []
        for label, path in self.required_artifacts().items():
            rows.append({"result": label, "available": path.exists(), "created by": f"python main.py {command_for(path)}",
                         "last updated": pd.Timestamp(path.stat().st_mtime, unit="s").strftime("%Y-%m-%d %H:%M") if path.exists() else ""})
        return pd.DataFrame(rows)

    def stamp(self) -> float:
        """Modification time of the newest saved result: used to refresh cached data when a command is re-run."""
        times = [p.stat().st_mtime for p in self.required_artifacts().values() if p.exists()]
        return max(times) if times else 0.0
