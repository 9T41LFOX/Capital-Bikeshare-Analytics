"""Run the full EDA: write tables, metrics and figures."""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from src import config
from src.analysis import eda
from src.data_processing import gap_analysis as ga
from src.io_utils import write_csv, write_json
from src.logging_config import get_logger
from src.visualization import eda_plots

log = get_logger(__name__)


def run_eda(save_figures: bool = True) -> dict[str, object]:
    day, hour = eda.load_processed()
    t = config.TABLES_DIR

    write_csv(eda.numeric_summary(day, eda.WEATHER_COLS + eda.COUNT_COLS), t / "eda_numeric_summary_day.csv")
    write_csv(eda.numeric_summary(hour, eda.WEATHER_COLS + eda.COUNT_COLS), t / "eda_numeric_summary_hour.csv")
    write_csv(eda.categorical_counts(day, ["season", "yr", "mnth", "holiday", "weekday", "workingday", "weathersit"]),
              t / "eda_categorical_counts_day.csv")
    write_csv(eda.hourly_profile(hour), t / "eda_hourly_profile.csv")
    write_csv(eda.hourly_profile_by_daytype(hour), t / "eda_hourly_profile_by_daytype.csv")
    write_csv(eda.hour_weekday_matrix(hour), t / "eda_hour_weekday_matrix.csv", index=True)
    write_csv(eda.monthly_profile(day), t / "eda_monthly_profile.csv")
    write_csv(eda.seasonal_profile(day), t / "eda_seasonal_profile.csv")
    write_csv(eda.weekday_profile(day), t / "eda_weekday_profile.csv")
    write_csv(eda.daytype_profile(day), t / "eda_daytype_profile.csv")
    write_csv(eda.weather_profile(day), t / "eda_weather_profile.csv")
    write_csv(eda.yearly_profile(day), t / "eda_yearly_profile.csv")
    for name, corr in eda.correlation_tables(day).items():
        write_csv(corr, t / f"eda_correlation_day_{name}.csv", index=True)
    for name, corr in eda.correlation_tables(hour).items():
        write_csv(corr, t / f"eda_correlation_hour_{name}.csv", index=True)
    write_csv(eda.temp_demand_correlation_by_year(day), t / "eda_temp_demand_correlation_by_year.csv")

    outliers = eda.daily_outliers(day)
    write_csv(outliers, t / "eda_outliers_daily.csv")
    write_csv(eda.hourly_outlier_summary(hour), t / "eda_outliers_hourly_summary.csv")
    summary = {"daily_outliers": eda.daily_outlier_summary(day, outliers)}
    findings = eda.key_findings(day, hour, summary["daily_outliers"])
    summary["findings"] = findings
    write_json(config.METRICS_DIR / "eda_summary.json", summary)
    (config.METRICS_DIR / "eda_findings.md").write_text(
        "# EDA findings (computed)\n\n" + "\n".join(f"- {f}" for f in findings) + "\n", encoding="utf-8")

    figures: list[str] = []
    if save_figures:
        absent = pd.read_csv(config.ABSENT_SLOTS_CSV, parse_dates=["dteday", "timestamp"])
        config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        data = {"day": day, "hour": hour}
        for name, (source, builder) in eda_plots.FIGURE_BUILDERS.items():
            fig = builder(data[source])
            path = config.FIGURES_DIR / f"{name}.png"
            fig.savefig(path, dpi=130)
            plt.close(fig)
            figures.append(path.name)
        fig = eda_plots.fig_absent_slots(absent, ga.absent_runs(absent))
        fig.savefig(config.FIGURES_DIR / "absent_hourly_slots.png", dpi=130)
        plt.close(fig)
        figures.append("absent_hourly_slots.png")
    summary["figures"] = figures
    log.info("EDA complete: %d figures", len(figures))
    return summary
