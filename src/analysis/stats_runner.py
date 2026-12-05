"""Run descriptive statistics, inferential tests and write all tables, figures and documentation."""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from src import config
from src.analysis import descriptive as desc
from src.analysis import eda, inference as inf
from src.analysis import kpis
from src.analysis.stats_report import render_statistical_methods
from src.io_utils import write_csv, write_json
from src.logging_config import get_logger
from src.visualization import stats_plots

log = get_logger(__name__)


def _load_absent() -> pd.DataFrame:
    return pd.read_csv(config.ABSENT_SLOTS_CSV, parse_dates=["dteday", "timestamp"])


def run_kpi_pipeline() -> dict:
    day, hour = eda.load_processed()
    return kpis.run_kpis(day, hour, _load_absent())


def run_stats(save_figures: bool = True) -> dict:
    day, hour = eda.load_processed()
    t = config.TABLES_DIR

    desc_day = desc.descriptive_table(day, ["cnt", "casual", "registered", "temp_c", "atemp_c", "hum_pct", "windspeed_x67"])
    desc_hour = desc.descriptive_table(hour, ["cnt", "casual", "registered", "temp_c", "hum_pct", "windspeed_x67"])
    modes = desc.categorical_modes(day, ["season", "weathersit", "workingday", "holiday", "weekday", "mnth"])
    freq_daily = desc.frequency_distribution(day["cnt"], desc.DAILY_CNT_EDGES, [f"{a}-{a + 999}" for a in desc.DAILY_CNT_EDGES[:-1]])
    freq_hourly = desc.frequency_distribution(hour["cnt"], desc.HOURLY_CNT_EDGES, desc.HOURLY_CNT_LABELS)
    for name, df in {"descriptive_day": desc_day, "descriptive_hour": desc_hour, "categorical_modes": modes,
                     "frequency_daily_cnt": freq_daily, "frequency_hourly_cnt": freq_hourly}.items():
        write_csv(df, t / f"{name}.csv")
    for by in ["daytype", "season_label", "weather_label", "year"]:
        write_csv(desc.group_descriptives(day, by, "cnt"), t / f"group_descriptives_cnt_by_{by}.csv")

    results = inf.run_all_tests(day)
    write_csv(inf.results_table(results), t / "inferential_results.csv")
    write_csv(inf.weather_by_season_table(day), t / "weather_by_season.csv")
    for r in results:
        if "posthoc" in r.details:
            write_csv(pd.DataFrame(r.details["posthoc"]), t / f"posthoc_{r.test_id.split('_')[0]}.csv")
    write_json(config.METRICS_DIR / "inferential_results.json", [r.to_dict() for r in results])

    config.DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (config.DOCS_DIR / "STATISTICAL_METHODS.md").write_text(
        render_statistical_methods(desc_day, desc_hour, modes, freq_daily, results), encoding="utf-8")

    figures: list[str] = []
    if save_figures:
        config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        for name, builder in stats_plots.STATS_FIGURES.items():
            fig = builder(day)
            fig.savefig(config.FIGURES_DIR / f"{name}.png", dpi=130)
            plt.close(fig)
            figures.append(f"{name}.png")
    log.info("Statistics complete: %d tests, %d figures", len(results), len(figures))
    return {"results": results, "figures": figures}
