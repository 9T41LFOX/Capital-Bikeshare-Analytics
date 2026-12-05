"""Business KPIs, computed dynamically from the processed data (never hard-coded).

Primary KPIs
    1. Average daily rentals           2. Registered rental share           3. Peak-hour average demand
Supporting metrics are listed in `supporting_metrics`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

from src import config
from src.data_processing import gap_analysis as ga
from src.data_processing.loaders import HOUR_COLUMNS
from src.io_utils import write_csv, write_json


@dataclass
class KPI:
    kpi_id: str
    name: str
    value: float
    unit: str
    business_definition: str
    formula: str
    formula_latex: str
    source_columns: list[str]
    n: int
    interpretation: str
    dashboard_representation: str
    extra: dict[str, Any] = field(default_factory=dict)


def hourly_demand_table(hour: pd.DataFrame) -> pd.DataFrame:
    """Average demand at each hour = sum of observed rentals / number of observed records at that hour."""
    g = hour.groupby("hr")["cnt"]
    out = pd.DataFrame({"total_cnt": g.sum(), "n_observed": g.size()})
    out["mean_cnt"] = out["total_cnt"] / out["n_observed"]
    return out.reset_index()


def kpi_average_daily_rentals(day: pd.DataFrame) -> KPI:
    total, n = int(day["cnt"].sum()), len(day)
    value = total / n
    sd = float(day["cnt"].std())
    by_year = day.groupby("year")["cnt"].mean()
    interp = (f"Across {n} recorded days the service averaged {value:,.0f} rentals per day (SD {sd:,.0f}, "
              f"coefficient of variation {sd / value:.0%}). The average hides strong growth: {by_year[2011]:,.0f} per day in 2011 "
              f"versus {by_year[2012]:,.0f} in 2012, so a two-year average understates 2012 demand and overstates 2011 demand.")
    return KPI("kpi_1_avg_daily_rentals", "Average Daily Bike Rentals", value, "rentals/day",
               "Average number of rentals per recorded day: the baseline level of daily demand.",
               "Average Daily Rentals = Total Daily Rentals / Number of Recorded Days",
               r"\mathrm{ADR}=\frac{\sum_{d=1}^{N} cnt_d}{N}", ["day.cnt", "day.dteday"], n, interp,
               "KPI card on Executive Overview; reference line on the daily trend chart",
               {"total_rentals": total, "n_days": n, "std_daily": sd, "mean_by_year": by_year.to_dict()})


def kpi_registered_share(day: pd.DataFrame) -> KPI:
    reg, tot = int(day["registered"].sum()), int(day["cnt"].sum())
    value = reg / tot * 100
    by_year = day.groupby("year")[["registered", "cnt"]].sum()
    share_year = (by_year["registered"] / by_year["cnt"] * 100).to_dict()
    by_type = day.groupby("daytype")[["registered", "cnt"]].sum()
    share_type = (by_type["registered"] / by_type["cnt"] * 100).to_dict()
    interp = (f"{value:.1f}% of all rental transactions were made by registered users ({reg:,} of {tot:,}). "
              f"This is a share of rental transactions, not of unique customers. The share was {share_year[2011]:.1f}% in 2011 and "
              f"{share_year[2012]:.1f}% in 2012, and ranged from {min(share_type.values()):.1f}% to {max(share_type.values()):.1f}% "
              f"across day types ({', '.join(f'{k} {v:.1f}%' for k, v in sorted(share_type.items()))}).")
    return KPI("kpi_2_registered_share", "Registered Rental Share", value, "% of rentals",
               "Proportion of rental transactions made by registered members: indicates how much demand is habitual versus casual.",
               "Registered Rental Share (%) = (Total Registered Rentals / Total Rentals) x 100",
               r"\mathrm{RRS}=\frac{\sum_{d} registered_d}{\sum_{d} cnt_d}\times 100", ["day.registered", "day.cnt"], len(day), interp,
               "KPI card on Executive Overview; donut/bar in Demand Analysis",
               {"total_registered": reg, "total_rentals": tot, "share_by_year_pct": share_year, "share_by_daytype_pct": share_type})


def kpi_peak_hour(hour: pd.DataFrame, absent: pd.DataFrame | None = None, day: pd.DataFrame | None = None) -> KPI:
    n_days = len(day) if day is not None else int(hour["dteday"].nunique())
    table = hourly_demand_table(hour)
    peak = table.loc[table["mean_cnt"].idxmax()]
    h, value, n_obs = int(peak["hr"]), float(peak["mean_cnt"]), int(peak["n_observed"])
    prof = hour.groupby(["daytype", "hr"])["cnt"].mean()
    wd_peak, we_peak = int(prof["Working day"].idxmax()), int(prof["Weekend"].idxmax())
    extra: dict[str, Any] = {
        "peak_hour": h, "peak_mean": value, "n_observed_at_peak": n_obs, "n_absent_at_peak": n_days - n_obs,
        "peak_hour_working_day": wd_peak, "peak_mean_working_day": float(prof["Working day"].max()),
        "peak_hour_weekend": we_peak, "peak_mean_weekend": float(prof["Weekend"].max()),
        "min_observations_any_hour": int(table["n_observed"].min()), "max_observations_any_hour": int(table["n_observed"].max()),
    }
    sens = ""
    if absent is not None and day is not None:
        raw_hour = hour[HOUR_COLUMNS]
        grid = ga.build_zero_filled_grid(raw_hour, day, absent)
        cmp = ga.hourly_mean_comparison(raw_hour, grid)
        zf = cmp.loc[cmp["mean_zero_filled"].idxmax()]
        extra.update({"zero_filled_peak_hour": int(zf["hr"]), "zero_filled_peak_mean": float(zf["mean_zero_filled"])})
        same = "the same peak hour" if int(zf["hr"]) == h else "a different peak hour"
        sens = (f" Treating the {len(absent)} absent hourly slots as zero rentals gives {same} ({int(zf['hr'])}:00) "
                f"with {float(zf['mean_zero_filled']):.1f} rentals/hour.")
    interp = (f"Demand peaks at {h}:00, averaging {value:,.1f} rentals per hour (based on {n_obs} observed records; "
              f"{n_days - n_obs} of {n_days} days have no record for that hour). The peak depends on the day type: "
              f"{wd_peak}:00 on working days ({extra['peak_mean_working_day']:,.0f} rentals/hour) versus {we_peak}:00 on weekend days "
              f"({extra['peak_mean_weekend']:,.0f}).{sens}")
    return KPI("kpi_3_peak_hour_demand", "Peak-Hour Average Demand", value, "rentals/hour",
               "The hour of day with the highest average demand, and that demand: where operational readiness matters most.",
               "Average Demand at Hour h = Sum of Observed Rentals at Hour h / Number of Observed Records at Hour h; peak = argmax over h",
               r"\bar{c}_h=\frac{1}{n_h}\sum_{i:\,hr_i=h} cnt_i,\qquad h^{*}=\arg\max_h \bar{c}_h",
               ["hour.hr", "hour.cnt"], int(len(hour)), interp,
               "KPI card on Executive Overview (hour and demand, with observation count); highlighted bar in the hourly chart", extra)


def supporting_metrics(day: pd.DataFrame, hour: pd.DataFrame, absent: pd.DataFrame | None = None) -> list[dict[str, Any]]:
    wk = day[day["is_weekend"] == 1]["cnt"]
    wd = day[day["workingday"] == 1]["cnt"]
    nw = day[day["workingday"] == 0]["cnt"]
    peak_day, low_day = day.loc[day["cnt"].idxmax()], day.loc[day["cnt"].idxmin()]
    n_slots = len(day) * 24
    rows = [
        ("total_rentals", "Total historical rental volume", int(day["cnt"].sum()), "rentals", "Sum of cnt over all days"),
        ("total_casual", "Total casual rentals", int(day["casual"].sum()), "rentals", "Sum of casual"),
        ("total_registered", "Total registered rentals", int(day["registered"].sum()), "rentals", "Sum of registered"),
        ("avg_hourly_observed", "Average hourly rentals (observed records)", float(hour["cnt"].mean()), "rentals/hour",
         f"Sum of cnt / {len(hour):,} observed hourly records"),
        ("avg_hourly_all_slots", "Average hourly rentals (all possible slots)", float(day["cnt"].sum() / n_slots), "rentals/hour",
         f"Sum of cnt / {n_slots:,} possible hourly slots (assumes absent slots = 0 rentals)"),
        ("avg_weekend_daily", "Average weekend demand (Saturday and Sunday)", float(wk.mean()), "rentals/day", f"Mean daily cnt over {len(wk)} weekend days"),
        ("avg_working_daily", "Average working-day demand", float(wd.mean()), "rentals/day", f"Mean daily cnt over {len(wd)} working days"),
        ("avg_nonworking_daily", "Average non-working-day demand (weekends and holidays)", float(nw.mean()), "rentals/day",
         f"Mean daily cnt over {len(nw)} non-working days"),
        ("peak_daily", f"Peak daily rental demand ({peak_day['dteday']:%Y-%m-%d})", int(peak_day["cnt"]), "rentals/day", "Maximum daily cnt"),
        ("lowest_daily", f"Lowest daily rental demand ({low_day['dteday']:%Y-%m-%d})", int(low_day["cnt"]), "rentals/day", "Minimum daily cnt"),
    ]
    return [{"metric_id": a, "name": b, "value": c, "unit": d, "calculation": e} for a, b, c, d, e in rows]


def compute_all(day: pd.DataFrame, hour: pd.DataFrame, absent: pd.DataFrame | None = None) -> dict[str, Any]:
    primary = [kpi_average_daily_rentals(day), kpi_registered_share(day), kpi_peak_hour(hour, absent, day)]
    return {
        "primary": [asdict(k) for k in primary],
        "supporting": supporting_metrics(day, hour, absent),
        "hourly_demand_table": hourly_demand_table(hour),
    }


def render_kpi_definitions(result: dict[str, Any]) -> str:
    L: list[str] = ["# KPI Definitions\n", "*Generated by `python main.py kpis` from the processed data; every value is computed.*\n",
                    "Data basis: Capital Bikeshare, Washington D.C., 2011-2012 (historical sample, not current demand).\n"]
    for i, k in enumerate(result["primary"], 1):
        v = k["value"]
        L += [f"## KPI {i}: {k['name']}\n", f"**Business definition.** {k['business_definition']}\n",
              f"**Formula.** {k['formula']}\n", f"$$ {k['formula_latex']} $$\n",
              f"**Source columns.** {', '.join(f'`{c}`' for c in k['source_columns'])}\n",
              f"**Calculated result.** **{v:,.2f} {k['unit']}** (n = {k['n']:,})\n",
              f"**Interpretation.** {k['interpretation']}\n", f"**Dashboard representation.** {k['dashboard_representation']}\n"]
    L += ["## Supporting metrics\n", "| Metric | Value | Unit | Calculation |", "|---|---|---|---|"]
    for m in result["supporting"]:
        val = f"{m['value']:,.2f}" if isinstance(m["value"], float) else f"{m['value']:,}"
        L.append(f"| {m['name']} | {val} | {m['unit']} | {m['calculation']} |")
    L.append("")
    L += ["## Notes\n", "- Hourly KPIs use observed records only; 165 hourly slots are absent from `hour.csv` (see `DATA_QUALITY_REPORT.md`).",
          "- KPIs describe the 2011-2012 sample; they are not benchmarks and not forecasts.\n"]
    return "\n".join(L)


def run_kpis(day: pd.DataFrame, hour: pd.DataFrame, absent: pd.DataFrame | None = None) -> dict[str, Any]:
    result = compute_all(day, hour, absent)
    yearly = day.groupby("year").agg(avg_daily_rentals=("cnt", "mean"), total_rentals=("cnt", "sum"),
                                     registered=("registered", "sum")).reset_index()
    yearly["registered_share_pct"] = yearly["registered"] / yearly["total_rentals"] * 100
    result["by_year"] = yearly.drop(columns="registered")

    flat = [{"kpi_id": k["kpi_id"], "name": k["name"], "value": k["value"], "unit": k["unit"], "formula": k["formula"],
             "source_columns": "; ".join(k["source_columns"]), "n": k["n"]} for k in result["primary"]]
    flat += [{"kpi_id": m["metric_id"], "name": m["name"], "value": m["value"], "unit": m["unit"],
              "formula": m["calculation"], "source_columns": "", "n": ""} for m in result["supporting"]]
    write_csv(pd.DataFrame(flat), config.TABLES_DIR / "kpis.csv")
    write_csv(result["hourly_demand_table"], config.TABLES_DIR / "kpi_hourly_average_demand.csv")
    write_csv(result["by_year"], config.TABLES_DIR / "kpi_by_year.csv")
    write_json(config.METRICS_DIR / "kpis.json", {"primary": result["primary"], "supporting": result["supporting"]})
    config.DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (config.DOCS_DIR / "KPI_DEFINITIONS.md").write_text(render_kpi_definitions(result), encoding="utf-8")
    return result
