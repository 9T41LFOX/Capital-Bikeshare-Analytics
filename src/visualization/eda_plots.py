"""Static (Matplotlib/Seaborn) figures for the report. Interactive Plotly charts come with the dashboard.

Each function returns a Figure with title, axis labels, units and legend. The caller saves/closes it.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import config
from src.analysis import eda

sns.set_theme(style="whitegrid", context="notebook")
YEAR_COLORS = {2011: "#4C78A8", 2012: "#F58518"}


def fig_daily_trend(day: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12, 5))
    d = day.sort_values("dteday")
    ax.plot(d["dteday"], d["cnt"], color="#9ecae1", lw=1, label="Daily rentals")
    ax.plot(d["dteday"], d["cnt"].rolling(7, center=True).mean(), color="#08519c", lw=2, label="7-day rolling mean")
    lo, hi = d.loc[d["cnt"].idxmin()], d.loc[d["cnt"].idxmax()]
    ax.annotate(f"Lowest: {int(lo['cnt'])}\n{lo['dteday']:%Y-%m-%d}", (lo["dteday"], lo["cnt"]),
                xytext=(-95, 30), textcoords="offset points", arrowprops={"arrowstyle": "->"})
    ax.annotate(f"Highest: {int(hi['cnt'])}\n{hi['dteday']:%Y-%m-%d}", (hi["dteday"], hi["cnt"]),
                xytext=(-110, -10), textcoords="offset points", arrowprops={"arrowstyle": "->"})
    ax.set(title="Daily bike rentals, Washington D.C., 2011-2012", xlabel="Date", ylabel="Rentals per day (count)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def fig_hourly_profile(hour: pd.DataFrame) -> plt.Figure:
    prof = eda.hourly_profile_by_daytype(hour)
    fig, ax = plt.subplots(figsize=(11, 5))
    for daytype, g in prof.groupby("daytype"):
        ax.plot(g["hr"], g["mean_cnt"], marker="o", label=f"{daytype}")
    ax.set(title="Average rentals by hour of day and day type (observed hourly records)",
           xlabel="Hour of day (0-23)", ylabel="Mean rentals per observed hour (count)", xticks=range(0, 24, 2))
    ax.legend(title="Day type")
    fig.tight_layout()
    return fig


def fig_monthly_by_year(day: pd.DataFrame) -> plt.Figure:
    mp = eda.monthly_profile(day)
    fig, ax = plt.subplots(figsize=(11, 5))
    width = 0.4
    for i, (year, g) in enumerate(mp.groupby("year")):
        ax.bar(g["mnth"] + (i - 0.5) * width, g["mean_daily_cnt"], width, label=str(year), color=YEAR_COLORS[year])
    ax.set(title="Average daily rentals by month and year", xlabel="Month (1 = January)",
           ylabel="Mean rentals per day (count)", xticks=range(1, 13))
    ax.legend(title="Year")
    fig.tight_layout()
    return fig


def fig_weather_boxplot(day: pd.DataFrame) -> plt.Figure:
    counts = day["weather_label"].value_counts()
    order = sorted(day["weather_label"].unique())
    labels = {k: f"{k}\n(n = {counts[k]} days)" for k in order}
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=day.assign(w=day["weather_label"].map(labels)), x="w", y="cnt", order=[labels[k] for k in order],
                color="#9ecae1", ax=ax)
    ax.set(title="Daily rentals by weather situation", xlabel="Weather situation (Readme codes)",
           ylabel="Rentals per day (count)")
    fig.tight_layout()
    return fig


def fig_hour_weekday_heatmap(hour: pd.DataFrame) -> plt.Figure:
    m = eda.hour_weekday_matrix(hour)
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(m, cmap="YlOrRd", cbar_kws={"label": "Mean rentals per observed hour (count)"}, ax=ax)
    ax.set(title="Average hourly rentals by hour and weekday", xlabel="Weekday", ylabel="Hour of day (0-23)")
    fig.tight_layout()
    return fig


def fig_temp_scatter(day: pd.DataFrame) -> plt.Figure:
    corr = eda.temp_demand_correlation_by_year(day).set_index("scope")["pearson_r"]
    fig, ax = plt.subplots(figsize=(10, 6))
    for year, g in day.groupby("year"):
        ax.scatter(g["temp_c"], g["cnt"], s=22, alpha=0.6, color=YEAR_COLORS[year],
                   label=f"{year} (Pearson r = {corr[str(year)]:.2f})")
    ax.set(title=f"Daily rentals vs temperature (pooled r = {corr['pooled 2011-2012']:.2f})",
           xlabel="Temperature (degrees C = normalised temp x 41)", ylabel="Rentals per day (count)")
    ax.legend(title="Year")
    fig.tight_layout()
    return fig


def fig_correlation_heatmap(day: pd.DataFrame) -> plt.Figure:
    corr = eda.correlation_tables(day)["pearson"]
    fig, ax = plt.subplots(figsize=(8, 6.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax, cbar_kws={"label": "Pearson r"})
    ax.set_title("Correlation matrix, daily data (normalised weather variables and counts)")
    fig.tight_layout()
    return fig


def fig_user_types_by_hour(hour: pd.DataFrame) -> plt.Figure:
    prof = eda.hourly_profile_by_daytype(hour)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, daytype in zip(axes, ["Working day", "Weekend"]):
        g = prof[prof["daytype"] == daytype]
        ax.plot(g["hr"], g["mean_registered"], marker="o", label="Registered")
        ax.plot(g["hr"], g["mean_casual"], marker="s", label="Casual")
        ax.set(title=daytype, xlabel="Hour of day (0-23)", xticks=range(0, 24, 3))
    axes[0].set_ylabel("Mean rentals per observed hour (count)")
    axes[1].legend(title="User type")
    fig.suptitle("Registered vs casual rentals by hour")
    fig.tight_layout()
    return fig


def fig_absent_slots(absent: pd.DataFrame, runs: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    by_hour = absent.groupby("hr").size().reindex(range(24), fill_value=0)
    axes[0].bar(by_hour.index, by_hour.values, color="#e45756")
    axes[0].set(title="Absent hourly slots by hour of day", xlabel="Hour of day (0-23)",
                ylabel="Absent slots (count, 2011-2012 total)", xticks=range(0, 24, 3))
    by_date = absent.groupby("dteday").size()
    axes[1].vlines(by_date.index, 0, by_date.values, color="#e45756", lw=1.5)
    axes[1].set(title="Absent hourly slots per date", xlabel="Date", ylabel="Absent slots on that date (count)")
    for r in runs[runs["n_hours"] >= 12].itertuples():
        # A run can span two dates, so anchor the label on the tallest per-date bar inside the run.
        in_run = by_date[(by_date.index >= r.start.normalize()) & (by_date.index <= r.end.normalize())]
        axes[1].annotate(f"{r.n_hours}h run", (in_run.idxmax(), in_run.max()), xytext=(4, 4),
                         textcoords="offset points", fontsize=8)
    fig.suptitle(f"Where the {len(absent)} absent hourly slots occur")
    fig.tight_layout()
    return fig


FIGURE_BUILDERS = {
    "daily_demand_trend": ("day", fig_daily_trend),
    "hourly_profile_by_daytype": ("hour", fig_hourly_profile),
    "monthly_demand_by_year": ("day", fig_monthly_by_year),
    "weather_boxplot": ("day", fig_weather_boxplot),
    "hour_weekday_heatmap": ("hour", fig_hour_weekday_heatmap),
    "temperature_vs_demand": ("day", fig_temp_scatter),
    "correlation_heatmap": ("day", fig_correlation_heatmap),
    "registered_vs_casual_by_hour": ("hour", fig_user_types_by_hour),
}
