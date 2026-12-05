"""Static figures for the forecasting study (interactive Plotly versions come with the dashboard)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config


def _short(name: str) -> str:
    return (name.replace("Seasonal naive (same weekday last week)", "Seasonal naive").replace("Seasonal average (last 4 same weekdays)", "Seasonal avg (4 wk)")
                .replace("Annual seasonal naive x year-over-year growth", "Annual naive x growth").replace(" on log scale", " (log)"))


def fig_model_comparison(summary: pd.DataFrame, metrics: pd.DataFrame, chosen: str) -> plt.Figure:
    pv = metrics.pivot(index="model", columns="horizon", values="mase").loc[summary["model"][::-1]]
    fig, ax = plt.subplots(figsize=(11, 6))
    y, w = np.arange(len(pv)), 0.27
    for i, (h, col) in enumerate(zip(pv.columns, ["#9ecae1", "#4292c6", "#08519c"])):
        ax.barh(y + (i - 1) * w, pv[h], w, color=col, label=f"{h}-day horizon")
    ax.axvline(1.0, color="#e45756", ls="--", lw=1, label="MASE = 1 (in-sample seasonal naive)")
    ax.set_yticks(y)
    ax.set_yticklabels([("* " if m == chosen else "") + _short(m) for m in pv.index])
    ax.set(title="Walk-forward forecast error by model and horizon (MASE, lower is better); * = selected",
           xlabel="Mean absolute scaled error (MASE)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def fig_validation_examples(fc: pd.DataFrame, chosen: str) -> plt.Figure:
    g = fc[fc["model"] == chosen]
    origins = np.sort(g["origin_index"].unique())
    picks = [origins[0], origins[len(origins) // 2], origins[-1]]
    base = fc[fc["model"].str.startswith("Seasonal naive")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)
    for ax, T in zip(axes, picks):
        a, b = g[g["origin_index"] == T], base[base["origin_index"] == T]
        ax.plot(a["date"], a["actual"], color="black", lw=1.8, label="Actual")
        ax.plot(a["date"], a["forecast"], color="#f58518", lw=1.8, label=_short(chosen))
        if len(b):
            ax.plot(b["date"], b["forecast"], color="#4c78a8", lw=1, ls="--", label="Seasonal naive")
        if a["lower95"].notna().any():
            ax.fill_between(a["date"], a["lower95"], a["upper95"], color="#f58518", alpha=0.15, label="Model 95% interval")
        ax.set(title=f"Forecast made after {a['train_end'].iloc[0]:%d %b %Y}", xlabel="Date")
        ax.tick_params(axis="x", rotation=30)
    axes[0].set_ylabel("Rentals per day")
    axes[0].legend(fontsize=8)
    fig.suptitle("Validation forecasts (made only from earlier data) versus what actually happened")
    fig.tight_layout()
    return fig


def fig_error_by_step(steps: pd.DataFrame, summary: pd.DataFrame, chosen: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for model in summary["model"]:
        d = steps[steps["model"] == model]
        ax.plot(d["h"], d["mae"], lw=2.5 if model == chosen else 1.2, label=_short(model) + (" (selected)" if model == chosen else ""))
    ax.set(title="Forecast error grows with the horizon", xlabel="Days ahead (h)", ylabel="Mean absolute error (rentals per day)")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    return fig


def fig_future(series: pd.Series, future: pd.DataFrame, chosen: str, future_all: pd.DataFrame | None = None, reliability: dict | None = None) -> plt.Figure:
    hist = series.iloc[-120:]
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.plot(hist.index, hist.values, color="black", lw=1.5, label="Historical actual (Sep-Dec 2012)")
    ax.axvline(series.index[-1], color="grey", ls=":", lw=1)
    ax.text(series.index[-1], ax.get_ylim()[1] * 0.97, " forecast starts", fontsize=9, va="top")
    if future_all is not None:
        others = [c for c in future_all.columns if c not in ("date", "h", chosen)]
        for i, c in enumerate(others):
            ax.plot(future_all["date"], future_all[c], color="grey", lw=0.9, alpha=0.65, label="Other models' projections (spread)" if i == 0 else None)
    ax.plot(future["date"], future["forecast"], color="#f58518", lw=2, marker="o", ms=3, label=f"Projection: {_short(chosen)}")
    ax.fill_between(future["date"], future["calibrated_lower95"], future["calibrated_upper95"], color="#f58518", alpha=0.15, label="Backtest-calibrated 95% band")
    ax.fill_between(future["date"], future["calibrated_lower80"], future["calibrated_upper80"], color="#f58518", alpha=0.30, label="Backtest-calibrated 80% band")
    if future["model_lower95"].notna().any():
        ax.plot(future["date"], future["model_lower95"], color="#4c78a8", lw=1, ls="--", label="Model-based 95% interval")
        ax.plot(future["date"], future["model_upper95"], color="#4c78a8", lw=1, ls="--")
    ax.set(title="30-day projection from the end of the 2011-2012 data (model-generated, not real-time demand)",
           xlabel="Date", ylabel="Rentals per day")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    if reliability and reliability.get("flag"):
        fig.subplots_adjust(bottom=0.20)
        fig.text(0.5, 0.02, "CAUTION: the forecast origin follows a holiday slump, so level-based projections are probably too low.", ha="center", fontsize=10,
                 color="#b30000", bbox={"boxstyle": "round", "fc": "#fff3f3", "ec": "#b30000"})
    return fig


def fig_diagnostics(diag: dict) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    st = diag["strengths"]
    axes[0].bar(["Trend", "Weekly seasonality"], [st["trend_strength"], st["weekly_seasonal_strength"]], color=["#08519c", "#9ecae1"])
    axes[0].set(title="Strength of trend and weekly pattern (0-1)", ylabel="Strength", ylim=(0, 1))
    wi = diag["weekday_index"]
    axes[1].bar(wi["weekday"].astype(str).str[:3], wi["index_mean"], yerr=wi["index_sd"], color="#9ecae1", capsize=3)
    axes[1].axhline(1, color="#e45756", lw=1)
    axes[1].set(title="Weekday index (1 = average day; bars = day-to-day SD)", ylabel="Ratio to centred 7-day mean")
    ac = diag["acf"]
    axes[2].plot(ac["lag"], ac["log_diff1"], marker="o", ms=3, label="First difference of log(cnt)")
    axes[2].plot(ac["lag"], ac["log_diff1_diff7"], marker="s", ms=3, label="Plus weekly difference")
    axes[2].axhline(0, color="black", lw=0.8)
    axes[2].set(title="Autocorrelation after differencing", xlabel="Lag (days)", ylabel="Autocorrelation")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    return fig


def save_all(series, fc, metrics, summary, steps, future, chosen, diag, out_dir: Path, future_all=None, reliability=None) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    figs = {"forecast_model_comparison": fig_model_comparison(summary, metrics, chosen), "forecast_validation_examples": fig_validation_examples(fc, chosen),
            "forecast_error_by_step": fig_error_by_step(steps, summary, chosen), "forecast_future_projection": fig_future(series, future, chosen, future_all, reliability),
            "forecast_diagnostics": fig_diagnostics(diag)}
    names = []
    for name, fig in figs.items():
        fig.savefig(out_dir / f"{name}.png", dpi=130)
        plt.close(fig)
        names.append(f"{name}.png")
    return names
