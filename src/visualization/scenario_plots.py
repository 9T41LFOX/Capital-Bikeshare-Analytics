"""Static figures for sensitivity analysis and business scenarios (interactive Plotly versions come with the dashboard)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEASON_ORDER = ["Summer", "Winter"]
COLORS = {1: "#4c78a8", 2: "#f58518", 3: "#e45756"}
WEATHER_NAME = {1: "1 clear", 2: "2 mist/cloudy", 3: "3 light snow/rain"}


def fig_scenarios(scen: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    for ax, name in zip(axes, SEASON_ORDER):
        d = scen[(scen["season_name"] == name) & (scen["group"] != "baseline")].iloc[::-1]
        y = np.arange(len(d))
        ax.barh(y, d["pct_change"], color=["#e45756" if v < 0 else "#54a24b" for v in d["pct_change"]], alpha=0.85)
        ax.errorbar((d["pct_min_across_models"] + d["pct_max_across_models"]) / 2, y, xerr=[(d["pct_max_across_models"] - d["pct_min_across_models"]) / 2] * 2,
                    fmt="none", ecolor="black", capsize=3, lw=1, label="Range across 3 model families")
        ax.axvline(0, color="black", lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(d["scenario"])
        ax.set(title=f"{name} working day: baseline {d['baseline_daily'].iloc[0]:,.0f} rentals/day", xlabel="Change in model-implied daily demand (%)")
        ax.legend(loc="lower right", fontsize=8)
    fig.suptitle("What-if analysis: how the model's predicted daily demand responds to changed weather (model-based, not causal)")
    fig.tight_layout()
    return fig


def fig_heatmaps(g_tw: pd.DataFrame, g_th: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), constrained_layout=True)
    for j, name in enumerate(SEASON_ORDER):
        for i, (g, col, lab, title) in enumerate([(g_tw, "weather_code", "Weather situation code", "Temperature x weather"),
                                                  (g_th, "dhum_pp", "Humidity change (percentage points)", "Temperature x humidity")]):
            m = g[g["season_name"] == name].pivot(index="dtemp_c", columns=col, values="pct_change").sort_index(ascending=False)
            ax = axes[i, j]
            im = ax.imshow(m.values, cmap="RdYlGn", vmin=-45, vmax=45, aspect="auto")
            ax.set_xticks(range(len(m.columns)))
            ax.set_xticklabels(m.columns)
            ax.set_yticks(range(len(m.index)))
            ax.set_yticklabels([f"{v:+d}" for v in m.index])
            for (r, c), v in np.ndenumerate(m.values):
                ax.text(c, r, f"{v:+.0f}%", ha="center", va="center", fontsize=9)
            ax.set(title=f"{name}: {title}", xlabel=lab, ylabel="Temperature change (C)")
    fig.colorbar(im, ax=axes, shrink=0.6, label="Change in daily demand (%)")
    fig.suptitle("Combined parameter changes: % change in model-implied daily demand versus the clear-weather baseline")
    return fig


def fig_curves(curve: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=False)
    for ax, name in zip(axes, SEASON_ORDER):
        for code, g in curve[curve["season_name"] == name].groupby("weather_code"):
            ax.plot(g["mean_temp_c"], g["daily"], color=COLORS[code], lw=2, label=WEATHER_NAME[code])
        ax.set(title=f"{name} working day", xlabel="Mean daily temperature after shift (degrees C)", ylabel="Model-implied rentals per day")
        ax.legend(title="Weather situation")
    fig.suptitle("Response curves: demand versus temperature, other inputs held at the baseline day (ceteris paribus)")
    fig.tight_layout()
    return fig


def save_sensitivity(scen, g_tw, g_th, curve, out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    figs = {"sensitivity_scenarios": fig_scenarios(scen), "sensitivity_heatmaps": fig_heatmaps(g_tw, g_th), "sensitivity_response_curves": fig_curves(curve)}
    names = []
    for name, fig in figs.items():
        fig.savefig(out_dir / f"{name}.png", dpi=130)
        plt.close(fig)
        names.append(f"{name}.png")
    return names


STRAT_COLORS = {"A1 historical weekday average": "#4c78a8", "A2 same month last year": "#72b7b2", "B forecast-informed": "#f58518"}


def fig_tradeoff(curve: pd.DataFrame, required: pd.DataFrame, level: float) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    for name, g in curve.groupby("strategy", sort=False):
        axes[0].plot(g["coverage"] * 100, g["mean_excess"], color=STRAT_COLORS[name], lw=2, label=name)
        axes[1].plot(g["coverage"] * 100, g["mean_shortfall"], color=STRAT_COLORS[name], lw=2, label=name)
    for t in (80, 90, 95):
        for ax in axes:
            ax.axvline(t, color="grey", ls=":", lw=0.8)
    axes[0].set(title="Over-preparation: average readiness above actual demand", xlabel="Days whose demand was fully covered (%)", ylabel="Mean excess (rentals per day)")
    axes[1].set(title="Under-preparation: average unmet demand", xlabel="Days whose demand was fully covered (%)", ylabel="Mean shortfall (rentals per day)")
    axes[0].legend()
    fig.suptitle("Trade-off between strategies at the same coverage: each curve is one strategy with buffers from 0% to +150% (lower is better)")
    fig.tight_layout()
    return fig


def fig_required_buffer(required: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    targets = sorted(required["target_coverage"].unique())
    w, x = 0.26, np.arange(len(targets))
    for i, (name, g) in enumerate(required.groupby("strategy", sort=False)):
        g = g.sort_values("target_coverage")
        for ax, col, ylab in [(axes[0], "buffer_needed", "Buffer needed (uplift on the plan)"), (axes[1], "mean_excess", "Mean excess at that buffer (rentals per day)")]:
            vals = g[col].to_numpy() * (100 if col == "buffer_needed" else 1)
            bars = ax.bar(x + (i - 1) * w, np.nan_to_num(vals), w, color=STRAT_COLORS[name], label=name)
            for xi, v in zip(x + (i - 1) * w, vals):
                if np.isnan(v):
                    ax.text(xi, 2, "not\nreachable", ha="center", fontsize=7, rotation=90)
            ax.set_ylabel(ylab + (" (%)" if col == "buffer_needed" else ""))
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([f"{int(t * 100)}% of days" for t in targets])
        ax.set_xlabel("Coverage target")
    axes[0].legend(fontsize=8)
    axes[0].set_title("Uplift needed to reach each coverage target")
    axes[1].set_title("Cost of that uplift in over-preparation")
    fig.tight_layout()
    return fig


def fig_backtest_example(frame: pd.DataFrame, buffers: dict[str, float]) -> plt.Figure:
    origins = np.sort(frame["origin_index"].unique())
    g = frame[frame["origin_index"] == origins[len(origins) // 2]]
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(g["date"], g["actual"], color="black", lw=2, label="Actual demand")
    for name, col in (("A1 historical weekday average", "plan_A1"), ("A2 same month last year", "plan_A2"), ("B forecast-informed", "plan_B")):
        b = buffers[name]
        ax.plot(g["date"], g[col] * (1 + b), color=STRAT_COLORS[name], lw=1.8, ls="-" if col == "plan_B" else "--",
                label=f"{name}" + (f" (+{b:.0%} buffer)" if b else ""))
    ax.set(title=f"One backtest window (planned {g['train_end'].iloc[0]:%d %b %Y}, 30 days): plans versus what happened", xlabel="Date", ylabel="Rentals per day")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def save_strategy_figures(frame, curve, required, buffers, out_dir: Path, level: float) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    figs = {"scenario_tradeoff": fig_tradeoff(curve, required, level), "scenario_required_buffer": fig_required_buffer(required),
            "scenario_backtest_example": fig_backtest_example(frame, buffers)}
    names = []
    for name, fig in figs.items():
        fig.savefig(out_dir / f"{name}.png", dpi=130)
        plt.close(fig)
        names.append(f"{name}.png")
    return names
