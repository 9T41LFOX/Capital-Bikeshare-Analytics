"""Static figures for the regression results (interactive Plotly versions come with the dashboard)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.evaluation import metrics as M


def _short(name: str) -> str:
    return (name.replace("Baseline: mean by hour x working day x season", "Baseline B2 (hr x workday x season)")
                .replace("Baseline: mean by hour x working day", "Baseline B1 (hr x workday)").replace("HistGradientBoosting", "HistGB"))


def fig_model_comparison(best: pd.DataFrame, holdout: pd.DataFrame, chosen: str) -> plt.Figure:
    h = holdout[holdout["scope"] == "all hold-out days"].set_index("model")["rmse"]
    d = best.set_index("model").join(h.rename("holdout_rmse")).sort_values("rmse_mean", ascending=False)
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.barh(y + 0.2, d["rmse_mean"], 0.4, xerr=d["rmse_std"], color="#9ecae1", label="Cross-validation (mean of 5 folds, bar = SD)", capsize=3)
    ax.barh(y - 0.2, d["holdout_rmse"], 0.4, color="#08519c", label="Hold-out Sep-Dec 2012 (scored once)")
    ax.set_yticks(y)
    ax.set_yticklabels([("* " if m == chosen else "") + _short(m) for m in d.index])
    ax.set(title="Model comparison: error in rentals per hour (RMSE; lower is better); * = selected by CV rule",
           xlabel="RMSE (rentals per hour)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def fig_actual_vs_predicted(preds: pd.DataFrame, chosen: str) -> plt.Figure:
    y, p = preds["actual"].to_numpy(), preds[chosen].to_numpy()
    fig, ax = plt.subplots(figsize=(7.5, 7))
    ax.scatter(p, y, s=8, alpha=0.3, color="#08519c")
    lim = max(y.max(), p.max()) * 1.03
    ax.plot([0, lim], [0, lim], color="#e45756", lw=1.5, label="Perfect prediction")
    ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="Predicted rentals per hour", ylabel="Actual rentals per hour",
           title=f"Hold-out: actual vs predicted ({_short(chosen)})\nR² = {M.r2(y, p):.3f}, MAE = {M.mae(y, p):.1f}, n = {len(y):,} hours")
    ax.legend(loc="upper left")
    fig.tight_layout()
    return fig


def fig_holdout_timeseries(preds: pd.DataFrame, chosen: str) -> plt.Figure:
    fig, axes = plt.subplots(2, 1, figsize=(13, 8))
    daily = preds.groupby("dteday").agg(actual=("actual", "sum"), pred=(chosen, "sum"))
    axes[0].plot(daily.index, daily["actual"], color="#08519c", label="Actual")
    axes[0].plot(daily.index, daily["pred"], color="#f58518", label="Predicted")
    lo, hi = (pd.Timestamp(d) for d in config.EVENT_WINDOW)
    axes[0].axvspan(lo, hi + pd.Timedelta(days=1), color="#e45756", alpha=0.2, label="Event window (reported separately)")
    axes[0].set(title="Hold-out: daily totals over observed hours", xlabel="Date", ylabel="Rentals per day (observed hours only)")
    axes[0].legend()
    a, b = (pd.Timestamp(d) for d in config.DETAIL_WINDOW)
    w = preds[(preds["dteday"] >= a) & (preds["dteday"] <= b)]
    axes[1].plot(w["datetime"], w["actual"], color="#08519c", marker=".", lw=1, label="Actual")
    axes[1].plot(w["datetime"], w[chosen], color="#f58518", marker=".", lw=1, label="Predicted")
    axes[1].set(title=f"Hourly detail, {a:%d %b} to {b:%d %b %Y}", xlabel="Date and hour", ylabel="Rentals per hour")
    axes[1].legend()
    fig.tight_layout()
    return fig


def fig_residuals(test: pd.DataFrame, preds: pd.DataFrame, chosen: str, by_hour: pd.DataFrame) -> plt.Figure:
    y, p = preds["actual"].to_numpy(), preds[chosen].to_numpy()
    resid = y - p
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    axes[0].hist(resid, bins=50, color="#9ecae1", edgecolor="white")
    axes[0].axvline(0, color="#e45756")
    axes[0].set(title=f"Residual distribution (mean = {resid.mean():+.1f})", xlabel="Residual = actual - predicted (rentals/hour)", ylabel="Hours")
    axes[1].scatter(p, resid, s=7, alpha=0.3, color="#08519c")
    bins = pd.qcut(p, 12, duplicates="drop")
    m = pd.DataFrame({"p": p, "r": resid}).groupby(bins, observed=True).mean()
    axes[1].plot(m["p"], m["r"], color="#e45756", lw=2, label="Mean residual by predicted-demand band")
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set(title="Residuals grow with predicted demand", xlabel="Predicted rentals per hour", ylabel="Residual (rentals/hour)")
    axes[1].legend()
    axes[2].bar(by_hour["hr"] - 0.2, by_hour["mae"], 0.4, color="#08519c", label="Selected model MAE")
    axes[2].bar(by_hour["hr"] + 0.2, by_hour["baseline_mae"], 0.4, color="#bdbdbd", label="Baseline B1 MAE")
    axes[2].set(title="Mean absolute error by hour of day", xlabel="Hour of day (0-23)", ylabel="MAE (rentals/hour)", xticks=range(0, 24, 3))
    axes[2].legend()
    fig.tight_layout()
    return fig


def fig_feature_importance(importance: pd.DataFrame) -> plt.Figure:
    d = importance.sort_values("rmse_increase")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = ["#e45756" if m.startswith("ablation") else "#08519c" for m in d["method"]]
    ax.barh(d["feature"], d["rmse_increase"], xerr=d["rmse_increase_std"].fillna(0), color=colors, capsize=3)
    ax.set(title="Feature importance: increase in hold-out RMSE when the feature is removed or shuffled",
           xlabel="Increase in RMSE (rentals per hour)")
    ax.text(0.98, 0.04, "Blue: permutation importance (10 repeats)\nRed (yr): ablation, because yr is constant in the hold-out",
            transform=ax.transAxes, ha="right", fontsize=9)
    fig.tight_layout()
    return fig


def save_all(test: pd.DataFrame, preds: pd.DataFrame, chosen: str, cv_summary: pd.DataFrame, best: pd.DataFrame,
             holdout: pd.DataFrame, importance: pd.DataFrame, group_tables: dict[str, pd.DataFrame], out_dir: Path) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    figs = {"regression_model_comparison": fig_model_comparison(best, holdout, chosen),
            "regression_actual_vs_predicted": fig_actual_vs_predicted(preds, chosen),
            "regression_holdout_timeseries": fig_holdout_timeseries(preds, chosen),
            "regression_residuals": fig_residuals(test, preds, chosen, group_tables["hour"]),
            "regression_feature_importance": fig_feature_importance(importance)}
    names = []
    for name, fig in figs.items():
        fig.savefig(out_dir / f"{name}.png", dpi=130)
        plt.close(fig)
        names.append(f"{name}.png")
    return names
