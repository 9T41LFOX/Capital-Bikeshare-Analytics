"""Investigation of the absent hourly time slots in hour.csv.

Principle: an absent slot is NEVER silently treated as zero. This module (1) locates every
absent slot, (2) characterises the pattern, (3) tests how consistent the pattern is with the
hypothesis "hours with no rentals are simply not written to the file", and (4) builds a clearly
labelled zero-filled grid used only for sensitivity checks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HOURS_PER_DAY = 24
OVERNIGHT_HOURS = range(0, 6)


def expected_slots(day: pd.DataFrame) -> pd.DataFrame:
    """Complete (date x hour) grid implied by the daily calendar."""
    dates = pd.DatetimeIndex(day["dteday"]).sort_values()
    return pd.MultiIndex.from_product([dates, range(HOURS_PER_DAY)], names=["dteday", "hr"]).to_frame(index=False)


def find_absent_slots(hour: pd.DataFrame, day: pd.DataFrame) -> pd.DataFrame:
    """Return every (dteday, hr) slot that exists in the calendar but not in hour.csv."""
    merged = expected_slots(day).merge(hour[["dteday", "hr"]], on=["dteday", "hr"], how="left", indicator=True)
    absent = merged.loc[merged["_merge"] == "left_only", ["dteday", "hr"]].copy()
    absent["timestamp"] = absent["dteday"] + pd.to_timedelta(absent["hr"], unit="h")
    return absent.sort_values("timestamp").reset_index(drop=True)


def absent_runs(absent: pd.DataFrame) -> pd.DataFrame:
    """Group absent slots into runs of consecutive hours (runs may cross midnight)."""
    if absent.empty:
        return pd.DataFrame(columns=["run_id", "start", "end", "n_hours", "category"])
    a = absent.sort_values("timestamp")
    run_key = (a["timestamp"].diff() != pd.Timedelta(hours=1)).cumsum()
    runs = a.groupby(run_key).agg(start=("timestamp", "min"), end=("timestamp", "max"),
                                  n_hours=("timestamp", "size")).reset_index(drop=True)
    runs.insert(0, "run_id", np.arange(1, len(runs) + 1))
    runs["category"] = np.select([runs["n_hours"] <= 2, runs["n_hours"] <= 5],
                                 ["short (1-2h)", "medium (3-5h)"], default="extended (6h+)")
    return runs


def gap_by_hour(absent: pd.DataFrame) -> pd.DataFrame:
    counts = absent.groupby("hr").size().reindex(range(HOURS_PER_DAY), fill_value=0)
    return counts.rename("n_absent").rename_axis("hr").reset_index()


def gap_by_date(absent: pd.DataFrame, day: pd.DataFrame) -> pd.DataFrame:
    counts = absent.groupby("dteday").size().rename("n_absent").reset_index()
    return counts.merge(day[["dteday", "cnt", "weathersit"]].rename(columns={"cnt": "daily_cnt"}), on="dteday")


def gap_context_evidence(hour: pd.DataFrame, day: pd.DataFrame, absent: pd.DataFrame,
                         runs: pd.DataFrame) -> dict[str, object]:
    """Quantify how consistent the gaps are with the 'zero rentals were not logged' hypothesis.

    This is supporting evidence only. It cannot distinguish zero rentals from a logging outage.
    """
    h = hour.copy()
    h["timestamp"] = h["dteday"] + pd.to_timedelta(h["hr"], unit="h")
    typical = h.groupby(["hr", "workingday"])["cnt"].mean().rename("typical_cnt").reset_index()
    lookup = h.merge(typical, on=["hr", "workingday"]).set_index("timestamp")

    ratios: list[float] = []
    for run in runs.itertuples(index=False):
        for ts in (run.start - pd.Timedelta(hours=1), run.end + pd.Timedelta(hours=1)):
            if ts in lookup.index:
                ratios.append(float(lookup.at[ts, "cnt"] / lookup.at[ts, "typical_cnt"]))
    ratio_arr = np.array(ratios)

    lo = hour[hour["hr"].isin(OVERNIGHT_HOURS)]
    freq = {f"cnt_{k}": int((lo["cnt"] == k).sum()) for k in range(1, 6)}

    gap_days = set(absent["dteday"])
    flag = day["dteday"].isin(gap_days)
    return {
        "min_observed_cnt_in_hourly_file": int(hour["cnt"].min()),
        "n_observed_rows_with_cnt_zero": int((hour["cnt"] == 0).sum()),
        "neighbour_hours_checked": int(len(ratio_arr)),
        "neighbour_cnt_vs_typical_median": float(np.median(ratio_arr)) if len(ratio_arr) else None,
        "neighbour_share_below_typical": float((ratio_arr < 1).mean()) if len(ratio_arr) else None,
        "overnight_observed_count_frequencies_hours_0_5": freq,
        "overnight_absent_slots_hours_0_5": int(absent["hr"].isin(OVERNIGHT_HOURS).sum()),
        "mean_daily_cnt_days_with_gaps": float(day.loc[flag, "cnt"].mean()),
        "mean_daily_cnt_days_without_gaps": float(day.loc[~flag, "cnt"].mean()),
        "median_daily_cnt_days_with_gaps": float(day.loc[flag, "cnt"].median()),
        "median_daily_cnt_days_without_gaps": float(day.loc[~flag, "cnt"].median()),
    }


def reconcile_daily_hourly(day: pd.DataFrame, hour: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    """Compare daily totals with sums of observed hourly rows, and daily weather with hourly means."""
    cols = ["casual", "registered", "cnt"]
    hourly_sum = hour.groupby("dteday")[cols].sum()
    daily = day.set_index("dteday")[cols]
    diff = hourly_sum.reindex(daily.index) - daily
    hourly_weather = hour.groupby("dteday")[["temp", "hum", "windspeed"]].mean()
    weather_diff = (hourly_weather.reindex(daily.index) - day.set_index("dteday")[["temp", "hum", "windspeed"]]).abs()
    summary = {
        "days_compared": int(len(diff)),
        "days_with_any_mismatch": int((diff != 0).any(axis=1).sum()),
        "max_abs_difference": {c: int(diff[c].abs().max()) for c in cols},
        "daily_weather_max_abs_diff_vs_hourly_mean": float(weather_diff.max().max()),
        "daily_weather_equals_mean_of_observed_hours": bool(weather_diff.max().max() < 1e-5),
    }
    return diff.reset_index(), summary


def build_zero_filled_grid(hour: pd.DataFrame, day: pd.DataFrame, absent: pd.DataFrame) -> pd.DataFrame:
    """Complete 24-hour grid where absent slots get cnt=casual=registered=0 and is_absent=True.

    Weather columns of absent slots stay NaN (never invented). Calendar columns come from
    day.csv. USE ONLY FOR COUNT-BASED SENSITIVITY CHECKS, not as the modelling table.
    """
    observed = hour.copy()
    observed["is_absent"] = False
    calendar_cols = ["dteday", "season", "yr", "mnth", "holiday", "weekday", "workingday"]
    filler = absent[["dteday", "hr"]].merge(day[calendar_cols], on="dteday", how="left")
    filler[["casual", "registered", "cnt"]] = 0
    filler["is_absent"] = True
    grid = pd.concat([observed, filler], ignore_index=True)
    grid = grid.sort_values(["dteday", "hr"]).reset_index(drop=True)
    return grid[list(hour.columns) + ["is_absent"]]


def hourly_mean_comparison(hour: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    """Average rentals per hour: observed-records-only vs zero-filled-grid."""
    obs = hour.groupby("hr")["cnt"].agg(mean_observed="mean", n_observed="size")
    zf = grid.groupby("hr")["cnt"].agg(mean_zero_filled="mean", n_slots="size")
    out = obs.join(zf).reset_index()
    out["pct_difference"] = (out["mean_zero_filled"] / out["mean_observed"] - 1.0) * 100.0
    return out


def summarize_gaps(hour: pd.DataFrame, day: pd.DataFrame, absent: pd.DataFrame,
                   runs: pd.DataFrame) -> dict[str, object]:
    expected = len(day) * HOURS_PER_DAY
    per_date = absent.groupby("dteday").size()
    extended = runs[runs["category"] == "extended (6h+)"]
    return {
        "expected_slots": int(expected),
        "observed_slots": int(len(hour)),
        "absent_slots": int(len(absent)),
        "absent_share_pct": float(len(absent) / expected * 100),
        "dates_with_absent_slots": int(per_date.size),
        "absent_slots_per_date_distribution": {int(k): int(v) for k, v in per_date.value_counts().sort_index().items()},
        "absent_by_hour": {int(r.hr): int(r.n_absent) for r in gap_by_hour(absent).itertuples()},
        "absent_overnight_0_5": int(absent["hr"].isin(OVERNIGHT_HOURS).sum()),
        "absent_overnight_0_5_share_pct": float(absent["hr"].isin(OVERNIGHT_HOURS).mean() * 100),
        "n_runs": int(len(runs)),
        "run_length_distribution": {int(k): int(v) for k, v in runs["n_hours"].value_counts().sort_index().items()},
        "extended_runs": [
            {"start": str(r.start), "end": str(r.end), "n_hours": int(r.n_hours)} for r in extended.itertuples()
        ],
        "extended_run_slots": int(extended["n_hours"].sum()),
        "extended_run_share_pct": float(extended["n_hours"].sum() / len(absent) * 100),
    }
