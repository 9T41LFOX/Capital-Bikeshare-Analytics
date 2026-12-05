"""Exploratory data analysis tables. All functions are pure: DataFrame in, DataFrame/dict out.

Expects the processed tables (day_clean / hour_clean) produced by the cleaning pipeline.
Outliers are investigated and annotated; no row is ever removed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config

WEATHER_COLS = ["temp", "atemp", "hum", "windspeed"]
COUNT_COLS = ["casual", "registered", "cnt"]


def load_processed() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the processed CSVs (run `python main.py process-data` first)."""
    if not config.DAY_CLEAN_CSV.exists() or not config.HOUR_CLEAN_CSV.exists():
        raise FileNotFoundError("Processed data not found. Run: python main.py process-data")
    day = pd.read_csv(config.DAY_CLEAN_CSV, parse_dates=["dteday"])
    hour = pd.read_csv(config.HOUR_CLEAN_CSV, parse_dates=["dteday", "datetime"])
    return day, hour


def numeric_summary(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Descriptive summary with variance, IQR, skewness and excess kurtosis."""
    s = df[cols].describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95]).T
    s["variance"] = df[cols].var()
    s["iqr"] = s["75%"] - s["25%"]
    s["skewness"] = df[cols].skew()
    s["excess_kurtosis"] = df[cols].kurt()
    return s.rename_axis("variable").reset_index()


def categorical_counts(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    frames = []
    for c in cols:
        vc = df[c].value_counts().sort_index()
        frames.append(pd.DataFrame({"variable": c, "value": vc.index, "count": vc.values,
                                    "share_pct": vc.values / len(df) * 100}))
    return pd.concat(frames, ignore_index=True)


# ---- demand profiles ---------------------------------------------------------------------
def hourly_profile(hour: pd.DataFrame) -> pd.DataFrame:
    """Mean demand per hour over OBSERVED records, with the observation count."""
    g = hour.groupby("hr")
    return g.agg(mean_cnt=("cnt", "mean"), median_cnt=("cnt", "median"), std_cnt=("cnt", "std"),
                 mean_casual=("casual", "mean"), mean_registered=("registered", "mean"),
                 n_observed=("cnt", "size")).reset_index()


def hourly_profile_by_daytype(hour: pd.DataFrame) -> pd.DataFrame:
    g = hour.groupby(["daytype", "hr"])
    return g.agg(mean_cnt=("cnt", "mean"), mean_casual=("casual", "mean"),
                 mean_registered=("registered", "mean"), n_observed=("cnt", "size")).reset_index()


def hour_weekday_matrix(hour: pd.DataFrame) -> pd.DataFrame:
    order = [config.WEEKDAY_LABELS[i] for i in range(7)]
    m = hour.pivot_table(index="hr", columns="weekday_label", values="cnt", aggfunc="mean")
    return m[order]


def monthly_profile(day: pd.DataFrame) -> pd.DataFrame:
    g = day.groupby(["year", "mnth"])
    return g.agg(mean_daily_cnt=("cnt", "mean"), total_cnt=("cnt", "sum"), n_days=("cnt", "size")).reset_index()


def seasonal_profile(day: pd.DataFrame) -> pd.DataFrame:
    g = day.groupby(["season", "season_label"])
    return g.agg(mean_daily_cnt=("cnt", "mean"), median_daily_cnt=("cnt", "median"), std_daily_cnt=("cnt", "std"),
                 n_days=("cnt", "size")).reset_index()


def weekday_profile(day: pd.DataFrame) -> pd.DataFrame:
    g = day.groupby(["weekday", "weekday_label"])
    return g.agg(mean_daily_cnt=("cnt", "mean"), mean_casual=("casual", "mean"),
                 mean_registered=("registered", "mean"), n_days=("cnt", "size")).reset_index()


def daytype_profile(day: pd.DataFrame) -> pd.DataFrame:
    g = day.groupby("daytype")
    return g.agg(mean_daily_cnt=("cnt", "mean"), median_daily_cnt=("cnt", "median"),
                 mean_casual=("casual", "mean"), mean_registered=("registered", "mean"),
                 mean_registered_share=("registered_share", "mean"), n_days=("cnt", "size")).reset_index()


def weather_profile(day: pd.DataFrame) -> pd.DataFrame:
    g = day.groupby(["weathersit", "weather_label"])
    return g.agg(mean_daily_cnt=("cnt", "mean"), median_daily_cnt=("cnt", "median"), std_daily_cnt=("cnt", "std"),
                 mean_temp_c=("temp_c", "mean"), mean_hum_pct=("hum_pct", "mean"), n_days=("cnt", "size")).reset_index()


def yearly_profile(day: pd.DataFrame) -> pd.DataFrame:
    g = day.groupby("year")
    out = g.agg(mean_daily_cnt=("cnt", "mean"), total_cnt=("cnt", "sum"), n_days=("cnt", "size"),
                registered_share=("registered", "sum")).reset_index()
    out["registered_share"] = out["registered_share"] / g["cnt"].sum().to_numpy()
    return out


# ---- correlations -------------------------------------------------------------------------
def correlation_tables(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    cols = WEATHER_COLS + COUNT_COLS
    return {"pearson": df[cols].corr(method="pearson"), "spearman": df[cols].corr(method="spearman")}


def temp_demand_correlation_by_year(day: pd.DataFrame) -> pd.DataFrame:
    rows = [{"scope": "pooled 2011-2012", "n": len(day), "pearson_r": day["temp"].corr(day["cnt"]),
             "spearman_rho": day["temp"].corr(day["cnt"], method="spearman")}]
    for year, g in day.groupby("year"):
        rows.append({"scope": str(year), "n": len(g), "pearson_r": g["temp"].corr(g["cnt"]),
                     "spearman_rho": g["temp"].corr(g["cnt"], method="spearman")})
    return pd.DataFrame(rows)


# ---- outlier investigation (annotate, never delete) -----------------------------------------
def daily_outliers(day: pd.DataFrame, window: int = 29, z_threshold: float = 3.5) -> pd.DataFrame:
    """Flag days far from a centred rolling median (robust, trend-aware) and annotate likely reasons.

    The explanation uses only variables present in the data, so 'not explained' is a valid outcome.
    """
    d = day.sort_values("dteday").set_index("dteday")
    rolling_median = d["cnt"].rolling(window, center=True, min_periods=window // 2 + 1).median()
    deviation = d["cnt"] - rolling_median
    centre = deviation.median()
    mad = (deviation - centre).abs().median() * 1.4826
    robust_z = (deviation - centre) / mad
    flagged = d.loc[robust_z.abs() > z_threshold].copy()
    flagged["rolling_median"] = rolling_median.loc[flagged.index]
    flagged["deviation"] = deviation.loc[flagged.index]
    flagged["robust_z"] = robust_z.loc[flagged.index]
    flagged["direction"] = np.where(flagged["deviation"] < 0, "below trend", "above trend")

    holiday_dates = d.index[d["holiday"] == 1]
    wind_p95, hum_p95 = d["windspeed"].quantile(0.95), d["hum"].quantile(0.95)

    def explain(idx: pd.Timestamp, row: pd.Series) -> str:
        if row["direction"] == "above trend":
            return "above-trend day (not explained by available variables)"
        near = len(holiday_dates) > 0 and (np.abs((holiday_dates - idx).days) <= 3).any()
        if row["holiday"] == 1:
            return "public holiday"
        if row["weathersit"] == 3:
            return "adverse weather (weathersit = 3)"
        if near:
            return "within 3 days of a public holiday"
        if row["windspeed"] >= wind_p95:
            return "high wind (top 5% of days)"
        if row["hum"] >= hum_p95:
            return "very high humidity (top 5% of days)"
        return "not explained by available variables"

    flagged["likely_explanation"] = [explain(i, r) for i, r in flagged.iterrows()]
    cols = ["cnt", "rolling_median", "deviation", "robust_z", "direction", "weathersit", "holiday", "windspeed", "hum",
            "n_absent_hours", "likely_explanation"]
    return flagged[cols].reset_index()


def daily_outlier_summary(day: pd.DataFrame, outliers: pd.DataFrame) -> dict[str, object]:
    q1, q3 = day["cnt"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return {
        "tukey_fence_low": float(lo), "tukey_fence_high": float(hi),
        "tukey_flagged_days": int(((day["cnt"] < lo) | (day["cnt"] > hi)).sum()),
        "robust_flagged_days": int(len(outliers)),
        "robust_flagged_below_trend": int((outliers["direction"] == "below trend").sum()),
        "robust_flagged_above_trend": int((outliers["direction"] == "above trend").sum()),
        "explanations": {str(k): int(v) for k, v in outliers["likely_explanation"].value_counts().items()},
        "rows_removed": 0,
    }


def hourly_outlier_summary(hour: pd.DataFrame) -> pd.DataFrame:
    """Tukey fences within each (hour, working-day) group; shows whether high counts are genuine peaks."""
    rows = []
    for (hr, wd), g in hour.groupby(["hr", "workingday"]):
        q1, q3 = g["cnt"].quantile([0.25, 0.75])
        hi = q3 + 1.5 * (q3 - q1)
        flagged = g[g["cnt"] > hi]
        rows.append({"hr": hr, "workingday": wd, "n": len(g), "n_above_fence": len(flagged),
                     "share_above_fence_pct": len(flagged) / len(g) * 100, "fence": hi, "max_cnt": g["cnt"].max(),
                     "mean_temp_c_flagged": flagged["temp_c"].mean() if len(flagged) else np.nan,
                     "mean_temp_c_group": g["temp_c"].mean(),
                     "share_clear_weather_flagged": (flagged["weathersit"] == 1).mean() if len(flagged) else np.nan,
                     "share_clear_weather_group": (g["weathersit"] == 1).mean()})
    return pd.DataFrame(rows)


# ---- computed findings (sentences are generated from the data, never typed by hand) ------------
def key_findings(day: pd.DataFrame, hour: pd.DataFrame, outlier_summary: dict[str, object]) -> list[str]:
    """Plain-language EDA findings, each computed from the supplied tables."""
    out: list[str] = []
    prof = hourly_profile_by_daytype(hour)

    def peak(daytype: str, lo: int, hi: int) -> tuple[int, float]:
        g = prof[(prof["daytype"] == daytype) & prof["hr"].between(lo, hi)]
        r = g.loc[g["mean_cnt"].idxmax()]
        return int(r["hr"]), float(r["mean_cnt"])

    (mh, mv), (eh, ev), (wh, wv) = peak("Working day", 6, 10), peak("Working day", 16, 19), peak("Weekend", 9, 17)
    out.append(f"Working-day demand has two commuting peaks, at {mh}:00 ({mv:.0f} rentals per observed hour) and "
               f"{eh}:00 ({ev:.0f}); weekend demand has a single midday peak at {wh}:00 ({wv:.0f}).")

    dt = daytype_profile(day).set_index("daytype")
    out.append(f"Mean daily rentals: working days {dt.at['Working day', 'mean_daily_cnt']:,.0f}, weekends "
               f"{dt.at['Weekend', 'mean_daily_cnt']:,.0f}, holidays {dt.at['Holiday', 'mean_daily_cnt']:,.0f}. The daily totals "
               f"look similar because the hourly shapes differ. Registered share of daily rentals (mean of daily shares): "
               f"working days {dt.at['Working day', 'mean_registered_share']:.0%}, weekends {dt.at['Weekend', 'mean_registered_share']:.0%}.")

    sp = seasonal_profile(day).set_index("season_label")["mean_daily_cnt"]
    hi, lo = sp.idxmax(), sp.idxmin()
    out.append(f"{hi} has the highest mean daily demand ({sp[hi]:,.0f}) and {lo} the lowest ({sp[lo]:,.0f}), "
               f"{(sp[lo] / sp[hi] - 1) * 100:.0f}% relative to {hi}.")

    wp = weather_profile(day).set_index("weathersit")
    last = wp.index.max()
    out.append(f"Mean daily demand falls from {wp.at[1, 'mean_daily_cnt']:,.0f} (clear, {int(wp.at[1, 'n_days'])} days) to "
               f"{wp.at[last, 'mean_daily_cnt']:,.0f} (weather code {last}, only {int(wp.at[last, 'n_days'])} days), "
               f"{(wp.at[last, 'mean_daily_cnt'] / wp.at[1, 'mean_daily_cnt'] - 1) * 100:.0f}%. "
               f"This is an association; temperature and season also differ across weather codes.")

    yp = yearly_profile(day).set_index("year")
    g = (yp.at[2012, "mean_daily_cnt"] / yp.at[2011, "mean_daily_cnt"] - 1) * 100
    mp = monthly_profile(day).pivot(index="mnth", columns="year", values="mean_daily_cnt")
    mg = (mp[2012] / mp[2011] - 1) * 100
    out.append(f"Mean daily demand grew from {yp.at[2011, 'mean_daily_cnt']:,.0f} (2011) to {yp.at[2012, 'mean_daily_cnt']:,.0f} (2012), "
               f"+{g:.0f}%; month-by-month growth ranged from +{mg.min():.0f}% to +{mg.max():.0f}%. "
               f"This structural growth matters for both models.")

    c = temp_demand_correlation_by_year(day).set_index("scope")["pearson_r"]
    out.append(f"Temperature-demand Pearson r is {c['pooled 2011-2012']:.2f} pooled but {c['2011']:.2f} within 2011 and "
               f"{c['2012']:.2f} within 2012. This is consistent with the year-to-year growth in demand weakening the pooled estimate (not yet tested formally).")

    out.append(f"Outliers: Tukey fences flag {outlier_summary['tukey_flagged_days']} of {len(day)} days, but a trend-aware robust "
               f"method flags {outlier_summary['robust_flagged_days']} ({outlier_summary['robust_flagged_below_trend']} below trend, "
               f"{outlier_summary['robust_flagged_above_trend']} above). None was removed. Explanations available in the data: "
               f"{outlier_summary['explanations']}.")
    return out
