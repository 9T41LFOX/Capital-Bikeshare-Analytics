"""Structural and logical validation checks for the raw datasets.

Every check returns a CheckResult so the outcome can be tabulated, saved and tested.
Nothing is silently corrected here; this module only reports.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from src import config


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str


def expected_season(dates: pd.Series) -> pd.Series:
    """Season code implied by the calendar date, using the boundaries visible in the data.

    Mar 21-Jun 20 -> 2, Jun 21-Sep 22 -> 3, Sep 23-Dec 20 -> 4, otherwise 1.
    """
    md = dates.dt.month * 100 + dates.dt.day
    codes = np.select([(md >= 321) & (md <= 620), (md >= 621) & (md <= 922), (md >= 923) & (md <= 1220)],
                      [2, 3, 4], default=1)
    return pd.Series(codes, index=dates.index)


def run_checks(df: pd.DataFrame, kind: str) -> list[CheckResult]:
    """Run all validation checks for ``kind`` in {'day', 'hour'}."""
    if kind not in {"day", "hour"}:
        raise ValueError("kind must be 'day' or 'hour'")
    results: list[CheckResult] = []

    def add(name: str, passed: bool, detail: str) -> None:
        results.append(CheckResult(name, bool(passed), detail))

    n_missing = int(df.isna().sum().sum())
    add("no_missing_values", n_missing == 0, f"{n_missing} missing cells")

    n_dup_rows = int(df.duplicated().sum())
    add("no_duplicate_rows", n_dup_rows == 0, f"{n_dup_rows} duplicated rows")

    key = ["dteday"] if kind == "day" else ["dteday", "hr"]
    n_dup_keys = int(df.duplicated(subset=key).sum())
    add("unique_key", n_dup_keys == 0, f"{n_dup_keys} duplicated {'/'.join(key)} keys")

    seq_ok = bool((df["instant"].to_numpy() == np.arange(1, len(df) + 1)).all())
    add("instant_is_sequential", seq_ok, "instant runs 1..n without gaps" if seq_ok else "instant has gaps/reordering")

    dmin, dmax = df["dteday"].min(), df["dteday"].max()
    add("date_range_as_documented",
        dmin == pd.Timestamp(config.DATA_START) and dmax == pd.Timestamp(config.DATA_END),
        f"{dmin.date()} to {dmax.date()}")

    if kind == "day":
        ordered = df["dteday"].sort_values()
        complete = bool(ordered.diff().dropna().eq(pd.Timedelta(days=1)).all())
        add("daily_calendar_complete", complete, f"{len(df)} consecutive days" if complete else "calendar gaps found")

    allowed = {"season": range(1, 5), "yr": range(0, 2), "mnth": range(1, 13), "holiday": range(0, 2),
               "weekday": range(0, 7), "workingday": range(0, 2), "weathersit": range(1, 5)}
    if kind == "hour":
        allowed["hr"] = range(0, 24)
    bad = {c: int((~df[c].isin(list(r))).sum()) for c, r in allowed.items()}
    add("categorical_codes_valid", sum(bad.values()) == 0,
        "all codes within Readme ranges" if sum(bad.values()) == 0 else f"invalid codes: {bad}")

    add("yr_matches_date", bool(((df["dteday"].dt.year - 2011) == df["yr"]).all()), "yr == year(dteday) - 2011")
    add("mnth_matches_date", bool((df["dteday"].dt.month == df["mnth"]).all()), "mnth == month(dteday)")
    add("weekday_matches_date_sunday0",
        bool((((df["dteday"].dt.day_of_week + 1) % 7) == df["weekday"]).all()),
        "weekday coding is 0=Sunday ... 6=Saturday")
    n_season_bad = int((expected_season(df["dteday"]) != df["season"]).sum())
    add("season_follows_date_rule", n_season_bad == 0,
        f"{n_season_bad} rows disagree; season 1 = Dec 21-Mar 20 (winter), 2 spring, 3 summer, 4 fall")

    implied_working = (df["weekday"].between(1, 5)) & (df["holiday"] == 0)
    n_wd_bad = int((implied_working.astype(int) != df["workingday"]).sum())
    add("workingday_logic", n_wd_bad == 0, f"{n_wd_bad} rows violate workingday = weekday(Mon-Fri) & not holiday")

    n_neg = int((df[["casual", "registered", "cnt"]] < 0).sum().sum())
    add("counts_non_negative", n_neg == 0, f"{n_neg} negative counts")
    n_ident = int((df["cnt"] != df["casual"] + df["registered"]).sum())
    add("cnt_equals_casual_plus_registered", n_ident == 0, f"{n_ident} rows violate cnt = casual + registered")

    out_of_unit = {c: int((~df[c].between(0, 1)).sum()) for c in ["temp", "atemp", "hum", "windspeed"]}
    add("normalised_values_in_unit_interval", sum(out_of_unit.values()) == 0,
        "temp, atemp, hum, windspeed all within [0, 1]" if sum(out_of_unit.values()) == 0 else str(out_of_unit))
    return results


def checks_to_frame(results: list[CheckResult]) -> pd.DataFrame:
    return pd.DataFrame([asdict(r) for r in results])


def quality_flag_counts(df: pd.DataFrame) -> dict[str, int]:
    """Informational flags (values are kept; they are flagged, never altered or removed)."""
    return {
        "hum_equals_zero": int((df["hum"] == 0).sum()),
        "hum_equals_one": int((df["hum"] == 1).sum()),
        "windspeed_equals_zero": int((df["windspeed"] == 0).sum()),
        "atemp_equals_zero_or_one": int(df["atemp"].isin([0.0, 1.0]).sum()),
        "weathersit_equals_4": int((df["weathersit"] == 4).sum()),
    }
