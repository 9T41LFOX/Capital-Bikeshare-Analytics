"""Daily time series for forecasting (day.csv has a complete calendar, so no gaps need handling)."""
from __future__ import annotations

import pandas as pd


def daily_series(day: pd.DataFrame) -> pd.Series:
    """`cnt` indexed by date with a daily frequency. Raises if the calendar is not complete and consecutive."""
    s = day.sort_values("dteday").set_index("dteday")["cnt"].astype(float)
    gaps = s.index.to_series().diff().dropna()
    if not (gaps == pd.Timedelta(days=1)).all():
        raise ValueError("daily series has calendar gaps; forecasting requires consecutive days")
    s.index = pd.DatetimeIndex(s.index, freq="D")
    s.name = "cnt"
    return s
