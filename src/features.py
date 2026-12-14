"""Data loading and feature engineering for day-ahead hourly load forecasting.

Forecast setting: at midnight, forecast all 24 hours of the next day. Every lag
feature therefore uses data at least 24 hours older than the target hour, so the
model never sees information that would not exist when the forecast is made.
"""
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "PJME_hourly.csv"

# Smallest lag (in hours) any feature may use. Raising this simulates longer horizons.
MIN_LAG = 24


def load_load_series(path: Path = DATA_PATH) -> pd.Series:
    """Hourly PJM East load (MW) on a complete, regular hourly index.

    Daylight-saving transitions leave a duplicated hour in November (averaged here)
    and a missing hour in March (filled by linear interpolation).
    """
    raw = pd.read_csv(path, parse_dates=["Datetime"])
    s = raw.groupby("Datetime")["PJME_MW"].mean().sort_index()
    full_index = pd.date_range(s.index.min(), s.index.max(), freq="h")
    s = s.reindex(full_index).interpolate(limit=3)
    s.index.name = "datetime"
    s.name = "load_mw"
    return s


def us_holidays(years) -> set:
    """Set of US federal holiday dates (observed) for the given years."""
    return set(holidays.US(years=list(years), observed=True).keys())


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Calendar, holiday and smooth seasonal (Fourier) features. Known in advance."""
    hol = us_holidays(range(index.year.min(), index.year.max() + 1))
    dates = index.normalize().date
    is_holiday = np.array([d in hol for d in dates])
    doy = index.dayofyear.to_numpy()
    f = pd.DataFrame(index=index)
    f["hour"] = index.hour
    f["dayofweek"] = index.dayofweek
    f["month"] = index.month
    f["dayofyear"] = doy
    f["is_weekend"] = (index.dayofweek >= 5).astype(int)
    f["is_holiday"] = is_holiday.astype(int)
    # day before / after a holiday behave differently too (e.g. Black Friday)
    f["holiday_adjacent"] = (
        pd.Series(is_holiday, index=index).shift(24, fill_value=False)
        | pd.Series(is_holiday, index=index).shift(-24, fill_value=False)
    ).astype(int).to_numpy()
    for k in (1, 2):
        f[f"year_sin{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        f[f"year_cos{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
    f["year"] = index.year
    return f


def lag_features(s: pd.Series, min_lag: int = MIN_LAG) -> pd.DataFrame:
    """Lagged load features, all at least `min_lag` hours old."""
    f = pd.DataFrame(index=s.index)
    for lag in (min_lag, min_lag + 24, 7 * 24):
        f[f"lag_{lag}h"] = s.shift(lag)
    shifted = s.shift(min_lag)
    f[f"mean_24h_lag{min_lag}"] = shifted.rolling(24).mean()
    f[f"max_24h_lag{min_lag}"] = shifted.rolling(24).max()
    f[f"mean_7d_lag{min_lag}"] = shifted.rolling(24 * 7).mean()
    return f


def build_features(s: pd.Series, min_lag: int = MIN_LAG) -> pd.DataFrame:
    """Full design matrix with the target column `load_mw`; rows with missing lags dropped."""
    X = pd.concat([calendar_features(s.index), lag_features(s, min_lag)], axis=1)
    X["load_mw"] = s
    return X.dropna()


def metrics(y_true, y_pred) -> dict:
    """MAPE (%), MAE and RMSE (MW)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    return {
        "MAPE_%": float(np.mean(np.abs(err) / y_true) * 100),
        "MAE_MW": float(np.mean(np.abs(err))),
        "RMSE_MW": float(np.sqrt(np.mean(err ** 2))),
    }
