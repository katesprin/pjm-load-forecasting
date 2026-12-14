import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import features  # noqa: E402


@pytest.fixture(scope="module")
def series():
    idx = pd.date_range("2016-01-01", periods=24 * 60, freq="h")
    rng = np.random.default_rng(0)
    return pd.Series(30000 + 5000 * np.sin(np.arange(len(idx)) / 24 * 2 * np.pi)
                     + rng.normal(0, 200, len(idx)), index=idx, name="load_mw")


def test_no_lag_feature_uses_recent_data(series):
    """Changing the last 23 hours of history must not change any feature at time t."""
    X1 = features.lag_features(series)
    perturbed = series.copy()
    t = series.index[24 * 30]
    perturbed.loc[t - pd.Timedelta(hours=23): t] += 10_000
    X2 = features.lag_features(perturbed)
    pd.testing.assert_series_equal(X1.loc[t], X2.loc[t])


def test_lag_values_are_shifted_correctly(series):
    X = features.lag_features(series)
    t = series.index[24 * 10]
    assert X.loc[t, "lag_24h"] == series.loc[t - pd.Timedelta(hours=24)]
    assert X.loc[t, "lag_168h"] == series.loc[t - pd.Timedelta(hours=168)]


def test_holidays_flagged():
    idx = pd.date_range("2017-07-03", "2017-07-05 23:00", freq="h")
    cal = features.calendar_features(idx)
    assert cal.loc["2017-07-04", "is_holiday"].eq(1).all()
    assert cal.loc["2017-07-03", "is_holiday"].eq(0).all()
    assert cal.loc["2017-07-05", "holiday_adjacent"].eq(1).all()


def test_build_features_has_no_missing(series):
    X = features.build_features(series)
    assert not X.isna().any().any()
    assert len(X) == len(series) - 24 * 8 + 1  # 7-day rolling window on a 24h-shifted series


def test_metrics():
    m = features.metrics([100, 200], [110, 180])
    assert m["MAE_MW"] == pytest.approx(15)
    assert m["MAPE_%"] == pytest.approx(10)


def test_load_series_is_regular():
    s = features.load_load_series()
    assert s.index.is_monotonic_increasing
    assert not s.index.duplicated().any()
    assert (s.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()
    assert s.isna().sum() == 0
