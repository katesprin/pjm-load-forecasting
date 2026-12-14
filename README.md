# Day-Ahead Electricity Load Forecasting for PJM East

**Forecasting tomorrow's hourly electricity demand for a 30-GW region of the US power grid, with leakage-safe features, a 5-year backtest and calibrated prediction intervals**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-gradient%20boosting-9ACD32)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ridge%20baseline-F7931E?logo=scikitlearn&logoColor=white)
![pytest](https://img.shields.io/badge/tested%20with-pytest-0A9EDC?logo=pytest&logoColor=white)

[PJM Interconnection](https://www.pjm.com/) operates the power grid for 13 US states and Washington, DC. Every day, its operators must schedule generation for each hour of tomorrow: too little means costly emergency power, too much means wasted money. This project builds that day-ahead forecast for the PJM East region from 16 years of hourly load data.

📓 **[Notebook](notebooks/pjm_load_forecasting.ipynb)** · 🌐 **[Notebook with all outputs (HTML)](reports/pjm_load_forecasting.html)** · 🧪 **[Tests](tests/test_features.py)**

---

## Key results

Test period: January 2017 to August 2018 (13,897 hours), never used for training or tuning.

| Model | MAPE | MAE | RMSE |
|---|---|---|---|
| Same hour last week | 10.99% | 3,511 MW | 4,794 MW |
| Same hour yesterday (standard baseline) | 7.32% | 2,300 MW | 3,134 MW |
| Ridge regression | 6.28% | 1,955 MW | 2,586 MW |
| **LightGBM** | **5.97%** | **1,876 MW** | **2,498 MW** |

- LightGBM cuts the baseline error by **18%** on the test period, and by **18–29% in every year** of a 2013–2017 expanding-window backtest.
- A plain ridge regression gets most of the way, so the features matter more than the algorithm.
- The biggest misses are **sudden weather swings** (an early heat wave on 18 May 2017 hit a 47 GW peak) and **holiday weekends**.
- Raw 80% quantile intervals covered only 65% of outcomes. **Conformal calibration** on a held-out year raised that to 74%, and the remaining gap is explained by a harder-than-usual test period.

<p align="center">
  <img src="figures/forecast_week.png" width="95%" alt="Day-ahead forecast vs actual for a July 2017 week, with calibrated 80% interval">
</p>

<p align="center">
  <img src="figures/backtest.png" width="49%" alt="Backtest MAPE by year">
  <img src="figures/daily_profiles.png" width="49%" alt="Daily load profiles by season and day type">
</p>

## How it works

**Forecast setting.** At midnight, forecast each hour of the next day. Every feature must therefore be known at midnight:

| Feature group | Examples |
|---|---|
| Calendar | hour, day of week, month, weekend, yearly Fourier terms |
| Holidays | US federal holidays (observed) and the days before and after |
| Lagged load (≥ 24 h old) | same hour yesterday, two days ago, last week; yesterday's mean and peak; 7-day mean |

**No leakage, enforced by tests.** [`tests/test_features.py`](tests/test_features.py) perturbs the last 23 hours of data and checks that no feature changes. Other tests cover lag alignment, holiday flags, the cleaned time index and the metrics.

**Data cleaning.** The raw series is in local time, so each November has a duplicated hour and each March a missing one (daylight saving). These are averaged and interpolated to give a regular hourly index. The lowest value in the data (30 October 2012) is **Hurricane Sandy**, a real outage, so it is kept.

**Models.** Two naive baselines, ridge regression with one-hot calendar terms, and LightGBM with the number of trees chosen by early stopping on 2016, the last training year.

**Evaluation.** A held-out test period, plus an expanding-window backtest (train on everything before year *Y*, test on *Y*, for 2013–2017), with error broken down by hour, month and worst days.

**Uncertainty.** LightGBM quantile models for the 10th and 90th percentiles, then conformalized quantile regression (CQR) calibrated on 2016.

## Limitations and next steps

- **No weather data.** Temperature is the main driver of electricity demand, and operational forecasts that use temperature forecasts typically reach 2–3% MAPE. Adding forecast temperatures for the region's main cities is the clear next step.
- A fixed 24-hour minimum lag is conservative for the first hours of the day; horizon-specific models could use more recent data.
- The data ends in August 2018. Rooftop solar and electrification have changed load shapes since then.

## Data

Hourly load for the PJM East region (PJME), January 2002 to August 2018, 145,366 rows, published by [PJM](https://www.pjm.com/markets-and-operations/data-dictionary) and compiled in the Kaggle dataset [Hourly Energy Consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption). Included in [`data/`](data/).

## Repository structure

```
.
├── src/features.py                   # loading, cleaning, features, metrics
├── tests/test_features.py            # leakage and correctness tests
├── notebooks/
│   └── pjm_load_forecasting.ipynb    # EDA, models, backtest, error analysis, intervals
├── reports/                          # executed notebook as HTML
├── figures/
├── data/PJME_hourly.csv
└── requirements.txt
```

## Running it

```bash
pip install -r requirements.txt
pytest                                     # 6 tests
jupyter lab notebooks/pjm_load_forecasting.ipynb
```

The notebook runs in under a minute on a laptop. Random seed 42.

## Author

**Kate Nikitina**

## License

Code is released under the [MIT License](LICENSE).
