# Time Series Forecasting

A notebook that forecasts a one-dimensional time series end-to-end:

1. Visual inspection of the raw series.
2. Stationarity check with the Augmented Dickey-Fuller (ADF) test + rolling-mean / rolling-std overlay.
3. Detrending with a log transform + first-order differencing.
4. ACF / PACF analysis to pick `(p, d, q)` for ARIMA.
5. Model fitting — separately as AR(p,d,0), MA(0,d,q), and a combined ARIMA(p,d,q).
6. Evaluation — residual sum of squares (RSS), then back-transform predictions through cumulative sum + exponential to get RMSE on the original scale.

The dataset (`test.csv`) is a `(TimeStamp_C, TotalHit)` series — request counts over time.

---

## What's in the notebook

| Step | Cell range | What it does |
|---|---|---|
| Load & clean | 0–4 | Parse timestamps, drop unused columns, write a tidy `test.csv` |
| Visualize | 5–6 | Plot the raw series |
| Test stationarity | 7–8 | ADF test + rolling stats |
| Train / test split | 9–10 | 94% train, 6% test |
| Detrend | 11–13 | Log transform → first difference → re-run ADF |
| Choose order | 14–15 | ACF / PACF plots with 95% confidence bands |
| Fit ARIMA | 16–18 | AR(2,1,0), MA(0,1,2), and ARIMA(2,1,2); compare RSS |
| Forecast | 19–20 | Reverse the diff + log to get predictions on the original scale; report RMSE |

---

## Run

```bash
pip install pandas numpy matplotlib statsmodels python-dateutil scikit-learn
jupyter notebook "TimeSeries Forecasting.ipynb"
```

Data is included (`test.csv`).

> Note: the notebook uses `statsmodels.tsa.arima_model.ARIMA`, which was deprecated in `statsmodels >= 0.12`. On newer versions, swap in `statsmodels.tsa.arima.model.ARIMA` — the API is almost identical.
