# Grocery sales | A 90-day forecast

[Open in Colab](https://colab.research.google.com/github/Udayparimi/sales-forecasting-arima-prophet-lstm/blob/codex/analytics-evaluation/sales_forecasting_project.ipynb) · [View notebook](sales_forecasting_project.ipynb)

Can a fitted model beat repeating the last observed sales for each weekday for the next 90 days? Compare SARIMAX, Prophet and a recursive LSTM from one common cutoff.

## Run the comparison

1. Download and extract [Kaggle Store Sales](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data). Place `train.csv` in the notebook's working directory.
2. Run all cells in order. The first cell installs the dependencies. For local use, start Jupyter with Python 3.12.
3. Open `metrics.csv` for the leaderboard and `forecasts.csv` for daily predictions alongside actual sales. Inspect the rolling error plot to see when each model struggles.

## Reading the results

Lower MAE means fewer units of error on an average day. RMSE gives larger misses more weight. Positive MAE improvement means the model beats the weekly baseline.

The notebook sums sales across stores and families for each recorded date. It assumes promotion counts are available when planning the forecast. Training dates follow the source calendar, which omits some holidays. The LSTM feeds its own predictions back into its 30-observation window. No actual holdout sales enter that window.


## Reproduced sample run

The 3,000,888-row public training file yielded a holdout from 18 May through 15 August 2017. SARIMAX keeps the daily calendar, treating unreported sales as missing. Its promotion regressor is zero on missing dates. Prophet uses observed dates and the LSTM uses observed sequences.

| Forecast | MAE in daily units | RMSE in daily units |
| --- | ---: | ---: |
| SARIMAX | 41,354 | 57,704 |
| Prophet | 56,041 | 81,974 |
| Last observed weekday | 93,468 | 130,809 |
| Recursive LSTM | 138,172 | 165,490 |

SARIMAX reduced MAE by 55.76% against the weekday baseline on this split. The LSTM performed worse than that baseline. Results vary by platform and training run. Check more forecast origins and confirm promotion availability before using these predictions for inventory decisions.

## Local checks

Use a clean Python 3.12 environment. Install the direct dependencies with `python -m pip install -r requirements.txt`. Run `python test_evaluation.py` for a synthetic regression test. Use a separate working directory for full notebook runs because exports replace files with the same names. Only use public samples in shared notebooks. Keep local data, generated CSV files and notebook cell outputs out of Git.
