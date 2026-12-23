# Grocery sales | A 90-day forecast

[Open in Colab](https://colab.research.google.com/github/Udayparimi/sales-forecasting-arima-prophet-lstm/blob/codex/analytics-evaluation/sales_forecasting_project.ipynb) · [View notebook](sales_forecasting_project.ipynb)

Can a fitted model beat repeating the last observed sales for each weekday for the next 90 days? Compare SARIMAX, Prophet and a recursive LSTM from one common cutoff.

**For inventory planners** · A single forecast issued on 17 May 2017 gives SARIMAX the lowest daily error. Its mean absolute error was **41,354 units**, 55.76% below the weekday baseline.

![Mean absolute error ranges from 41,354 for SARIMAX to 138,172 for the recursive LSTM](docs/review/comparison.svg)

## Run the comparison

1. Download and extract [Kaggle Store Sales](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data). Place `train.csv` in the notebook's working directory.
2. Run all cells in order. The first cell installs the dependencies. For local use, start Jupyter with Python 3.12.
3. Open `metrics.csv` for the leaderboard and `forecasts.csv` for daily predictions alongside actual sales. Inspect the rolling error plot to see when each model struggles.

## Reading the results

Lower MAE means fewer units of error on an average day. RMSE gives larger misses more weight. Positive MAE improvement means the model beats the weekly baseline.

The pipeline reads `train.csv`, splits chronologically, fits preprocessing on training observations and exports daily forecasts plus aggregate metrics. The notebook sums sales across stores and families for each recorded date. It assumes promotion counts are available when planning the forecast. Training dates follow the source calendar, which omits some holidays. The LSTM feeds its own predictions back into its 30-observation window. No actual holdout sales enter that window.

## Reproduced sample run

The 3,000,888-row public training file yielded a holdout from 18 May through 15 August 2017. SARIMAX keeps the daily calendar, treating unreported sales as missing. Its promotion regressor is zero on missing dates. Prophet uses observed dates and the LSTM uses observed sequences.

| Forecast | MAE in daily units | RMSE in daily units |
| --- | ---: | ---: |
| SARIMAX | 41,354 | 57,704 |
| Prophet | 56,041 | 81,974 |
| Last observed weekday | 93,468 | 130,809 |
| Recursive LSTM | 138,172 | 165,490 |

SARIMAX reduced MAE by 55.76% against the weekday baseline on this split. The LSTM performed worse than that baseline. Results vary by platform and training run. Check more forecast origins and confirm promotion availability before using these predictions for inventory decisions.

**Review exercise** · In `forecasts.csv`, find the largest absolute daily miss. Use the actual and prediction for that same date and inspect the promotion count before interpreting the error. The forecast covers the whole chain. It cannot assign stock to individual stores.

## Reproduce locally

Use Python 3.12 with a fresh virtual environment and activate it before installing. Run from a scratch copy of the repository because repeated runs replace CSV exports. Place the public input beside the notebook. Run all cells in order.

```sh
python -m pip install -r requirements.txt
python test_evaluation.py
python -m pip install jupyterlab
python -m jupyterlab
```

The synthetic test checks evaluation logic independently of a full public-data run. Keep input files, row-level outputs and executed notebook cells out of commits. No database, hosted login or server backup is required for this offline workflow.

### Media and license

The comparison graphic is original and uses aggregate results from the cited sample. Follow the dataset provider’s access and reuse terms. Dependencies retain their own licenses. No standalone project license is included. Ask the author before redistribution.
