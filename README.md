# Grocery sales | A 90-day forecast

[Open in Colab](https://colab.research.google.com/github/Udayparimi/sales-forecasting-arima-prophet-lstm/blob/codex/analytics-evaluation/sales_forecasting_project.ipynb) · [View notebook](sales_forecasting_project.ipynb)

Can a fitted model beat repeating the last observed sales for each weekday for the next 90 days? Compare SARIMAX, Prophet and a recursive LSTM from one common cutoff.

## Run the comparison

1. Download and extract [Kaggle Store Sales](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data). Place `train.csv` in the notebook's working directory.
2. Run all cells in order. The first cell installs the dependencies. For local use, start Jupyter with Python 3.11.
3. Open `metrics.csv` for the leaderboard and `forecasts.csv` for daily predictions alongside actual sales. Inspect the rolling error plot to see when each model struggles.

## Reading the results

Lower MAE means fewer units of error on an average day. RMSE gives larger misses more weight. Positive MAE improvement means the model beats the weekly baseline.

The notebook sums sales across stores and families for each recorded date. It assumes promotion counts are available when planning the forecast. Training dates follow the source calendar, which omits some holidays. The LSTM feeds its own predictions back into its 30-observation window. No actual holdout sales enter that window.

The previous run used observed sales inside the LSTM forecast horizon. Rerun this version before comparing model scores. A single cutoff cannot establish performance across all seasons.

## Check the forecast logic

After installing the dependencies, run `python test_evaluation.py`. It checks the training cutoff, weekly baseline and recursive predictions using synthetic daily data.
