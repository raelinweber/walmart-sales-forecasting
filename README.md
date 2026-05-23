# Walmart Weekly Sales Forecasting
### End-to-End Time Series Forecasting and Seasonal Trend Analysis

---

## Problem Statement

Can historical Walmart sales data predict future weekly sales accurately?
This project investigates whether statistical and machine learning models
can capture the seasonal patterns in Walmart's weekly sales data, and
determines which forecasting approach performs best.

**Key questions answered:**
- Does the dataset contain trend and seasonality?
- Is the series stationary? Does it require differencing?
- Which forecasting model performs best on seasonal retail data?
- How do statistical models compare with machine learning approaches?
- What features drive sales predictions most strongly?

---

## Dataset

**Source:** Walmart Store Sales Forecasting (Kaggle)

**Files used:**
- `train - Walmart Sales Forecast.csv` — weekly sales per store and department
- `features - Walmart Sales Forecast.csv` — external factors (temperature, fuel price, CPI, unemployment, markdowns)
- `stores - Walmart Sales Forecast.csv` — store type and size

**Scope:** Store 1 weekly sales aggregated across all departments
**Period:** February 2010 to October 2012 (143 weeks)
**Frequency:** Weekly (Fridays)

---

## Project Structure
time-series-forecasting-project/
│
├── data/
├── notebooks/
│   ├── 01_EDA_and_Data_Understanding.ipynb
│   ├── 02_Stationarity_and_Feature_Engineering.ipynb
│   ├── 03_Baseline_Models.ipynb
│   ├── 04_ARIMA_SARIMA_Prophet.ipynb
│   └── 05_XGBoost.ipynb
│
├── store1_features.csv
├── README.md
└── requirements.txt
---

## Exploratory Data Analysis

- Clear annual seasonality confirmed with major spikes every November–December
  (Thanksgiving and Christmas holiday season)
- Time series decomposition separated trend, seasonality and residuals
- Holiday weeks consistently produced the highest sales figures
- No missing values in the Store 1 weekly aggregated series

---

## Stationarity Testing

- Augmented Dickey-Fuller (ADF) test applied to Store 1 weekly sales
- **Result: Stationary (ADF = -5.10, p = 0.0000)**
- No differencing required — d=0 for ARIMA/SARIMA
- ACF and PACF plots confirmed p=1, q=1 and seasonal period of 52 weeks

---

## Feature Engineering

| Feature | Description |
|---|---|
| lag_1 | Sales from the previous week |
| lag_2 | Sales from 2 weeks ago |
| lag_4 | Sales from 4 weeks ago |
| lag_52 | Sales from the same week last year |
| rolling_mean_4 | 4-week rolling average |
| rolling_mean_12 | 12-week rolling average |
| rolling_std_4 | 4-week rolling standard deviation |
| week_of_year | Calendar week number |
| month | Month of year |
| is_q4 | Flag for October–December |
| is_holiday_season | Flag for December |

---

## Models & Results

Six forecasting models were built and evaluated on a chronological 80/20
train/test split. Random splitting was deliberately avoided to prevent
data leakage.

| Model | MAE | RMSE | MAPE |
|---|---|---|---|
| **XGBoost** | **$37,654** | **$50,631** | **2.37%** |
| Linear Regression | $53,167 | $64,677 | 3.38% |
| Prophet | $60,670 | $79,145 | 3.87% |
| ARIMA(1,0,1) | $68,616 | $83,010 | 4.32% |
| SARIMA(1,0,1)(1,0,1,52) | $71,277 | $81,304 | 4.62% |
| Moving Average | $119,554 | $138,078 | 7.83% |

---

## Key Findings

**1. XGBoost was the best performing model** with a MAPE of 2.37% —
30% better than Linear Regression and 70% better than the Moving
Average baseline.

**2. lag_52 was the most important feature** in XGBoost by a large margin,
confirming that Walmart sales are driven primarily by annual seasonal
patterns rather than short-term weekly trends.

**3. Statistical models were limited by dataset size.** With only 143 weeks
of data (fewer than 3 full annual cycles), SARIMA could not fully exploit
its seasonal component at period 52. With more historical data, SARIMA
would likely close the gap significantly.

**4. Linear Regression outperformed dedicated time series models** (ARIMA,
SARIMA, Prophet) — demonstrating that well-engineered features can
compensate for simpler model architecture.

**5. Holiday weeks remain the hardest to forecast.** All models
underestimated the magnitude of Christmas and Thanksgiving spikes,
as reflected in the SARIMA residual diagnostics.

---

## Conclusion

This project demonstrated how different forecasting models perform under
seasonal retail conditions. Machine learning approaches (XGBoost, Linear
Regression) benefited significantly from engineered lag features —
particularly the annual lag_52 feature — and outperformed traditional
statistical models on this dataset. Model evaluation showed that
understanding dataset structure (seasonality, stationarity, data volume)
is essential when selecting forecasting techniques. For longer datasets
with more seasonal cycles, SARIMA would likely outperform regression-based
approaches.

---

## Future Improvements

- Hyperparameter tuning with cross-validation for XGBoost
- Walk-forward (rolling) validation for more robust evaluation
- LSTM neural network for sequence modelling
- Ensemble forecasting combining XGBoost and SARIMA
- Confidence intervals on all forecasts
- Extend analysis to multiple stores
- Deploy a Streamlit dashboard for interactive forecasting

---

## Requirements
pandas
numpy
matplotlib
statsmodels
scikit-learn
xgboost
prophet
---

## Author

Raelin Weber
Third-year Data Science Student

- GitHub: github.com/raelinweber/walmart-sales-forecasting
- LinkedIn: linkedin.com/in/ Raelin Weber
- Email: Weberaelin17@gmail.com

Built as a portfolio project demonstrating end-to-end time series
forecasting using statistical and machine learning methods on real
Walmart retail data.
