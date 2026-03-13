# SP500 Strategies

A research project exploring algorithmic trading strategies on historical S&P 500 data.

## Project Goals

- Analyze historical S&P 500 market data
- Implement multiple trading strategies
- Backtest strategies
- Evaluate performance metrics

### Dataset

The project uses historical market data for the S&P 500 index and its constituent stocks.

#### Files

**HistoricalData.csv**

Contains daily Open-High-Low-Close (OHLC) data for the S&P 500 index.

**all_stocks_5yr.csv**

Contains daily Open-High-Low-Close-Volume (OHLCV) data for individual stocks that belong to the S&P 500.

#### Dataset Period

- Start date: 2013-02-08
- End date: 2018-02-07
- Total records: ~619,000 rows

Each row corresponds to a single trading day for a given stock ticker.

#### Important Assumptions

The dataset is simplified for educational purposes:

- The composition of the S&P 500 is assumed to remain constant over time.
- The COVID-19 period is removed.
- This introduces **survivor bias**, since companies that disappeared from the index are not included.

## Project Structure

```sh
sp500-strategies
├── data
│   ├── HistoricalData.csv
│   └── all_stocks_5yr.csv
│
├── requirements.txt
├── README.md
│
├── results
│   ├── cross-validation
│   │   ├── metric_train.csv
│   │   ├── metric_train.png
│   │   ├── ml_metrics_train.csv
│   │   └── top_10_feature_importance.csv
│   │
│   ├── selected-model
│   │   ├── ml_signal.csv
│   │   ├── selected_model.pkl
│   │   └── selected_model.txt
│   │
│   └── strategy
│       ├── report.md
│       ├── results.csv
│       └── strategy.png
│
└── scripts
    ├── create_signal.py
    ├── features_engineering.py
    ├── gridsearch.py
    ├── model_selection.py
    └── strategy.py
```

### Pipeline

- The project will have the following pipeline.

```txt
Raw stock data
       ↓
Feature engineering
(Bollinger, RSI, MACD)
       ↓
Build dataset without leakage
       ↓
Train ML models
       ↓
Cross validation
       ↓
Generate ML signal
       ↓
Convert signal to trading strategy
       ↓
Backtest strategy
       ↓
Compare vs S&P 500
```
