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
│   ├── HistoricalPrice.csv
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

## Feature-Engineering

The first step of the pipeline consists of transforming raw stock prices into features suitable for machine learning models.

### Daily Returns

Daily returns are computed using the closing prices of each stock:

Return*t = (Close_t − Close*{t-1}) / Close\_{t-1}

Returns are preferred over raw prices because:

- Returns are closer to stationary than price series
- Returns allow comparison between assets with different price scales
- Most financial models operate on return distributions rather than price levels

Returns are computed independently for each stock ticker to avoid mixing time series from different companies.

Missing values may appear at the beginning of each ticker's time series because the previous day's price is unavailable.

## Target Construction

The prediction target is defined as the direction of the future return.

For each day D, the model predicts the sign of the return between D+1 and D+2.

target = sign(return(D+1, D+2))

The return is shifted forward to avoid data leakage.

This ensures the model only uses information available at time D when making predictions.

## Feature Engineering

Three technical indicators are computed for each stock:

RSI (Relative Strength Index)

Measures momentum and identifies overbought or oversold conditions.

MACD (Moving Average Convergence Divergence)

Measures trend strength using exponential moving averages.

Bollinger Bands

Measure volatility using standard deviation bands around a moving average.

Indicators are computed independently for each stock ticker.

Rows containing missing values from rolling windows are removed before training the machine learning model.

## Machine Learning Pipeline

The machine learning pipeline is implemented using scikit-learn.

Pipeline steps:

1. **Imputer** – replaces missing values using the median
2. **Scaler** – standardizes features
3. **Model** – Random Forest classifier

## Cross Validation

A **Time Series Split** with 10 folds is used to respect temporal ordering.

This prevents look-ahead bias and ensures that the model is always trained on past data and evaluated on future data.

Metrics recorded for each fold:

- AUC
- Accuracy
- Log Loss

Results are stored in:

results/cross-validation/ml_metrics_train.csv

A plot of the AUC across folds is saved as:

results/cross-validation/metric_train.png

### Binary Target

The prediction task is formulated as a binary classification problem.

target = 1 if return(D+1, D+2) > 0
target = 0 otherwise

This allows the machine learning model to predict the probability that a stock price will increase on the next trading day.

## Strategy Backtesting

The machine learning signal is converted into a simple trading strategy.

Using the machine learning probability signal, a **binary long-only strategy** was constructed:

- **Buy** if signal > 0.5
- **Do nothing** if signal ≤ 0.5
- **Invest $1 per day** proportionally according to signals

Outputs:

- **results.csv** – daily PnL for the strategy and S&P 500
- **strategy.png** – cumulative PnL comparison plot

This allows visualization of whether the ML signal **adds value over the benchmark**.

### Trading Rule

If the predicted probability that the stock price increases is greater than 0.5, the strategy takes a **long position** for one day.

Otherwise, no position is taken.

### Strategy Return

The daily strategy return is computed as:

strategy_return = position × future_return

Where:

- position = 1 if signal > 0.5
- position = 0 otherwise

### Evaluation

The cumulative profit and loss (PnL) of the strategy is compared to the S&P 500 index benchmark.

The results are saved in:

results/strategy/strategy.png

## Model Performance

A Random Forest classifier was evaluated using time-series cross validation with 10 folds.

Average performance across folds:

- **AUC ≈ 0.50**
- **Accuracy ≈ 0.50**

This result is consistent with financial prediction tasks, where short-term stock movements are close to random due to market efficiency.

Even weak predictive signals can still be exploited by trading strategies that rank assets by predicted probability.

## Milestones and Notes

- If interested in the notes and milestones during the completion of this project, you can check them out at [here](https://github.com/anxielray/Notes/tree/main/SP500)
