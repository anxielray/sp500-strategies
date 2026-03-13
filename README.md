# SP500 Strategies

A research project exploring algorithmic trading strategies on historical S&P 500 data.

## Project Goals

- Analyze historical S&P 500 market data
- Implement multiple trading strategies
- Backtest strategies
- Evaluate performance metrics

## Project Structure

```sh
sp500
├── data
├── docs
├── notebooks
├── src
│   ├── backtest
│   ├── data_loader
│   ├── indicators
│   ├── metrics
│   └── strategies
├── tests
├── .gitignore
├── environment.yml
├── README.md
└── requirements.txt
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
