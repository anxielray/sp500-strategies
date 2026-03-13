import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt


SIGNAL_PATH = Path("results/selected-model/ml_signal.csv")
DATA_PATH = Path("data/processed_dataset.csv")

OUTPUT_RESULTS = Path("results/strategy/results.csv")
OUTPUT_PLOT = Path("results/strategy/strategy.png")


def load_data():

    signal = pd.read_csv(SIGNAL_PATH)
    signal["date"] = pd.to_datetime(signal["date"])

    data = pd.read_csv(DATA_PATH)
    data["date"] = pd.to_datetime(data["date"])

    return signal, data


def build_strategy(signal, data):

    df = signal.merge(
        data[["date", "Name", "future_return"]],
        on=["date", "Name"],
        how="left",
    )

    df["position"] = (df["signal"] > 0.5).astype(int)

    df["strategy_return"] = df["position"] * df["future_return"]

    return df


def compute_pnl(df):

    pnl = df.groupby("date")["strategy_return"].mean()

    cumulative = (1 + pnl).cumprod()

    return cumulative


def compute_sp500():

    sp = pd.read_csv("data/HistoricalPrices.csv")

    sp["date"] = pd.to_datetime(sp["Date"])

    sp["return"] = sp[" Close"].pct_change()

    pnl = (1 + sp["return"]).cumprod()

    return pnl


def plot_strategy(strategy_pnl, sp500_pnl):

    plt.figure()

    plt.plot(strategy_pnl.index, strategy_pnl.values, label="Strategy")

    plt.plot(sp500_pnl.index, sp500_pnl.values, label="S&P500")

    plt.legend()

    plt.xlabel("Date")

    plt.ylabel("PnL")

    plt.title("Strategy vs S&P500")

    plt.savefig(OUTPUT_PLOT)


def main():

    print("Loading data...")

    signal, data = load_data()

    print("Building strategy...")

    strategy_df = build_strategy(signal, data)

    pnl = compute_pnl(strategy_df)

    sp500 = compute_sp500()

    plot_strategy(pnl, sp500)

    pnl.to_csv(OUTPUT_RESULTS)

    print("Strategy results saved.")


if __name__ == "__main__":
    main()