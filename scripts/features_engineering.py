import pandas as pd
import numpy as np
from pathlib import Path

import ta


DATA_PATH = Path("data/all_stocks_5yr.csv")
OUTPUT_PATH = Path("data/processed_dataset.csv")


def load_data():
    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    return df


def compute_returns(df):

    df = df.sort_values(["Name", "date"])

    df["return"] = (
        df.groupby("Name")["close"]
        .pct_change()
    )

    return df


def create_target(df):

    df["future_return"] = (
        df.groupby("Name")["return"]
        .shift(-2)
    )

    df["target"] = (df["future_return"] > 0).astype(int)

    return df


def compute_indicators(df):

    df = df.sort_values(["Name", "date"])

    result = []

    for ticker, group in df.groupby("Name"):

        group = group.copy()

        # RSI
        group["rsi"] = ta.momentum.RSIIndicator(
            close=group["close"],
            window=14
        ).rsi()

        # MACD
        macd = ta.trend.MACD(close=group["close"])

        group["macd"] = macd.macd()
        group["macd_signal"] = macd.macd_signal()

        # Bollinger Bands
        boll = ta.volatility.BollingerBands(
            close=group["close"],
            window=20
        )

        group["bollinger_high"] = boll.bollinger_hband()
        group["bollinger_low"] = boll.bollinger_lband()

        result.append(group)

    df = pd.concat(result)

    return df


def clean_dataset(df):

    df = df.dropna()

    return df


def main():

    print("Loading data...")
    df = load_data()

    print("Computing returns...")
    df = compute_returns(df)

    print("Creating target variable...")
    df = create_target(df)

    print("Computing technical indicators...")
    df = compute_indicators(df)

    print("Cleaning dataset...")
    df = clean_dataset(df)

    print("Saving dataset...")
    df.to_csv(OUTPUT_PATH, index=False)

    print("Done.")
    print(df.head())


if __name__ == "__main__":
    main()