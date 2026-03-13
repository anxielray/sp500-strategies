import pandas as pd
import numpy as np
from pathlib import Path
import joblib

from sklearn.model_selection import TimeSeriesSplit


DATA_PATH = Path("data/processed_dataset.csv")
MODEL_PATH = Path("results/selected-model/selected_model.pkl")

OUTPUT_PATH = Path("results/selected-model/ml_signal.csv")


def load_data():

    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])

    return df


def prepare_features(df):

    features = [
        "return",
        "rsi",
        "macd",
        "macd_signal",
        "bollinger_high",
        "bollinger_low",
    ]

    X = df[features]
    y = df["target"]

    return X, y, features


def generate_signal(df):

    X, y, features = prepare_features(df)

    model = joblib.load(MODEL_PATH)

    tscv = TimeSeriesSplit(n_splits=10)

    signals = []

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):

        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train = y.iloc[train_idx]

        model.fit(X_train, y_train)

        prob = model.predict_proba(X_val)[:, 1]

        temp = df.iloc[val_idx][["date", "Name"]].copy()

        temp["signal"] = prob

        signals.append(temp)

    signal_df = pd.concat(signals)

    return signal_df


def main():

    print("Loading dataset...")
    df = load_data()

    print("Generating ML signal...")
    signal_df = generate_signal(df)

    signal_df.to_csv(OUTPUT_PATH, index=False)

    print("Signal saved to:", OUTPUT_PATH)

    print(signal_df.head())


if __name__ == "__main__":
    main()