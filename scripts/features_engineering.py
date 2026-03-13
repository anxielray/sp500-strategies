import pandas as pd
from pathlib import Path


DATA_PATH = Path("data/all_stocks_5yr.csv")


def load_data():
    """
    Load stock dataset and parse dates.
    """
    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    return df


def compute_returns(df):
    """
    Compute daily returns for each stock.
    """
    df = df.sort_values(["Name", "date"])

    df["return"] = (
        df.groupby("Name")["close"]
        .pct_change()
    )
    
    return df


def main():

    df = load_data()

    df = compute_returns(df)

    print(df.head())

    return df


if __name__ == "__main__":
    main()