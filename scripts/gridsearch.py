import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss
from sklearn.ensemble import RandomForestClassifier

import matplotlib.pyplot as plt
import joblib


DATA_PATH = Path("data/processed_dataset.csv")
RESULT_PATH = Path("results/cross-validation")
RESULT_PATH.mkdir(parents=True, exist_ok=True)


def load_dataset():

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


def build_pipeline():
    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", RandomForestClassifier(n_estimators=100, n_jobs=-1)),
        ]
    )
    return pipeline


def run_cross_validation(X, y, features):
    tscv = TimeSeriesSplit(n_splits=10)
    metrics = []
    all_feature_importances = pd.DataFrame()

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        pipeline = build_pipeline()
        pipeline.fit(X_train, y_train)

        prob = pipeline.predict_proba(X_val)[:, 1]
        pred = pipeline.predict(X_val)

        auc = roc_auc_score(y_val, prob)
        acc = accuracy_score(y_val, pred)
        ll = log_loss(y_val, prob)

        metrics.append([fold, auc, acc, ll])

        # --- Feature Importance for this fold ---
        importances = pipeline.named_steps["model"].feature_importances_
        fold_df = pd.DataFrame({
            "fold": fold,
            "feature": features,
            "importance": importances
        }).sort_values(by="importance", ascending=False).head(10)
        all_feature_importances = pd.concat([all_feature_importances, fold_df], axis=0)

    metrics_df = pd.DataFrame(metrics, columns=["fold", "AUC", "Accuracy", "LogLoss"])
    
    # Save top 10 feature importance across folds
    all_feature_importances.to_csv(
        RESULT_PATH / "top_10_feature_importance.csv", index=False
    )

    return metrics_df, pipeline


def plot_metric(metrics_df):
    plt.figure()
    plt.plot(metrics_df["fold"], metrics_df["AUC"], marker="o")
    plt.xlabel("Fold")
    plt.ylabel("AUC")
    plt.title("Cross Validation AUC")
    plt.savefig(RESULT_PATH / "metric_train.png")


def main():
    print("Loading dataset...")
    df = load_dataset()

    X, y, features = prepare_features(df)

    print("Running cross validation...")
    metrics_df, pipeline = run_cross_validation(X, y, features)

    metrics_df.to_csv(RESULT_PATH / "ml_metrics_train.csv", index=False)

    plot_metric(metrics_df)

    print("Saving temporary model...")
    joblib.dump(pipeline, RESULT_PATH / "temp_model.pkl")

    print(metrics_df)
    print("Top 10 feature importances saved to top_10_feature_importance.csv")


if __name__ == "__main__":
    main()