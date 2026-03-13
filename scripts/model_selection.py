import joblib
from pathlib import Path


MODEL_PATH = Path("results/cross-validation/temp_model.pkl")

OUTPUT_DIR = Path("results/selected-model")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("Loading model...")
    model = joblib.load(MODEL_PATH)

    joblib.dump(model, "results/selected-model/selected_model.pkl")

    with open("results/selected-model/selected_model.txt", "w") as f:

        f.write(str(model))

    print("Model saved.")


if __name__ == "__main__":
    main()