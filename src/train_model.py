from pathlib import Path
import pandas as pd
import joblib

from src.models import build_log_reg_model, build_hgb_model

PROCESSED_PATH = Path("data/processed/preprocessed.csv")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def load_splits():
    df = pd.read_csv(PROCESSED_PATH, index_col=0)

    feature_cols = [c for c in df.columns if c not in ("Default", "split")]

    train = df[df["split"] == "train"]
    valid = df[df["split"] == "valid"]
    test = df[df["split"] == "test"]

    X_train, y_train = train[feature_cols], train["Default"]
    X_valid, y_valid = valid[feature_cols], valid["Default"]
    X_test, y_test = test[feature_cols], test["Default"]

    return (X_train, y_train), (X_valid, y_valid), (X_test, y_test)


def main():
    # Load splits once for both models
    (X_train, y_train), _, _ = load_splits()

    # -----------------------------------------
    # Train Logistic Regression
    # -----------------------------------------
    log_reg_model = build_log_reg_model()
    log_reg_model.fit(X_train, y_train)

    lr_out_path = MODEL_DIR / "loan_default_log_reg.joblib"
    joblib.dump(log_reg_model, lr_out_path)
    print(f"Saved Logistic Regression model to {lr_out_path}")

    # -----------------------------------------
    # Train HistGradientBoosting
    # -----------------------------------------
    hgb_model = build_hgb_model()
    hgb_model.fit(X_train, y_train)

    hgb_out_path = MODEL_DIR / "loan_default_hgb.joblib"
    joblib.dump(hgb_model, hgb_out_path)
    print(f"Saved HGB model to {hgb_out_path}")


if __name__ == "__main__":
    main()