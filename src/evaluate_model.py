from pathlib import Path
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, brier_score_loss

PROCESSED_PATH = Path("data/processed/preprocessed.csv")

MODEL_LR_PATH = Path("models/loan_default_log_reg.joblib")
MODEL_HGB_PATH = Path("models/loan_default_hgb.joblib")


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


def evaluate_model(name, model, X, y):
    """
    Compute, print, and return key evaluation metrics for a single model and split.
    Includes classification and probability metrics.
    """
    # Class predictions
    y_pred = model.predict(X)

    # Predicted probabilities for ROC-AUC, PR-AUC, Brier Score
    y_prob = model.predict_proba(X)[:, 1]

    # Metrics
    acc = accuracy_score(y, y_pred)
    prec = precision_score(y, y_pred, zero_division=0)
    rec = recall_score(y, y_pred, zero_division=0)
    f1 = f1_score(y, y_pred, zero_division=0)

    roc_auc = roc_auc_score(y, y_prob)
    pr_auc = average_precision_score(y, y_prob)
    brier = brier_score_loss(y, y_prob)

    print(f"\n{name} RESULTS")
    print(f"Accuracy     : {acc:.4f}")
    print(f"Precision    : {prec:.4f}")
    print(f"Recall       : {rec:.4f}")
    print(f"F1 Score     : {f1:.4f}")
    print(f"ROC-AUC      : {roc_auc:.4f}")
    print(f"PR-AUC       : {pr_auc:.4f}")
    print(f"Brier Score  : {brier:.4f}")

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier": brier,
    }


def main():
    (X_train, y_train), (X_valid, y_valid), (X_test, y_test) = load_splits()

    # Load trained models
    lr_model = joblib.load(MODEL_LR_PATH)
    hgb_model = joblib.load(MODEL_HGB_PATH)

    print("\n=========================================")
    print("LOGISTIC REGRESSION PERFORMANCE")
    print("=========================================")
    evaluate_model("Train (LR)", lr_model, X_train, y_train)
    evaluate_model("Valid (LR)", lr_model, X_valid, y_valid)
    evaluate_model("Test  (LR)", lr_model, X_test, y_test)

    print("\n=========================================")
    print("HISTGRADIENTBOOSTING PERFORMANCE")
    print("=========================================")
    evaluate_model("Train (HGB)", hgb_model, X_train, y_train)
    evaluate_model("Valid (HGB)", hgb_model, X_valid, y_valid)
    evaluate_model("Test  (HGB)", hgb_model, X_test, y_test)

    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()