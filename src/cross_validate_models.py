from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from src.models import build_log_reg_model, build_hgb_model

PROCESSED_PATH = Path("data/processed/preprocessed.csv")


def load_train_split():
    """Load the training features and target from the preprocessed dataset"""
    df = pd.read_csv(PROCESSED_PATH, index_col=0)

    feature_cols = [c for c in df.columns if c not in ("Default", "split")]

    train = df[df["split"] == "train"]

    X_train, y_train = train[feature_cols], train["Default"]

    return X_train, y_train


def run_cross_validation(model_name, model_builder, X, y):
    """
    Run k-fold cross-validation for a given model and print mean and standard deviation of metrics.
    """
    # Build a new pipeline for cross-validation
    model = model_builder()

    # StratifiedKFold to account for class imbalance
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Metrics to compute in each fold
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
    }

    results = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=False,
    )

    print(f"\n===== {model_name} CROSS-VALIDATION RESULTS =====")
    for metric_name in scoring.keys():
        scores = results[f"test_{metric_name}"]
        print(f"{metric_name:10s}: mean={scores.mean():.4f}, std={scores.std():.4f}")


def main():
    X_train, y_train = load_train_split()

    # Logistic Regression Cross-Validation
    run_cross_validation("Logistic Regression", build_log_reg_model, X_train, y_train)

    # HistGradientBoosting Cross-Validation
    run_cross_validation("HistGradientBoosting", build_hgb_model, X_train, y_train)


if __name__ == "__main__":
    main()