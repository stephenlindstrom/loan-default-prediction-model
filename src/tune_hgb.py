from pathlib import Path
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

PROCESSED_PATH = Path("data/processed/preprocessed.csv")
PREP_HGB_PATH = Path("models/prep/prep_hgb.joblib")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def load_train_split():
    """Load the training features and target from the preprocessed dataset"""
    df = pd.read_csv(PROCESSED_PATH, index_col=0)

    feature_cols = [c for c in df.columns if c not in ("Default", "split")]

    train = df[df["split"] == "train"]

    X_train, y_train = train[feature_cols], train["Default"]

    return X_train, y_train


def build_hgb_pipeline():
    """Build a pipeline with the saved HGB preprocessor and a base HGB classifier."""
    prep_hgb = joblib.load(PREP_HGB_PATH)

    # Not hard-coding learning rate, max depth, etc.
    # Randomized search CV will tune these
    clf = HistGradientBoostingClassifier(random_state=42)

    model = Pipeline(
        steps=[
            ("prep", prep_hgb),
            ("clf", clf),
        ]
    )
    return model


def main():
    """Tune the HistGradientBoosting model using RandomizedSearchCV and save the best estimator."""
    X_train, y_train = load_train_split()

    model = build_hgb_pipeline()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Hyperparameters being tuned
    param_distributions = {
        "clf__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "clf__max_depth": [3, 5, None],
        "clf__max_iter": [100, 200, 300, 400],
        "clf__min_samples_leaf": [20, 50, 100],
        "clf__l2_regularization": [0.0, 0.1, 0.5, 1.0],
    }

    # Optimize for average_precision due to class imbalance.
    random_search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_distributions,
        n_iter=20,
        scoring="average_precision",
        cv=cv,
        verbose=2,
        random_state=42,
        n_jobs=-1
    )

    random_search.fit(X_train, y_train)

    print("Best parameters found:", random_search.best_params_)
    print("Best CV score (PR-AUC):", random_search.best_score_)

    best_model = random_search.best_estimator_
    out_path = MODEL_DIR / "loan_default_hgb_tuned.joblib"
    joblib.dump(best_model, out_path)
    print(f"Saved tuned HGB model to {out_path}")


if __name__ == "__main__":
    main()