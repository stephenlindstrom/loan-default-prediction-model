from pathlib import Path
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

PREP_LR_PATH = Path("models/prep/prep_lr.joblib")
PREP_HGB_PATH = Path("models/prep/prep_hgb.joblib")


def build_log_reg_model():
    """
    Logistic Regression model wrapped with the LR preprocessor.
    """
    prep_lr = joblib.load(PREP_LR_PATH)

    clf = LogisticRegression(
        class_weight="balanced",  # handle class imbalance
        max_iter=1000,
        n_jobs=-1,
        random_state=42,
    )

    model = Pipeline(
        steps=[
            ("prep", prep_lr),
            ("clf", clf),
        ]
    )
    return model


def build_hgb_model():
    """
    HistGradientBoosting model wrapped with the HGB preprocessor.
    """
    prep_hgb = joblib.load(PREP_HGB_PATH)

    clf = HistGradientBoostingClassifier(
        learning_rate=0.1,
        max_depth=None,
        max_iter=200,
        random_state=42,
    )

    model = Pipeline(
        steps=[
            ("prep", prep_hgb),
            ("clf", clf),
        ]
    )
    return model