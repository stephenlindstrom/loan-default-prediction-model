<strong> **DO NOT DISTRIBUTE OR PUBLICLY POST SOLUTIONS TO THESE LABS. MAKE ALL FORKS OF THIS REPOSITORY WITH SOLUTION CODE PRIVATE. PLEASE REFER TO THE STUDENT CODE OF CONDUCT AND ETHICAL EXPECTATIONS FOR COLLEGE OF INFORMATION TECHNOLOGY STUDENTS FOR SPECIFICS. ** </strong>

# Loan Default Predictor

This project builds a machine learning system to predict loan default using supervised learning.

---

## Features

- **Data cleaning and preprocessing**
- **Feature engineering**
- **Train/validation/test splitting**
- **Model training (Logistic Regression, HistGradientBoosting)**
- **Model evaluation using multiple metrics**
- **Cross-validation**
- **Hyperparameter tuning using RandomizedSearchCV**

---

## Baseline Model (Logistic Regression)

A Logistic Regression model is included as a simple baseline to benchmark performance. It provides an interpretable, low-complexity reference point to ensure that the more advanced HistGradientBoosting model offers meaningful improvement.

---

## Primary Model (HistGradientBoosting)

This project uses the Histogram-based Gradient Boosting Classification Tree available in the scikit-Learn library as the primary predictive model. Because the dataset includes labeled outcomes (default vs. non-default), a supervised learning method is appropriate, and the categorical nature of the target variable makes a classification algorithm the correct choice.

Logistic Regression provides a baseline, but it assumes a linear relationship between features and the log-odds of default. In real lending scenarios, nonlinear patterns and feature interactions are expected, such as diminishing returns to credit score improvements or interactions between loan amount and income.

Single decision trees are capable of capturing these nonlinearities but tend to overfit and generalize poorly. Boosted tree models, like the Histogram-based Gradient Boosting Classifier, overcome this limitation by combining many shallow trees trained sequentially, where each tree corrects the errors of the previous one. This produces a more robust, flexible model capable of learning complex relationships in the data.

The tuned HistGradientBoosting model ultimately delivered the strongest performance, particularly in PR-AUC, making it the preferred model for final deployment.


---

## Project Structure

```
d683-advanced-ai-and-ml/
├── .gitignore
├── README.md
├── requirements.txt
│
├── data/
│   ├── raw/
│   │   └── loan_default.csv
│   └── processed/
│       ├── lr_feature_names.txt
│       └── preprocessed.csv
│
├── models/
│   ├── loan_default_log_reg.joblib
│   ├── loan_default_hgb.joblib
│   ├── loan_default_hgb_tuned.joblib
│   └── prep/
│       ├── prep_lr.joblib
│       └── prep_hgb.joblib
│
└── src/
    ├── preprocess.py
    ├── models.py
    ├── train_model.py
    ├── evaluate_model.py
    ├── cross_validate_models.py
    └── tune_hgb.py

```

---

## Software Requirements

| Software       | Version   | Purpose                          |
|----------------|-----------|----------------------------------|
| **Python**     | 3.9–3.12  | Required runtime environment      |
| **pip**        | Latest    | Installs Python dependencies      |
| **scikit-learn** | ≥ 1.2    | ML models, preprocessing, tuning  |
| **pandas**     | ≥ 2.0     | Data loading and manipulation     |
| **numpy**      | ≥ 1.23    | Numerical operations              |
| **joblib**     | ≥ 1.3     | Saving and loading model artifacts |


Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Hardware Requirements

### Minimum
- **4 GB RAM**
- **Dual-core CPU**
- **500 MB disk space**

### Recommended
- **8+ GB RAM**
- **Quad-core CPU**

---

## How to Run the Application

Below are instructions for running the full ML workflow.

1. **Clone the repository (working_branch only)**
    
    To clone only the working branch of this project, use:
    
    ```bash
    git clone --single-branch --branch working_branch https://gitlab.com/wgu-gitlab-environment/student-repos/slinds24/d683-advanced-ai-and-ml.git
    ```

    Then navigate into the project folder:
    ```bash
    cd d683-advanced-ai-and-ml
    ```

2. **Create a virtual environment (recommended)**

    ```bash
    python -m venv .venv
    ```

    Activate it:
    #### macOS / Linux
    ```bash
    source .venv/bin/activate
    ```

3. **Install Python dependencies**

    ```bash
    pip install -r requirements.txt
    ```

4. **Place the raw dataset**

    Your CSV should be located at:
    ```
    data/raw/loan_default.csv
    ```

5. **Run preprocessing**

    This step:
    - Cleans input data
    - Handles missing values
    - Validates categories
    - Performs feature engineering
    - Splits into train/validation/test
    - Saves the processed dataset
    - Builds preprocessing pipelines

    Run:
    ```bash
    python -m src.preprocess
    ```

    Expected outputs:
    - data/processed/preprocessed.csv
    - Preprocessors saved under models/prep/

6. **Train baseline models (LR & HGB)**
  
    ```bash
    python -m src.train_model
    ```

    Outputs:
    - models/loan_default_log_reg.joblib
    - models/loan_default_hgb.joblib

7. **Evaluate trained models**

    Computes:
    - Accuracy
    - Precision
    - Recall
    - F1 Score
    - ROC-AUC
    - PR-AUC (Average Precision)
    - Brier Score

    Run:
    ```bash
    python -m src.evaluate_model
    ```

8. **Run cross-validation**

    Uses 5-fold StratifiedKFold to evaluate model stability.

    ```bash
    python -m src.cross_validate_models
    ```

9. **Tune HistGradientBoosting hyperparameters**

    Uses RandomizedSearchCV to optimize:
    - learning rate
    - tree depth
    - number of boosting iterations
    - minimum leaf size
    - L2 regularization

    Run:
    ```bash
    python -m src.tune_hgb
    ```

    Outputs:
    - best hyperparameters
    - best PR-AUC
    - tuned model saved as:
    ```
    models/loan_default_hgb_tuned.joblib
    ```

---

## Using the Trained Model

You can generate a prediction by sampling a row from the preprocessed dataset:

```python
import joblib
import pandas as pd

# Load tuned model
model = joblib.load("models/loan_default_hgb_tuned.joblib")

# Load processed dataset
df = pd.read_csv("data/processed/preprocessed.csv", index_col=0)

# Feature columns only (exclude target + split label)
feature_cols = [c for c in df.columns if c not in ("Default", "split")]

# Select a single sample from the test split
X_new = df[df["split"] == "test"][feature_cols].sample(1, random_state=42)

print("Input features used for prediction:")
print(X_new)

# Predict probability of default
prob_default = model.predict_proba(X_new)[:, 1]
print("\nPredicted probability of default:", prob_default[0])
```