import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

# --------------------------------------------------------------------------------
# 1. Load raw data
# --------------------------------------------------------------------------------

DATA_PATH = "./data/raw/loan_default.csv"

df = pd.read_csv(DATA_PATH)
print(df.shape)
print(df.head(3))

# --------------------------------------------------------------------------------
# 2. Define feature and target columns
#     - num_cols: numeric predictors available at application time
#     - cat_cols: categorical predictors available at application time
#     - target_col: binary default indicator (0/1)
# --------------------------------------------------------------------------------

num_cols = [
  "Age","Income","LoanAmount","CreditScore",
  "MonthsEmployed","NumCreditLines","LoanTerm","DTIRatio" 
]

cat_cols = [
  "Education","EmploymentType","MaritalStatus",
  "HasMortgage","HasDependents","LoanPurpose","HasCoSigner"
]

target_col = "Default"

# Ensure target is integer type (0/1)
df[target_col] = df[target_col].astype(int)

# --------------------------------------------------------------------------------
# 3. Normalize simple boolean-style categoricals (Yes/No -> 1/0)
# --------------------------------------------------------------------------------

yn_map = {"yes":1, "no":0}
for c in ["HasMortgage","HasDependents","HasCoSigner"]:
  if c in df.columns and df[c].dtype == object:
    df[c] = (
      df[c]
      .astype(str)
      .str.lower()
      .str.strip()
      .map(yn_map)
    )

# --------------------------------------------------------------------------------
# 4. Define allowed categories for validation
#    Any value not in these lists will be flagged and set to NaN.
# --------------------------------------------------------------------------------

allowed_categories = {
  "Education": [
    "High School",
    "Bachelor's",
    "Master's",
    "PhD"
  ],
  "EmploymentType": [
    "Unemployed",
    "Self-employed",
    "Part-time",
    "Full-time"
  ],
  "MaritalStatus": [
    "Married",
    "Single",
    "Divorced"
  ],
  "HasMortgage": [1,0],
  "HasDependents": [1,0],
  "LoanPurpose": [
    "Business",
    "Home",
    "Education",
    "Other",
    "Auto"
  ],
  "HasCoSigner": [1,0], 
}

# --------------------------------------------------------------------------------
# 5. Numeric cleaning: invalidate out-of-range values
#   - Values outside domain -> NaN
#   - Also create <col>_invalid flags
# --------------------------------------------------------------------------------

def invalidate(series, lo=None, hi=None):
  """
  Convert series to numeric, mark out-of-range values, and return:
    - flag: 1 if value is out of range, else 0
    - cleaned: numeric series with out-of-range values replaced by NaN
  """
  s = pd.to_numeric(series, errors="coerce")
  bad = pd.Series(False, index=s.index)
  if lo is not None: 
    bad |= s < lo
  if hi is not None: 
    bad |= s > hi
  return bad.astype(int), s.mask(bad)

bounds = {
  "Age": (18,120),
  "CreditScore": (300, 850),
  "DTIRatio": (0.0, 1.5),
  "LoanAmount": (0, None),
  "Income": (0, None),
  "MonthsEmployed": (0, None),
  "NumCreditLines": (0, None),
}

# Clean numeric out-of-range values and keep flags
for col, (lo, hi) in bounds.items():
  if col in df.columns:
    bad_flag, cleaned = invalidate(df[col], lo, hi)
    df[col] = cleaned
    df[f"{col}_invalid"] = bad_flag

# --------------------------------------------------------------------------------
# 6. Feature engineering: Loan_to_income ratio
# --------------------------------------------------------------------------------

df["loan_to_income"] = (
  df["LoanAmount"] / df["Income"]
).replace([np.inf, -np.inf], np.nan)
# Clip extreme ratios to reduce influence of outliers
df["loan_to_income"] = df["loan_to_income"].clip(upper=5)

if "loan_to_income" not in num_cols:
  num_cols = num_cols + ["loan_to_income"]

# --------------------------------------------------------------------------------
# 7. Categorical cleaning and validation
#   - Normalize whitespace
#   - Map placeholder entries to NaN
#   - Enforce allowed category sets
#   - Create <col>_invalid flags for unexpected values
# --------------------------------------------------------------------------------

def clean_and_validate_categories(df, cat_cols, allowed_categories):
    """
    Clean and validate categorical columns:
      - Strip and normalize whitespace
      - Map placeholder entries to NaN
      - For numeric categories (0/1):
          - convert to numeric, set invalid to NaN, create <col>_invalid
      - For text categories:
          - normalize to lowercase, compare to allowed set (lowercase),
            set invalid to NaN, create <col>_invalid
      - Store cleaned categories as pandas 'category' dtype
    """
    df = df.copy()
    
    for c in cat_cols:
      # Initial string cleanup and placeholder -> NaN
      s = df[c].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
      s = s.replace(
        ["", " ", "None", "none", "Na", "NA", "N/A", "?", "-", "Null", "null", "nan", "NaN"],
        np.nan
      )

      # Numeric categories (0/1 flags)
      if all(isinstance(v, (int, np.integer)) for v in allowed_categories[c]):
          s_num = pd.to_numeric(s, errors="coerce")
          allowed = set(allowed_categories[c])  # {0,1}
          invalid_mask = s_num.notna() & ~s_num.isin(allowed)
          df[f"{c}_invalid"] = invalid_mask.astype(int)
          s_num[invalid_mask] = np.nan
          df[c] = s_num.astype("category")

      else:
          # Text categories: normalize to lowercase and validate
          s_norm = s.str.lower()
          allowed = {str(v).strip().lower() for v in allowed_categories[c]}
          invalid_mask = s_norm.notna() & ~s_norm.isin(allowed)
          df[f"{c}_invalid"] = invalid_mask.astype(int)
          s_norm[invalid_mask] = np.nan
          df[c] = s_norm.astype("category")
    
    return df

df = clean_and_validate_categories(df, cat_cols, allowed_categories)

# --------------------------------------------------------------------------------
# 8. Build feature matrix (X) and target vector (y)
# --------------------------------------------------------------------------------

X = df[num_cols + cat_cols].copy()
y = df[target_col].copy()

# --------------------------------------------------------------------------------
# 9. Train/valid/test split (stratified by Default)
# --------------------------------------------------------------------------------

X_train, X_temp, y_train, y_temp = train_test_split(
  X, y, test_size=0.4, stratify=y, random_state=42
)
X_valid, X_test, y_valid, y_test = train_test_split(
  X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
)

print(X_train.shape, X_valid.shape, X_test.shape)
for name, yy in [("train", y_train), ("valid", y_valid), ("test", y_test)]:
  print(name, yy.mean()) # default rate in each split

# --------------------------------------------------------------------------------
# 10. Outlier clipping on numeric variables (fit on train only)
# --------------------------------------------------------------------------------

num_cols_to_clip = ["Income","LoanAmount","NumCreditLines"]
caps = {}
for col in num_cols_to_clip:
  if col in X_train.columns:
    lo = X_train[col].quantile(0.005)
    hi = X_train[col].quantile(0.995)
    caps[col] = (lo, hi)

def apply_caps(frame, caps):
  """Clip specified numeric columns to [lo, hi] based on train quantiles."""
  f = frame.copy()
  for col,(lo,hi) in caps.items():
    f[col] = f[col].clip(lower=lo, upper=hi)
  return f

X_train = apply_caps(X_train, caps)
X_valid = apply_caps(X_valid, caps)
X_test = apply_caps(X_test, caps)

# --------------------------------------------------------------------------------
# 11. Add missing-value indicator flags for selected numeric columns
# --------------------------------------------------------------------------------

miss_flag_cols = ["Income","LoanAmount","DTIRatio","MonthsEmployed","CreditScore"]

def add_missing_flags(frame, cols):
  """Add <col>_is_missing indicator columns (1 if value is NaN, else 0)."""
  f = frame.copy()
  for c in cols:
    if c in f.columns:
      f[f"{c}_is_missing"] = f[c].isna().astype(int)
  return f

X_train = add_missing_flags(X_train, miss_flag_cols)
X_valid = add_missing_flags(X_valid, miss_flag_cols)
X_test = add_missing_flags(X_test, miss_flag_cols)

# --------------------------------------------------------------------------------
# 12. Save combined preprocessed dataset
#     Includes features, target, and split label.
# --------------------------------------------------------------------------------

out_dir = Path("./data/processed")
out_dir.mkdir(parents=True, exist_ok=True)

train_df = X_train.copy() 
train_df[target_col] = y_train.values
train_df["split"] = "train"

valid_df = X_valid.copy() 
valid_df[target_col] = y_valid.values
valid_df["split"] = "valid"
test_df = X_test.copy()
test_df[target_col] = y_test.values
test_df["split"] = "test"

preprocessed = pd.concat([train_df, valid_df, test_df]).sort_index()
preprocessed.to_csv(out_dir / "preprocessed.csv", index=True)
print("Saved:", out_dir / "preprocessed.csv")

# --------------------------------------------------------------------------------
# 13. Build column lists for model preprocessors
#     - num_cols_with_flags = numeric features + missing indicators
# --------------------------------------------------------------------------------

flag_cols = [
  f"{c}_is_missing" for c in miss_flag_cols if f"{c}_is_missing" in X_train.columns
]
num_cols_with_flags = num_cols + flag_cols

artifacts_dir = Path("./models/prep")
artifacts_dir.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------------
# 14. Logistic Regression preprocessor
#     - Numeric: median imputation + standardization
#     - Categorical: most-frequent imputation + one-hot encoding
# --------------------------------------------------------------------------------

num_pipe_lr = Pipeline(
  [
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler())
  ]
)
cat_pipe_lr = Pipeline(
  [
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("ohe", OneHotEncoder(handle_unknown="ignore"))
  ]
)
prep_lr = ColumnTransformer(
  [
    ("num", num_pipe_lr, num_cols_with_flags),
    ("cat", cat_pipe_lr, cat_cols),
  ], remainder="drop",
)

# Fit LR preprocessor on train only
Xt_train_lr = prep_lr.fit_transform(X_train, y_train)
Xt_valid_lr = prep_lr.transform(X_valid)
Xt_test_lr  = prep_lr.transform(X_test)

# Save feature names (numeric+flags first, then one-hot encoded categorical names)
ohe = prep_lr.named_transformers_["cat"].named_steps["ohe"]
num_names = list(prep_lr.transformers_[0][2])  # columns passed to numeric pipe
cat_names = list(ohe.get_feature_names_out(cat_cols))
with open(out_dir / "lr_feature_names.txt", "w") as f:
    for name in (num_names + cat_names):
        f.write(name + "\n")

# Save the fitted LR preprocessor to reuse later
joblib.dump(prep_lr, artifacts_dir / "prep_lr.joblib")
print("Saved:", artifacts_dir / "prep_lr.joblib")
print("Saved:", out_dir / "lr_feature_names.txt")

# --------------------------------------------------------------------------------
# 15. HistGradientBoosting preprocessor
#     - Numeric: passthrough (no scaling)
#     - Categorical: ordinal encoding with explicit code for unknowns
# --------------------------------------------------------------------------------

cat_pipe_hgb = Pipeline(
  [
    ("ord", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
  ]
)
prep_hgb = ColumnTransformer(
  [
    ("num", "passthrough", num_cols_with_flags),
    ("cat", cat_pipe_hgb, cat_cols),
  ], 
  remainder="drop",
)

# Fit HGB preprocessor on train only
Xt_train_hgb = prep_hgb.fit_transform(X_train, y_train)
Xt_valid_hgb = prep_hgb.transform(X_valid)
Xt_test_hgb  = prep_hgb.transform(X_test)

# Save the fitted HGB preprocessor
joblib.dump(prep_hgb, artifacts_dir / "prep_hgb.joblib")
print("Saved:", artifacts_dir / "prep_hgb.joblib")