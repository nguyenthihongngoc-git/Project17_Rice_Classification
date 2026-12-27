
from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    StratifiedKFold,
    GridSearchCV
)

from sklearn.metrics import (
    accuracy_score,
    f1_score
)

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "reports" / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load training data only
df = pd.read_csv(DATA_DIR / "train.csv")


FEATURES = [
    "Area",
    "Perimeter",
    "Major_Axis_Length",
    "Minor_Axis_Length",
    "Eccentricity",
    "Convex_Area",
    "Extent"
]

X = df[FEATURES]
y = df["Class"]

print("\n===== FEATURE VALIDATION =====")
print("Number of features:", X.shape[1])
print("Features:", X.columns.tolist())
print("Training shape:", X.shape)

assert X.shape[1] == 7
assert "group_id" not in X.columns
assert "Class" not in X.columns


# 2. Cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# 3. Base model
rf = RandomForestClassifier(
    criterion="gini",
    random_state=42,
    bootstrap=True,
    n_jobs=1
)

# 4. Hyperparameter grid
param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [5, 10, None],
    "min_samples_leaf": [1, 2, 5],
    "max_features": ["sqrt"]
}

# 5. Grid Search
search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1,
    refit=True,
    return_train_score=True
)

print("\n===== RANDOM FOREST TUNING =====")
print("Configurations: 18")
print("Cross-validation: 5 folds")

search.fit(X, y)

# 6. Results
results = pd.DataFrame(search.cv_results_)

results.to_csv(
    RESULT_DIR / "random_forest_tuning.csv",
    index=False
)

results = results.sort_values(
    by=["rank_test_score", "mean_fit_time"]
)

print("\n===== TOP 10 CONFIGURATIONS =====")

columns = [
    "params",
    "mean_train_score",
    "mean_test_score",
    "std_test_score",
    "mean_fit_time",
    "rank_test_score"
]

print(results[columns].head(10).to_string(index=False))

# 7. Best model
best_model = search.best_estimator_

# 8. Save model
import joblib

joblib.dump(
    best_model,
    MODEL_DIR / "random_forest_tuned.joblib"
)

# 9. Summary
best_index = search.best_index_
best_result = search.cv_results_

summary = {
    "method": "Stratified 5-Fold GridSearchCV",
    "selection_metric": "F1-macro",
    "features": FEATURES,
    "number_of_features": len(FEATURES),
    "best_parameters": search.best_params_,
    "best_cv_f1_macro": float(search.best_score_),

    "best_cv_std": float(
        best_result["std_test_score"][best_index]
    ),

    "mean_train_f1_macro": float(
        best_result["mean_train_score"][best_index]
    ),

    "generalization_gap": float(
        best_result["mean_train_score"][best_index]
        - best_result["mean_test_score"][best_index]
    )
}


with open(
    RESULT_DIR / "random_forest_tuning_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4,
        ensure_ascii=False
    )

print("\n===== BEST RANDOM FOREST =====")
print("Parameters:", search.best_params_)
print("CV F1-macro:", search.best_score_)
print("Model saved successfully.")

print("\n===== COMPLETED =====")
