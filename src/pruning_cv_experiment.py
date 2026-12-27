
# Cost Complexity Pruning with 5-Fold Stratified Cross-Validation

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)

# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "reports" / "results"
FIGURE_DIR = ROOT / "reports" / "figures"

for folder in [MODEL_DIR, RESULT_DIR, FIGURE_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

FEATURES = [
    "Area",
    "Perimeter",
    "Major_Axis_Length",
    "Minor_Axis_Length",
    "Eccentricity",
    "Convex_Area",
    "Extent"
]

TARGET = "Class"

# ==================================================
# 2. LOAD DATA
# ==================================================

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")

X_train = train_df[FEATURES]
y_train = train_df[TARGET]

X_val = val_df[FEATURES]
y_val = val_df[TARGET]

print("\n===== DATA INFORMATION =====")
print("Train:", X_train.shape)
print("Validation:", X_val.shape)

# ==================================================
# 3. CREATE CCP ALPHA CANDIDATES
# ==================================================

base_tree = DecisionTreeClassifier(
    criterion="gini",
    random_state=RANDOM_STATE
)

path = base_tree.cost_complexity_pruning_path(
    X_train,
    y_train
)

ccp_alphas = np.unique(
    np.maximum(path.ccp_alphas, 0)
)

print("\n===== ALPHA CANDIDATES =====")
print("Number of alpha values:", len(ccp_alphas))

# ==================================================
# 4. STRATIFIED 5-FOLD CROSS VALIDATION
# ==================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

model = DecisionTreeClassifier(
    criterion="gini",
    random_state=RANDOM_STATE
)

param_grid = {
    "ccp_alpha": ccp_alphas
}

search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    scoring="f1_macro",
    cv=cv,
    refit=True,
    n_jobs=-1,
    return_train_score=True,
    error_score="raise"
)

print("\n===== RUNNING 5-FOLD CROSS VALIDATION =====")

search.fit(X_train, y_train)

print("\n===== BEST CV CONFIGURATION =====")
print("Best alpha:", search.best_params_["ccp_alpha"])
print("Best CV F1-macro:", search.best_score_)

# ==================================================
# 5. SAVE CV RESULTS
# ==================================================

cv_results = pd.DataFrame(search.cv_results_)

cv_results = cv_results.sort_values(
    by="rank_test_score"
)

cv_results.to_csv(
    RESULT_DIR / "pruning_cv_results.csv",
    index=False
)

# ==================================================
# 6. FINAL MODEL
# ==================================================

best_model = search.best_estimator_

# GridSearchCV refit=True has already fitted
# the selected model on the complete training set.

# ==================================================
# 7. VALIDATION EVALUATION
# ==================================================

y_pred = best_model.predict(X_val)

positive_index = list(
    best_model.classes_
).index("Osmancik")

y_proba = best_model.predict_proba(
    X_val
)[:, positive_index]

y_binary = (y_val == "Osmancik").astype(int)

metrics = {
    "Accuracy": accuracy_score(y_val, y_pred),

    "Precision_macro": precision_score(
        y_val, y_pred,
        average="macro",
        zero_division=0
    ),

    "Recall_macro": recall_score(
        y_val, y_pred,
        average="macro",
        zero_division=0
    ),

    "F1_macro": f1_score(
        y_val, y_pred,
        average="macro",
        zero_division=0
    ),

    "ROC_AUC": roc_auc_score(
        y_binary, y_proba
    )
}

print("\n===== VALIDATION RESULTS =====")

for metric, value in metrics.items():
    print(f"{metric}: {value:.4f}")

print("\n===== CLASSIFICATION REPORT =====")

print(
    classification_report(
        y_val,
        y_pred,
        zero_division=0
    )
)

# ==================================================
# 8. SAVE MODEL
# ==================================================

joblib.dump(
    best_model,
    MODEL_DIR / "decision_tree_pruned_cv.joblib"
)

# ==================================================
# 9. SAVE SUMMARY
# ==================================================

summary = {
    "method": "Stratified 5-Fold Cross-Validation",
    "selection_metric": "F1-macro",
    "best_ccp_alpha": float(
        search.best_params_["ccp_alpha"]
    ),
    "best_cv_f1_macro": float(
        search.best_score_
    ),
    "cv_std_f1_macro": float(
        cv_results.iloc[0]["std_test_score"]
    ),
    "tree_depth": int(
        best_model.get_depth()
    ),
    "number_of_leaves": int(
        best_model.get_n_leaves()
    ),
    "number_of_nodes": int(
        best_model.tree_.node_count
    ),
    "validation_metrics": {
        key: float(value)
        for key, value in metrics.items()
    }
}

with open(
    RESULT_DIR / "best_pruning_cv_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        summary,
        f,
        indent=4,
        ensure_ascii=False
    )

# ==================================================
# 10. PLOT CROSS-VALIDATION RESULTS
# ==================================================

fig, ax = plt.subplots(figsize=(10, 6))

ax.errorbar(
    cv_results["param_ccp_alpha"].astype(float),
    cv_results["mean_test_score"],
    yerr=cv_results["std_test_score"],
    marker="o",
    capsize=3,
    label="5-Fold CV F1-macro"
)

ax.axvline(
    search.best_params_["ccp_alpha"],
    linestyle="--",
    label="Best CCP Alpha"
)

ax.set_xscale(
    "symlog",
    linthresh=0.0001
)

ax.set_title("Cost Complexity Pruning - 5 Fold CV")
ax.set_xlabel("CCP Alpha")
ax.set_ylabel("Mean F1-macro")
ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "33_pruning_cv_f1_macro.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ==================================================
# 11. COMPLETED
# ==================================================

print("\n===== CROSS VALIDATION COMPLETED =====")
print("Best alpha:", search.best_params_["ccp_alpha"])
print("Best CV F1:", search.best_score_)
print("Model saved:", MODEL_DIR / "decision_tree_pruned_cv.joblib")
print("Results saved:", RESULT_DIR)
print("Figures saved:", FIGURE_DIR)
