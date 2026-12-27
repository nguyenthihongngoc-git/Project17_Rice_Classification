
# FINAL MODEL COMPARISON - PROJECT 17
# Compare Decision Tree and Random Forest models

from pathlib import Path
import time
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "reports" / "results"
FIGURE_DIR = ROOT / "reports" / "figures"

RESULT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "Area",
    "Perimeter",
    "Major_Axis_Length",
    "Minor_Axis_Length",
    "Eccentricity",
    "Convex_Area",
    "Extent"
]

# ==================================================
# 2. LOAD DATA
# ==================================================

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "validation.csv")

X_train = train_df[FEATURES]
y_train = train_df["Class"]

X_val = val_df[FEATURES]
y_val = val_df["Class"]

print("\n===== DATA INFORMATION =====")
print("Train:", X_train.shape)
print("Validation:", X_val.shape)

# ==================================================
# 3. LOAD MODELS
# ==================================================

model_files = {
    "Decision Tree Depth 1":
        "decision_tree_depth1.joblib",

    "Decision Tree Best Depth":
        "decision_tree_best_depth.joblib",

    "Decision Tree Pruned":
        "decision_tree_pruned.joblib",

    "Decision Tree Pruned CV":
        "decision_tree_pruned_cv.joblib",

    "Random Forest":
        "random_forest_best.joblib"
}

models = {}

for name, filename in model_files.items():

    path = MODEL_DIR / filename

    if not path.exists():
        raise FileNotFoundError(path)

    models[name] = joblib.load(path)

print("\n===== MODELS LOADED =====")

for name in models:
    print(name)

# ==================================================
# 4. EVALUATION FUNCTION
# ==================================================

def evaluate_model(model, X, y):

    predictions = model.predict(X)

    probabilities = model.predict_proba(X)

    positive_index = list(model.classes_).index("Osmancik")

    y_binary = (y == "Osmancik").astype(int)

    return {
        "Accuracy": accuracy_score(y, predictions),

        "Precision_macro": precision_score(
            y, predictions,
            average="macro",
            zero_division=0
        ),

        "Recall_macro": recall_score(
            y, predictions,
            average="macro",
            zero_division=0
        ),

        "F1_macro": f1_score(
            y, predictions,
            average="macro",
            zero_division=0
        ),

        "ROC_AUC": roc_auc_score(
            y_binary,
            probabilities[:, positive_index]
        )
    }

# ==================================================
# 5. MODEL COMPARISON
# ==================================================

results = []

print("\n===== FINAL MODEL COMPARISON =====")

for name, model in models.items():

    print("\nEvaluating:", name)

    # Train metrics
    train_metrics = evaluate_model(
        model, X_train, y_train
    )

    # Validation metrics
    val_metrics = evaluate_model(
        model, X_val, y_val
    )

    # Measure model fitting time.
    # This is a new benchmark, not historical training time.
    fresh_model = clone(model)

    start = time.perf_counter()

    fresh_model.fit(X_train, y_train)

    fit_time = time.perf_counter() - start

    # Model file size
    model_path = MODEL_DIR / model_files[name]

    size_bytes = model_path.stat().st_size
    size_kb = size_bytes / 1024

    # Model complexity
    if hasattr(model, "estimators_"):

        total_nodes = sum(
            tree.tree_.node_count
            for tree in model.estimators_
        )

        total_leaves = sum(
            tree.tree_.n_leaves
            for tree in model.estimators_
        )

        number_of_trees = len(model.estimators_)

        depth = np.mean([
            tree.tree_.max_depth
            for tree in model.estimators_
        ])

    else:

        total_nodes = model.tree_.node_count
        total_leaves = model.get_n_leaves()
        number_of_trees = 1
        depth = model.get_depth()

    gap = (
        train_metrics["Accuracy"]
        - val_metrics["Accuracy"]
    )

    row = {
        "Model": name,

        "Train_Accuracy": train_metrics["Accuracy"],
        "Validation_Accuracy": val_metrics["Accuracy"],

        "Train_F1_macro": train_metrics["F1_macro"],
        "Validation_F1_macro": val_metrics["F1_macro"],

        "Validation_Precision_macro":
            val_metrics["Precision_macro"],

        "Validation_Recall_macro":
            val_metrics["Recall_macro"],

        "Validation_ROC_AUC":
            val_metrics["ROC_AUC"],

        "Generalization_Gap": gap,

        "Training_Time_Seconds": fit_time,

        "Model_Size_KB": size_kb,

        "Number_of_Trees": number_of_trees,

        "Mean_Tree_Depth": depth,

        "Total_Leaves": total_leaves,

        "Total_Nodes": total_nodes
    }

    results.append(row)

    print("Validation Accuracy:",
          round(val_metrics["Accuracy"], 4))

    print("Validation F1:",
          round(val_metrics["F1_macro"], 4))

    print("Training time:",
          round(fit_time, 4), "seconds")

# ==================================================
# 6. SAVE COMPARISON TABLE
# ==================================================

comparison = pd.DataFrame(results)

comparison = comparison.sort_values(
    by="Validation_F1_macro",
    ascending=False
)

comparison.to_csv(
    RESULT_DIR / "final_model_comparison.csv",
    index=False
)

print("\n===== COMPARISON TABLE =====")

print(
    comparison.round(4).to_string(index=False)
)

# ==================================================
# 7. CREATE ACCURACY AND F1 CHART
# ==================================================

plot_data = comparison.set_index("Model")[
    ["Validation_Accuracy", "Validation_F1_macro"]
] * 100

ax = plot_data.plot(
    kind="bar",
    figsize=(12, 6)
)

ax.set_title("Final Model Comparison")
ax.set_ylabel("Score (%)")
ax.set_xlabel("Model")
ax.set_ylim(85, 100)

plt.xticks(rotation=20, ha="right")
plt.legend(["Accuracy", "F1-macro"])
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "34_final_model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==================================================
# 8. MODEL COMPLEXITY CHART
# ==================================================

complexity = comparison.set_index("Model")[
    "Total_Nodes"
]

ax = complexity.plot(
    kind="bar",
    figsize=(11, 6)
)

ax.set_title("Model Complexity Comparison")
ax.set_ylabel("Total Number of Nodes")
ax.set_xlabel("Model")

plt.xticks(rotation=20, ha="right")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "35_model_complexity_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==================================================
# 9. SAVE SUMMARY
# ==================================================

best_row = comparison.iloc[0]

summary = {
    "selection_metric": "Validation F1-macro",
    "best_model": str(best_row["Model"]),
    "validation_accuracy": float(
        best_row["Validation_Accuracy"]
    ),
    "validation_f1_macro": float(
        best_row["Validation_F1_macro"]
    ),
    "validation_roc_auc": float(
        best_row["Validation_ROC_AUC"]
    ),
    "note": (
        "Provisional ranking only. "
        "Final model selection must also consider "
        "cross-validation, complexity and generalization."
    )
}

with open(
    RESULT_DIR / "final_model_comparison_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4,
        ensure_ascii=False
    )

print("\n===== COMPLETED =====")

print("Comparison saved:",
      RESULT_DIR / "final_model_comparison.csv")

print("Summary saved:",
      RESULT_DIR / "final_model_comparison_summary.json")

print("Figures saved:",
      FIGURE_DIR)

print("\nNo Test data was used.")
