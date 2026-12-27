
# Evaluate tuned Random Forest on Validation

from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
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

CLASSES = ["Cammeo", "Osmancik"]

# ==================================================
# 2. LOAD DATA
# ==================================================

train_df = pd.read_csv(
    DATA_DIR / "train.csv"
)

val_df = pd.read_csv(
    DATA_DIR / "validation.csv"
)

X_train = train_df[FEATURES]
y_train = train_df["Class"]

X_val = val_df[FEATURES]
y_val = val_df["Class"]

print("\n===== DATA INFORMATION =====")
print("Train:", X_train.shape)
print("Validation:", X_val.shape)

# ==================================================
# 3. LOAD TUNED MODEL
# ==================================================

model_path = MODEL_DIR / "random_forest_tuned.joblib"

model = joblib.load(model_path)

print("\n===== MODEL PARAMETERS =====")

for key, value in model.get_params().items():
    print(f"{key}: {value}")

# ==================================================
# 4. EVALUATION FUNCTION
# ==================================================

def evaluate(model, X, y):

    predictions = model.predict(X)

    positive_index = list(
        model.classes_
    ).index("Osmancik")

    probabilities = model.predict_proba(
        X
    )[:, positive_index]

    return {
        "Accuracy": accuracy_score(
            y, predictions
        ),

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
            (y == "Osmancik").astype(int),
            probabilities
        )
    }

# ==================================================
# 5. TRAIN AND VALIDATION RESULTS
# ==================================================

train_metrics = evaluate(
    model, X_train, y_train
)

val_metrics = evaluate(
    model, X_val, y_val
)

print("\n===== TRAIN RESULTS =====")

for metric, value in train_metrics.items():
    print(f"{metric}: {value:.4f}")

print("\n===== VALIDATION RESULTS =====")

for metric, value in val_metrics.items():
    print(f"{metric}: {value:.4f}")

accuracy_gap = (
    train_metrics["Accuracy"]
    - val_metrics["Accuracy"]
)

f1_gap = (
    train_metrics["F1_macro"]
    - val_metrics["F1_macro"]
)

print("\n===== GENERALIZATION GAP =====")

print("Accuracy Gap:", round(accuracy_gap, 4))
print("F1 Gap:", round(f1_gap, 4))

# ==================================================
# 6. MODEL COMPLEXITY
# ==================================================

total_nodes = sum(
    tree.tree_.node_count
    for tree in model.estimators_
)

total_leaves = sum(
    tree.get_n_leaves()
    for tree in model.estimators_
)

mean_depth = np.mean([
    tree.get_depth()
    for tree in model.estimators_
])

model_size = model_path.stat().st_size / 1024

# Benchmark with same parallel setting as original RF
fresh_model = clone(model)
fresh_model.set_params(n_jobs=-1)

start = time.perf_counter()

fresh_model.fit(X_train, y_train)

training_time = time.perf_counter() - start

print("\n===== MODEL COMPLEXITY =====")

print("Number of Trees:", len(model.estimators_))
print("Mean Tree Depth:", round(mean_depth, 4))
print("Total Leaves:", total_leaves)
print("Total Nodes:", total_nodes)
print("Model Size (KiB):", round(model_size, 4))
print("Training Time:", round(training_time, 4))

# ==================================================
# 7. CLASSIFICATION REPORT
# ==================================================

predictions = model.predict(X_val)

print("\n===== CLASSIFICATION REPORT =====")

print(
    classification_report(
        y_val,
        predictions,
        labels=CLASSES,
        zero_division=0
    )
)

report = classification_report(
    y_val,
    predictions,
    labels=CLASSES,
    zero_division=0,
    output_dict=True
)

pd.DataFrame(report).T.to_csv(
    RESULT_DIR / "tuned_model_classification_report.csv"
)

# ==================================================
# 8. CONFUSION MATRIX
# ==================================================

cm = confusion_matrix(
    y_val,
    predictions,
    labels=CLASSES
)

print("\n===== CONFUSION MATRIX =====")
print(cm)

fig, ax = plt.subplots(figsize=(7, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASSES,
    yticklabels=CLASSES,
    ax=ax
)

ax.set_title(
    "Tuned Random Forest - Validation"
)

ax.set_xlabel("Predicted Class")
ax.set_ylabel("Actual Class")

fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "36_tuned_rf_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ==================================================
# 9. SAVE SUMMARY
# ==================================================

summary = {
    "model": "Random Forest Tuned",

    "parameters": model.get_params(),

    "train_metrics": train_metrics,

    "validation_metrics": val_metrics,

    "accuracy_gap": float(accuracy_gap),

    "f1_gap": float(f1_gap),

    "number_of_trees": len(model.estimators_),

    "mean_tree_depth": float(mean_depth),

    "total_nodes": int(total_nodes),

    "total_leaves": int(total_leaves),

    "model_size_kib": float(model_size),

    "training_time_seconds": float(training_time),

    "confusion_matrix": cm.tolist()
}

with open(
    RESULT_DIR / "tuned_model_evaluation.json",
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
# 10. UPDATE FINAL COMPARISON
# ==================================================

comparison = pd.read_csv(
    RESULT_DIR / "final_model_comparison.csv"
)

new_row = {
    "Model": "Random Forest Tuned",

    "Train_Accuracy":
        train_metrics["Accuracy"],

    "Validation_Accuracy":
        val_metrics["Accuracy"],

    "Train_F1_macro":
        train_metrics["F1_macro"],

    "Validation_F1_macro":
        val_metrics["F1_macro"],

    "Validation_Precision_macro":
        val_metrics["Precision_macro"],

    "Validation_Recall_macro":
        val_metrics["Recall_macro"],

    "Validation_ROC_AUC":
        val_metrics["ROC_AUC"],

    "Generalization_Gap":
        accuracy_gap,

    "Training_Time_Seconds":
        training_time,

    "Model_Size_KB":
        model_size,

    "Number_of_Trees":
        len(model.estimators_),

    "Mean_Tree_Depth":
        mean_depth,

    "Total_Leaves":
        total_leaves,

    "Total_Nodes":
        total_nodes
}

comparison = pd.concat(
    [comparison, pd.DataFrame([new_row])],
    ignore_index=True
)

comparison = comparison.sort_values(
    "Validation_F1_macro",
    ascending=False
)

comparison.to_csv(
    RESULT_DIR / "final_model_comparison_updated.csv",
    index=False
)

print("\n===== UPDATED MODEL COMPARISON =====")

print(
    comparison.round(4).to_string(index=False)
)

# ==================================================
# 11. COMPARISON CHART
# ==================================================

plot_data = comparison.set_index("Model")[
    [
        "Validation_Accuracy",
        "Validation_F1_macro",
        "Validation_ROC_AUC"
    ]
] * 100

ax = plot_data.plot(
    kind="bar",
    figsize=(14, 7)
)

ax.set_title(
    "Final Comparison Including Tuned Random Forest"
)

ax.set_ylabel("Score (%)")
ax.set_xlabel("Model")
ax.set_ylim(0, 105)

plt.xticks(rotation=20, ha="right")

plt.legend([
    "Accuracy",
    "F1-macro",
    "ROC-AUC"
])

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "37_updated_model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\n===== COMPLETED =====")
print("Results saved successfully.")
print("No Test data was used.")
 