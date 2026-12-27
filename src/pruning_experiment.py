# chương trình khảo sát Cost Complexity Pruning
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.tree import DecisionTreeClassifier, plot_tree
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

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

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
CLASSES = ["Cammeo", "Osmancik"]

sns.set_theme(style="whitegrid")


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

print("\nTrain class distribution:")
print(y_train.value_counts())

print("\nValidation class distribution:")
print(y_val.value_counts())


# ==================================================
# 3. EVALUATION FUNCTION
# ==================================================

def evaluate_model(model, X, y):
    y_pred = model.predict(X)

    positive_index = list(
        model.classes_
    ).index("Osmancik")

    y_proba = model.predict_proba(
        X
    )[:, positive_index]

    y_binary = (y == "Osmancik").astype(int)

    return {
        "Accuracy": accuracy_score(y, y_pred),

        "Precision_macro": precision_score(
            y, y_pred,
            average="macro",
            zero_division=0
        ),

        "Recall_macro": recall_score(
            y, y_pred,
            average="macro",
            zero_division=0
        ),

        "F1_macro": f1_score(
            y, y_pred,
            average="macro",
            zero_division=0
        ),

        "ROC_AUC": roc_auc_score(
            y_binary, y_proba
        )
    }


# ==================================================
# 4. FIND CCP ALPHA VALUES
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

print("\n===== PRUNING PATH =====")
print("Number of alpha values:", len(ccp_alphas))
print("Minimum alpha:", ccp_alphas.min())
print("Maximum alpha:", ccp_alphas.max())

path_df = pd.DataFrame({
    "ccp_alpha": path.ccp_alphas,
    "Total_Leaf_Impurity": path.impurities
})

path_df.to_csv(
    RESULT_DIR / "pruning_path.csv",
    index=False
)


# ==================================================
# 5. TRAIN MODELS
# ==================================================

results = []
trained_models = []

print("\n===== PRUNING EXPERIMENT =====")

for i, alpha in enumerate(ccp_alphas):

    model = DecisionTreeClassifier(
        criterion="gini",
        random_state=RANDOM_STATE,
        ccp_alpha=float(alpha)
    )

    model.fit(X_train, y_train)

    train_metrics = evaluate_model(
        model, X_train, y_train
    )

    val_metrics = evaluate_model(
        model, X_val, y_val
    )

    row = {
        "ccp_alpha": float(alpha),
        "Actual_Depth": model.get_depth(),
        "Number_of_Leaves": model.get_n_leaves(),
        "Number_of_Nodes": model.tree_.node_count
    }

    for metric, value in train_metrics.items():
        row[f"Train_{metric}"] = value

    for metric, value in val_metrics.items():
        row[f"Validation_{metric}"] = value

    row["Accuracy_Gap"] = (
        train_metrics["Accuracy"]
        - val_metrics["Accuracy"]
    )

    results.append(row)
    trained_models.append(model)

    print(
        f"[{i + 1}/{len(ccp_alphas)}] "
        f"alpha={alpha:.8f} | "
        f"depth={model.get_depth()} | "
        f"leaves={model.get_n_leaves()} | "
        f"val_acc={val_metrics['Accuracy']:.4f} | "
        f"val_f1={val_metrics['F1_macro']:.4f}"
    )


# ==================================================
# 6. SAVE EXPERIMENT RESULTS
# ==================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULT_DIR / "pruning_experiment.csv",
    index=False
)

print("\n===== PRUNING COMPARISON =====")

display_columns = [
    "ccp_alpha",
    "Actual_Depth",
    "Number_of_Leaves",
    "Train_Accuracy",
    "Validation_Accuracy",
    "Train_F1_macro",
    "Validation_F1_macro",
    "Accuracy_Gap"
]

print(
    results_df[display_columns]
    .round(6)
    .to_string(index=False)
)


# ==================================================
# 7. SELECT BEST PRUNED MODEL
# ==================================================

# Primary criterion: highest validation F1-macro.
# Tie-breaker: fewer leaves, then larger alpha.

ranked_results = results_df.sort_values(
    by=[
        "Validation_F1_macro",
        "Number_of_Leaves",
        "ccp_alpha"
    ],
    ascending=[False, True, False]
)

best_index = int(ranked_results.index[0])

best_model = trained_models[best_index]
best_row = results_df.loc[best_index]

best_alpha = float(best_row["ccp_alpha"])

joblib.dump(
    best_model,
    MODEL_DIR / "decision_tree_pruned.joblib"
)

summary = {
    "ccp_alpha": best_alpha,

    "actual_depth": int(
        best_model.get_depth()
    ),

    "number_of_leaves": int(
        best_model.get_n_leaves()
    ),

    "number_of_nodes": int(
        best_model.tree_.node_count
    ),

    "train_accuracy": float(
        best_row["Train_Accuracy"]
    ),

    "validation_accuracy": float(
        best_row["Validation_Accuracy"]
    ),

    "validation_precision_macro": float(
        best_row["Validation_Precision_macro"]
    ),

    "validation_recall_macro": float(
        best_row["Validation_Recall_macro"]
    ),

    "validation_f1_macro": float(
        best_row["Validation_F1_macro"]
    ),

    "validation_roc_auc": float(
        best_row["Validation_ROC_AUC"]
    ),

    "accuracy_gap": float(
        best_row["Accuracy_Gap"]
    )
}

with open(
    RESULT_DIR / "best_pruning_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        summary,
        f,
        indent=4,
        ensure_ascii=False
    )

print("\n===== BEST PRUNING CONFIGURATION =====")

print(
    json.dumps(
        summary,
        indent=4,
        ensure_ascii=False
    )
)


# ==================================================
# 8. CLASSIFICATION REPORT
# ==================================================

best_predictions = best_model.predict(X_val)

print("\n===== BEST MODEL - VALIDATION =====")

print(
    classification_report(
        y_val,
        best_predictions,
        labels=CLASSES,
        zero_division=0
    )
)


# ==================================================
# 9. PLOT PRUNING PATH
# ==================================================

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(
    path.ccp_alphas,
    path.impurities,
    marker=".",
    color="#0077B6",
    drawstyle="steps-post"
)

ax.set_title("Cost Complexity Pruning Path")
ax.set_xlabel("CCP Alpha")
ax.set_ylabel("Total Leaf Impurity")

fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "16_pruning_path.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 10. PLOT ACCURACY
# ==================================================

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(
    results_df["ccp_alpha"],
    results_df["Train_Accuracy"],
    label="Train Accuracy",
    color="#0077B6",
    marker="."
)

ax.plot(
    results_df["ccp_alpha"],
    results_df["Validation_Accuracy"],
    label="Validation Accuracy",
    color="#E69F00",
    marker="."
)

ax.axvline(
    best_alpha,
    color="red",
    linestyle="--",
    label="Best Alpha"
)

ax.set_xscale("symlog", linthresh=0.0001)

ax.set_title("CCP Alpha vs Accuracy")
ax.set_xlabel("CCP Alpha")
ax.set_ylabel("Accuracy")
ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "17_pruning_accuracy.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 11. PLOT F1-MACRO
# ==================================================

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(
    results_df["ccp_alpha"],
    results_df["Train_F1_macro"],
    label="Train F1-macro",
    color="#0077B6",
    marker="."
)

ax.plot(
    results_df["ccp_alpha"],
    results_df["Validation_F1_macro"],
    label="Validation F1-macro",
    color="#E69F00",
    marker="."
)

ax.axvline(
    best_alpha,
    color="red",
    linestyle="--",
    label="Best Alpha"
)

ax.set_xscale("symlog", linthresh=0.0001)

ax.set_title("CCP Alpha vs F1-macro")
ax.set_xlabel("CCP Alpha")
ax.set_ylabel("F1-macro")
ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "18_pruning_f1_macro.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 12. PLOT MODEL COMPLEXITY
# ==================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 5)
)

axes[0].plot(
    results_df["ccp_alpha"],
    results_df["Actual_Depth"],
    color="#0077B6",
    marker="."
)

axes[0].axvline(
    best_alpha,
    color="red",
    linestyle="--"
)

axes[0].set_title("CCP Alpha vs Tree Depth")
axes[0].set_xlabel("CCP Alpha")
axes[0].set_ylabel("Actual Depth")

axes[1].plot(
    results_df["ccp_alpha"],
    results_df["Number_of_Leaves"],
    color="#E69F00",
    marker="."
)

axes[1].axvline(
    best_alpha,
    color="red",
    linestyle="--"
)

axes[1].set_title("CCP Alpha vs Number of Leaves")
axes[1].set_xlabel("CCP Alpha")
axes[1].set_ylabel("Number of Leaves")

for ax in axes:
    ax.set_xscale(
        "symlog",
        linthresh=0.0001
    )

fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "19_pruning_complexity.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 13. PLOT GENERALIZATION GAP
# ==================================================

fig, ax = plt.subplots(figsize=(10, 6))

ax.plot(
    results_df["ccp_alpha"],
    results_df["Accuracy_Gap"],
    color="#0077B6",
    marker="."
)

ax.axvline(
    best_alpha,
    color="red",
    linestyle="--",
    label="Best Alpha"
)

ax.set_xscale("symlog", linthresh=0.0001)

ax.set_title("CCP Alpha vs Generalization Gap")
ax.set_xlabel("CCP Alpha")
ax.set_ylabel("Train - Validation Accuracy")
ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "20_pruning_generalization_gap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 14. CONFUSION MATRIX
# ==================================================

cm = confusion_matrix(
    y_val,
    best_predictions,
    labels=CLASSES
)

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

ax.set_title("Best Pruned Tree - Confusion Matrix")
ax.set_xlabel("Predicted Class")
ax.set_ylabel("Actual Class")

fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "21_pruned_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 15. VISUALIZE BEST PRUNED TREE
# ==================================================

fig, ax = plt.subplots(figsize=(24, 12))

plot_tree(
    best_model,
    feature_names=FEATURES,
    class_names=list(best_model.classes_),
    filled=True,
    rounded=True,
    fontsize=9,
    max_depth=4,
    ax=ax
)

ax.set_title(
    f"Best Pruned Decision Tree "
    f"(ccp_alpha={best_alpha:.8f})\n"
    f"Displayed up to depth 4"
)

fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "22_best_pruned_tree.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 16. COMPARE WITH PREVIOUS MODELS
# ==================================================

comparison_models = {
    "Unpruned Decision Tree": trained_models[0],

    "Decision Tree Depth 1": joblib.load(
        MODEL_DIR / "decision_tree_depth1.joblib"
    ),

    "Decision Tree Best Depth": joblib.load(
        MODEL_DIR / "decision_tree_best_depth.joblib"
    ),

    "Decision Tree Pruned": best_model
}

comparison_results = []

for name, model in comparison_models.items():

    train_metrics = evaluate_model(
        model, X_train, y_train
    )

    val_metrics = evaluate_model(
        model, X_val, y_val
    )

    comparison_results.append({
        "Model": name,
        "Depth": model.get_depth(),
        "Leaves": model.get_n_leaves(),

        "Train_Accuracy":
            train_metrics["Accuracy"],

        "Validation_Accuracy":
            val_metrics["Accuracy"],

        "Validation_F1_macro":
            val_metrics["F1_macro"],

        "Validation_ROC_AUC":
            val_metrics["ROC_AUC"],

        "Accuracy_Gap":
            train_metrics["Accuracy"]
            - val_metrics["Accuracy"]
    })

comparison_df = pd.DataFrame(
    comparison_results
)

comparison_df.to_csv(
    RESULT_DIR / "pruning_model_comparison.csv",
    index=False
)

print("\n===== MODEL COMPARISON =====")

print(
    comparison_df.round(4)
    .to_string(index=False)
)


# ==================================================
# 17. PLOT MODEL COMPARISON
# ==================================================

fig, ax = plt.subplots(figsize=(12, 6))

x = np.arange(len(comparison_df))
width = 0.35

ax.bar(
    x - width / 2,
    comparison_df["Validation_Accuracy"],
    width,
    label="Validation Accuracy",
    color="#0077B6"
)

ax.bar(
    x + width / 2,
    comparison_df["Validation_F1_macro"],
    width,
    label="Validation F1-macro",
    color="#E69F00"
)

ax.set_xticks(x)

ax.set_xticklabels(
    comparison_df["Model"],
    rotation=15,
    ha="right"
)

ax.set_ylim(0, 1.05)
ax.set_ylabel("Score")
ax.set_title("Decision Tree Model Comparison")
ax.legend()

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.4f",
        padding=3
    )

fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "23_pruning_model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 18. COMPLETED
# ==================================================

print("\n===== COMPLETED =====")
print("Number of alpha values:", len(ccp_alphas))
print("Best alpha:", best_alpha)
print("Models saved to:", MODEL_DIR)
print("Results saved to:", RESULT_DIR)
print("Figures saved to:", FIGURE_DIR)
