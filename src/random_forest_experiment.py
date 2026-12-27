from pathlib import Path
from itertools import product
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report
)

from sklearn.inspection import permutation_importance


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

val_df = pd.read_csv(
    DATA_DIR / "validation.csv"
)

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

    y_binary = (
        y == "Osmancik"
    ).astype(int)

    return {
        "Accuracy": accuracy_score(
            y, y_pred
        ),

        "Precision_macro": precision_score(
            y,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "Recall_macro": recall_score(
            y,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "F1_macro": f1_score(
            y,
            y_pred,
            average="macro",
            zero_division=0
        ),

        "ROC_AUC": roc_auc_score(
            y_binary,
            y_proba
        )
    }


# ==================================================
# 4. HYPERPARAMETER CONFIGURATION
# ==================================================

n_estimators_values = [50, 100, 200]

max_depth_values = [3, 5, 10, None]

max_features_values = ["sqrt", None]

configurations = list(
    product(
        n_estimators_values,
        max_depth_values,
        max_features_values
    )
)

print("\n===== EXPERIMENT CONFIGURATION =====")

print(
    "Number of configurations:",
    len(configurations)
)

print("n_estimators:", n_estimators_values)
print("max_depth:", max_depth_values)
print("max_features:", max_features_values)


# ==================================================
# 5. TRAIN RANDOM FOREST MODELS
# ==================================================

results = []

trained_models = []

print("\n===== RANDOM FOREST EXPERIMENT =====")

for i, config in enumerate(configurations):

    n_estimators, max_depth, max_features = config

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        max_features=max_features,
        criterion="gini",
        random_state=RANDOM_STATE,
        bootstrap=True,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    train_metrics = evaluate_model(
        model,
        X_train,
        y_train
    )

    val_metrics = evaluate_model(
        model,
        X_val,
        y_val
    )

    mean_depth = np.mean([
        tree.get_depth()
        for tree in model.estimators_
    ])

    mean_leaves = np.mean([
        tree.get_n_leaves()
        for tree in model.estimators_
    ])

    total_nodes = sum(
        tree.tree_.node_count
        for tree in model.estimators_
    )

    row = {
        "Configuration_ID": i + 1,

        "n_estimators": n_estimators,

        "max_depth": (
            str(max_depth)
            if max_depth is not None
            else "None"
        ),

        "max_features": (
            str(max_features)
            if max_features is not None
            else "None"
        ),

        "Mean_Tree_Depth": mean_depth,

        "Mean_Tree_Leaves": mean_leaves,

        "Total_Nodes": total_nodes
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
        f"[{i + 1}/{len(configurations)}] "
        f"trees={n_estimators} | "
        f"depth={max_depth} | "
        f"features={max_features} | "
        f"train_acc={train_metrics['Accuracy']:.4f} | "
        f"val_acc={val_metrics['Accuracy']:.4f} | "
        f"val_f1={val_metrics['F1_macro']:.4f}"
    )


# ==================================================
# 6. SAVE EXPERIMENT RESULTS
# ==================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    RESULT_DIR / "random_forest_experiment.csv",
    index=False
)

display_columns = [
    "Configuration_ID",
    "n_estimators",
    "max_depth",
    "max_features",
    "Train_Accuracy",
    "Validation_Accuracy",
    "Validation_F1_macro",
    "Validation_ROC_AUC",
    "Accuracy_Gap"
]

print("\n===== RANDOM FOREST RESULTS =====")

print(
    results_df[display_columns]
    .round(4)
    .to_string(index=False)
)


# ==================================================
# 7. SELECT BEST RANDOM FOREST
# ==================================================

# Primary criterion: highest Validation F1-macro.
# Tie-breaker: fewer total nodes, then fewer trees.

ranked_results = results_df.sort_values(
    by=[
        "Validation_F1_macro",
        "Total_Nodes",
        "n_estimators"
    ],
    ascending=[False, True, True]
)

best_index = int(
    ranked_results.index[0]
)

best_model = trained_models[best_index]

best_row = results_df.loc[best_index]

joblib.dump(
    best_model,
    MODEL_DIR / "random_forest_best.joblib"
)

summary = {
    "configuration_id": int(
        best_row["Configuration_ID"]
    ),

    "number_of_configurations": len(
        configurations
    ),

    "n_estimators": int(
        best_model.n_estimators
    ),

    "max_depth": best_model.max_depth,

    "max_features": best_model.max_features,

    "criterion": best_model.criterion,

    "random_state": RANDOM_STATE,

    "mean_tree_depth": float(
        best_row["Mean_Tree_Depth"]
    ),

    "mean_tree_leaves": float(
        best_row["Mean_Tree_Leaves"]
    ),

    "total_nodes": int(
        best_row["Total_Nodes"]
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
    RESULT_DIR / "best_random_forest_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4,
        ensure_ascii=False
    )

print("\n===== BEST RANDOM FOREST CONFIGURATION =====")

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

best_predictions = best_model.predict(
    X_val
)

print("\n===== BEST MODEL - VALIDATION =====")

print(
    classification_report(
        y_val,
        best_predictions,
        labels=CLASSES,
        zero_division=0
    )
)

report_dict = classification_report(
    y_val,
    best_predictions,
    labels=CLASSES,
    zero_division=0,
    output_dict=True
)

pd.DataFrame(
    report_dict
).transpose().to_csv(
    RESULT_DIR / "random_forest_classification_report.csv"
)


# ==================================================
# 9. IMPURITY-BASED FEATURE IMPORTANCE
# ==================================================

importance_df = pd.DataFrame({
    "Feature": FEATURES,

    "Importance": best_model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

importance_df.to_csv(
    RESULT_DIR / "random_forest_feature_importance.csv",
    index=False
)

print("\n===== FEATURE IMPORTANCE =====")

print(
    importance_df.round(6)
    .to_string(index=False)
)


# ==================================================
# 10. PERMUTATION IMPORTANCE
# ==================================================

permutation_result = permutation_importance(
    best_model,
    X_val,
    y_val,
    scoring="f1_macro",
    n_repeats=20,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

permutation_df = pd.DataFrame({
    "Feature": FEATURES,

    "Importance_Mean":
        permutation_result.importances_mean,

    "Importance_STD":
        permutation_result.importances_std
})

permutation_df = permutation_df.sort_values(
    by="Importance_Mean",
    ascending=False
)

permutation_df.to_csv(
    RESULT_DIR / "random_forest_permutation_importance.csv",
    index=False
)

print("\n===== PERMUTATION IMPORTANCE =====")

print(
    permutation_df.round(6)
    .to_string(index=False)
)


# ==================================================
# 11. PLOT EXPERIMENT ACCURACY
# ==================================================

fig, ax = plt.subplots(
    figsize=(14, 6)
)

ax.plot(
    results_df["Configuration_ID"],
    results_df["Train_Accuracy"],
    marker="o",
    label="Train Accuracy",
    color="#0077B6"
)

ax.plot(
    results_df["Configuration_ID"],
    results_df["Validation_Accuracy"],
    marker="s",
    label="Validation Accuracy",
    color="#E69F00"
)

ax.axvline(
    best_row["Configuration_ID"],
    linestyle="--",
    color="red",
    label="Best Configuration"
)

ax.set_title(
    "Random Forest Configuration vs Accuracy"
)

ax.set_xlabel("Configuration ID")
ax.set_ylabel("Accuracy")

ax.set_xticks(
    results_df["Configuration_ID"]
)

ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "24_random_forest_accuracy.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 12. PLOT F1-MACRO
# ==================================================

fig, ax = plt.subplots(
    figsize=(14, 6)
)

ax.plot(
    results_df["Configuration_ID"],
    results_df["Train_F1_macro"],
    marker="o",
    label="Train F1-macro",
    color="#0077B6"
)

ax.plot(
    results_df["Configuration_ID"],
    results_df["Validation_F1_macro"],
    marker="s",
    label="Validation F1-macro",
    color="#E69F00"
)

ax.axvline(
    best_row["Configuration_ID"],
    linestyle="--",
    color="red",
    label="Best Configuration"
)

ax.set_title(
    "Random Forest Configuration vs F1-macro"
)

ax.set_xlabel("Configuration ID")
ax.set_ylabel("F1-macro")

ax.set_xticks(
    results_df["Configuration_ID"]
)

ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "25_random_forest_f1_macro.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 13. PLOT HYPERPARAMETER HEATMAP
# ==================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(15, 6)
)

for ax, feature_setting in zip(
    axes,
    ["sqrt", "None"]
):

    subset = results_df[
        results_df["max_features"]
        == feature_setting
    ]

    pivot_table = subset.pivot(
        index="max_depth",
        columns="n_estimators",
        values="Validation_F1_macro"
    )

    pivot_table = pivot_table.reindex(
        ["3", "5", "10", "None"]
    )

    sns.heatmap(
        pivot_table,
        annot=True,
        fmt=".4f",
        cmap="YlGnBu",
        vmin=results_df[
            "Validation_F1_macro"
        ].min(),
        vmax=results_df[
            "Validation_F1_macro"
        ].max(),
        ax=ax
    )

    ax.set_title(
        f"max_features = {feature_setting}"
    )

    ax.set_xlabel("Number of Trees")
    ax.set_ylabel("Max Depth")

fig.suptitle(
    "Random Forest Hyperparameter Comparison"
)

fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "26_random_forest_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 14. PLOT GENERALIZATION GAP
# ==================================================

fig, ax = plt.subplots(
    figsize=(14, 6)
)

ax.bar(
    results_df["Configuration_ID"],
    results_df["Accuracy_Gap"],
    color="#0077B6"
)

ax.axvline(
    best_row["Configuration_ID"],
    color="red",
    linestyle="--",
    label="Best Configuration"
)

ax.set_title(
    "Random Forest Generalization Gap"
)

ax.set_xlabel("Configuration ID")
ax.set_ylabel("Train - Validation Accuracy")

ax.set_xticks(
    results_df["Configuration_ID"]
)

ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "27_random_forest_generalization_gap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 15. PLOT FEATURE IMPORTANCE
# ==================================================

fig, ax = plt.subplots(
    figsize=(10, 6)
)

plot_df = importance_df.sort_values(
    "Importance"
)

ax.barh(
    plot_df["Feature"],
    plot_df["Importance"],
    color="#0077B6"
)

ax.set_title(
    "Random Forest Feature Importance"
)

ax.set_xlabel("Mean Decrease in Impurity")

fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "28_random_forest_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 16. PLOT PERMUTATION IMPORTANCE
# ==================================================

fig, ax = plt.subplots(
    figsize=(10, 6)
)

plot_df = permutation_df.sort_values(
    "Importance_Mean"
)

ax.barh(
    plot_df["Feature"],
    plot_df["Importance_Mean"],
    xerr=plot_df["Importance_STD"],
    color="#0077B6",
    capsize=4
)

ax.axvline(
    0,
    color="black",
    linewidth=1
)

ax.set_title(
    "Random Forest Permutation Importance"
)

ax.set_xlabel(
    "Decrease in Validation F1-macro"
)

fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "29_random_forest_permutation_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 17. CONFUSION MATRIX
# ==================================================

cm = confusion_matrix(
    y_val,
    best_predictions,
    labels=CLASSES
)

fig, ax = plt.subplots(
    figsize=(7, 6)
)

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
    "Best Random Forest - Confusion Matrix"
)

ax.set_xlabel("Predicted Class")
ax.set_ylabel("Actual Class")

fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "30_random_forest_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("\n===== CONFUSION MATRIX =====")

print(cm)


# ==================================================
# 18. COMPARE WITH PREVIOUS MODELS
# ==================================================

comparison_models = {

    "Decision Tree Depth 1": joblib.load(
        MODEL_DIR / "decision_tree_depth1.joblib"
    ),

    "Decision Tree Best Depth": joblib.load(
        MODEL_DIR / "decision_tree_best_depth.joblib"
    ),

    "Decision Tree Pruned": joblib.load(
        MODEL_DIR / "decision_tree_pruned.joblib"
    ),

    "Random Forest": best_model
}

comparison_results = []

for name, model in comparison_models.items():

    train_metrics = evaluate_model(
        model,
        X_train,
        y_train
    )

    val_metrics = evaluate_model(
        model,
        X_val,
        y_val
    )

    comparison_results.append({

        "Model": name,

        "Train_Accuracy":
            train_metrics["Accuracy"],

        "Validation_Accuracy":
            val_metrics["Accuracy"],

        "Validation_Precision_macro":
            val_metrics["Precision_macro"],

        "Validation_Recall_macro":
            val_metrics["Recall_macro"],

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
    RESULT_DIR / "random_forest_model_comparison.csv",
    index=False
)

print("\n===== MODEL COMPARISON =====")

print(
    comparison_df.round(4)
    .to_string(index=False)
)


# ==================================================
# 19. PLOT ROC CURVE COMPARISON
# ==================================================

fig, ax = plt.subplots(
    figsize=(9, 7)
)

y_val_binary = (
    y_val == "Osmancik"
).astype(int)

for name, model in comparison_models.items():

    positive_index = list(
        model.classes_
    ).index("Osmancik")

    probabilities = model.predict_proba(
        X_val
    )[:, positive_index]

    fpr, tpr, _ = roc_curve(
        y_val_binary,
        probabilities
    )

    auc_score = roc_auc_score(
        y_val_binary,
        probabilities
    )

    ax.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"{name} (AUC={auc_score:.4f})"
    )

ax.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    color="gray",
    label="Random Classifier"
)

ax.set_title(
    "ROC Curve Comparison - Validation"
)

ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")

ax.legend(loc="lower right")

fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "31_random_forest_roc_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 20. PLOT MODEL COMPARISON
# ==================================================

fig, ax = plt.subplots(
    figsize=(13, 7)
)

x = np.arange(
    len(comparison_df)
)

width = 0.25

ax.bar(
    x - width,
    comparison_df["Validation_Accuracy"],
    width,
    label="Accuracy",
    color="#0077B6"
)

ax.bar(
    x,
    comparison_df["Validation_F1_macro"],
    width,
    label="F1-macro",
    color="#E69F00"
)

ax.bar(
    x + width,
    comparison_df["Validation_ROC_AUC"],
    width,
    label="ROC-AUC",
    color="#009E73"
)

ax.set_xticks(x)

ax.set_xticklabels(
    comparison_df["Model"],
    rotation=15,
    ha="right"
)

ax.set_ylim(0, 1.08)

ax.set_ylabel("Score")

ax.set_title(
    "Decision Tree vs Random Forest"
)

ax.legend()

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.4f",
        padding=3,
        fontsize=8
    )

fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "32_random_forest_model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ==================================================
# 21. COMPLETED
# ==================================================

print("\n===== COMPLETED =====")

print(
    "Number of configurations:",
    len(configurations)
)

print(
    "Best configuration:",
    summary["configuration_id"]
)

print("Models saved to:", MODEL_DIR)

print("Results saved to:", RESULT_DIR)

print("Figures saved to:", FIGURE_DIR)

print("Test dataset has not been used.")
