# ==================================================
# PROJECT 17 - RICE CLASSIFICATION
# Baseline Models
# ==================================================

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.tree import plot_tree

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

LABELS = ["Cammeo", "Osmancik"]

sns.set_theme(style="whitegrid")


# ==================================================
# 2. LOAD DATA
# ==================================================

def load_data():

    train = pd.read_csv(DATA_DIR / "train.csv")
    validation = pd.read_csv(
        DATA_DIR / "validation.csv"
    )

    X_train = train[FEATURES]
    y_train = train[TARGET]

    X_val = validation[FEATURES]
    y_val = validation[TARGET]

    print("\n===== DATA INFORMATION =====")
    print("Train:", X_train.shape)
    print("Validation:", X_val.shape)

    print("\nTrain class distribution:")
    print(y_train.value_counts())

    print("\nValidation class distribution:")
    print(y_val.value_counts())

    return X_train, X_val, y_train, y_val


# ==================================================
# 3. MODEL EVALUATION
# ==================================================

def evaluate_model(
    model,
    X,
    y,
    model_name,
    split_name
):

    y_pred = model.predict(X)

    # Osmancik is the positive class
    positive_index = list(
        model.classes_
    ).index("Osmancik")

    y_prob = model.predict_proba(X)[
        :, positive_index
    ]

    y_binary = (y == "Osmancik").astype(int)

    results = {
        "Model": model_name,
        "Split": split_name,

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
            y_prob
        )
    }

    print(
        f"\n===== {model_name} - "
        f"{split_name} ====="
    )

    for key, value in results.items():

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")

    print("\nClassification report:")

    print(
        classification_report(
            y,
            y_pred,
            labels=LABELS,
            zero_division=0
        )
    )

    return results


# ==================================================
# 4. CONFUSION MATRIX
# ==================================================

def save_confusion_matrix(
    model,
    X,
    y,
    title,
    filename
):

    y_pred = model.predict(X)

    cm = confusion_matrix(
        y,
        y_pred,
        labels=LABELS
    )

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=LABELS,
        yticklabels=LABELS
    )

    plt.title(title)
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ==================================================
# 5. TRAIN BASELINE MODELS
# ==================================================

def main():

    X_train, X_val, y_train, y_val = (
        load_data()
    )

    results = []

    # ----------------------------------------------
    # Baseline 1: Majority Class
    # ----------------------------------------------

    print("\nTraining Majority Class...")

    majority_model = DummyClassifier(
        strategy="most_frequent",
        random_state=RANDOM_STATE
    )

    majority_model.fit(
        X_train,
        y_train
    )

    joblib.dump(
        majority_model,
        MODEL_DIR / "majority_baseline.joblib"
    )

    results.append(
        evaluate_model(
            majority_model,
            X_train,
            y_train,
            "Majority Class",
            "Train"
        )
    )

    results.append(
        evaluate_model(
            majority_model,
            X_val,
            y_val,
            "Majority Class",
            "Validation"
        )
    )

    save_confusion_matrix(
        majority_model,
        X_val,
        y_val,
        "Majority Class - Validation",
        "06_majority_confusion_matrix.png"
    )

    # ----------------------------------------------
    # Baseline 2: Decision Tree Depth 1
    # ----------------------------------------------

    print("\nTraining Decision Tree Depth 1...")

    tree_model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=1,
        random_state=RANDOM_STATE
    )

    tree_model.fit(
        X_train,
        y_train
    )

    joblib.dump(
        tree_model,
        MODEL_DIR / "decision_tree_depth1.joblib"
    )

    results.append(
        evaluate_model(
            tree_model,
            X_train,
            y_train,
            "Decision Tree Depth 1",
            "Train"
        )
    )

    results.append(
        evaluate_model(
            tree_model,
            X_val,
            y_val,
            "Decision Tree Depth 1",
            "Validation"
        )
    )

    save_confusion_matrix(
        tree_model,
        X_val,
        y_val,
        "Decision Tree Depth 1 - Validation",
        "07_tree_depth1_confusion_matrix.png"
    )

    # ----------------------------------------------
    # Visualize Decision Tree
    # ----------------------------------------------

    plt.figure(figsize=(12, 7))

    plot_tree(
        tree_model,
        feature_names=FEATURES,
        class_names=[
            str(label)
            for label in tree_model.classes_
        ],
        filled=True,
        rounded=True,
        fontsize=11
    )

    plt.title("Decision Tree - Max Depth = 1")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "08_decision_tree_depth1.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # ----------------------------------------------
    # Root node information
    # ----------------------------------------------

    feature_index = tree_model.tree_.feature[0]

    print("\n===== ROOT NODE INFORMATION =====")

    if feature_index >= 0:

        root_feature = FEATURES[feature_index]

        threshold = tree_model.tree_.threshold[0]

        print("Selected feature:", root_feature)
        print(f"Threshold: {threshold:.6f}")

    else:
        print("The tree has no split.")

    print("Tree depth:", tree_model.get_depth())
    print("Number of leaves:", tree_model.get_n_leaves())

    # ----------------------------------------------
    # Save evaluation results
    # ----------------------------------------------

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        RESULT_DIR / "baseline_metrics.csv",
        index=False
    )

    print("\n===== BASELINE COMPARISON =====")

    print(
        results_df.round(4).to_string(index=False)
    )

    # ----------------------------------------------
    # Compare validation performance
    # ----------------------------------------------

    validation_results = results_df[
        results_df["Split"] == "Validation"
    ].copy()

    comparison = validation_results.set_index(
        "Model"
    )[
        [
            "Accuracy",
            "Precision_macro",
            "Recall_macro",
            "F1_macro",
            "ROC_AUC"
        ]
    ].T

    ax = comparison.plot(
        kind="bar",
        figsize=(12, 6),
        color=["#17668c", "#c9961a"]
    )

    plt.title("Baseline Model Comparison - Validation")
    plt.ylabel("Score")
    plt.xlabel("Evaluation Metrics")
    plt.ylim(0, 1.12)
    plt.xticks(rotation=0)

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.3f",
            padding=3,
            fontsize=9
        )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "09_baseline_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\n===== COMPLETED =====")
    print("Models saved to:", MODEL_DIR)
    print("Results saved to:", RESULT_DIR)
    print("Figures saved to:", FIGURE_DIR)


if __name__ == "__main__":
    main()