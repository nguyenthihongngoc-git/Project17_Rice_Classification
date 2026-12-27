# ==================================================
# PROJECT 17 - RICE CLASSIFICATION
# Decision Tree Depth Experiment
# ==================================================

import json
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.tree import (
    DecisionTreeClassifier,
    plot_tree
)

from train import (
    load_data,
    evaluate_model,
    save_confusion_matrix,
    FEATURES,
    RANDOM_STATE,
    MODEL_DIR,
    RESULT_DIR,
    FIGURE_DIR
)


# ==================================================
# 1. EXPERIMENT CONFIGURATION
# ==================================================

DEPTH_VALUES = [
    1, 2, 3, 4, 5,
    6, 7, 8, 9, 10,
    15, 20, None
]


# ==================================================
# 2. TRAIN AND EVALUATE MODELS
# ==================================================

def main():

    X_train, X_val, y_train, y_val = (
        load_data()
    )

    results = []
    trained_models = {}

    print("\n===== DEPTH EXPERIMENT =====")

    for depth in DEPTH_VALUES:

        depth_label = (
            str(depth)
            if depth is not None
            else "None"
        )

        print(
            f"\nTraining max_depth = {depth_label}"
        )

        model = DecisionTreeClassifier(
            criterion="gini",
            max_depth=depth,
            random_state=RANDOM_STATE
        )

        model.fit(X_train, y_train)

        trained_models[depth_label] = model

        train_metrics = evaluate_model(
            model,
            X_train,
            y_train,
            f"Decision Tree Depth {depth_label}",
            "Train"
        )

        val_metrics = evaluate_model(
            model,
            X_val,
            y_val,
            f"Decision Tree Depth {depth_label}",
            "Validation"
        )

        results.append({

            "Max_Depth": depth_label,

            "Actual_Depth": model.get_depth(),

            "Number_of_Leaves": model.get_n_leaves(),

            "Number_of_Nodes": model.tree_.node_count,

            "Train_Accuracy":
                train_metrics["Accuracy"],

            "Validation_Accuracy":
                val_metrics["Accuracy"],

            "Train_Precision_macro":
                train_metrics["Precision_macro"],

            "Validation_Precision_macro":
                val_metrics["Precision_macro"],

            "Train_Recall_macro":
                train_metrics["Recall_macro"],

            "Validation_Recall_macro":
                val_metrics["Recall_macro"],

            "Train_F1_macro":
                train_metrics["F1_macro"],

            "Validation_F1_macro":
                val_metrics["F1_macro"],

            "Train_ROC_AUC":
                train_metrics["ROC_AUC"],

            "Validation_ROC_AUC":
                val_metrics["ROC_AUC"],

            "Accuracy_Gap":
                train_metrics["Accuracy"]
                - val_metrics["Accuracy"],

            "F1_Gap":
                train_metrics["F1_macro"]
                - val_metrics["F1_macro"]

        })


    # ==============================================
    # 3. SAVE EXPERIMENT RESULTS
    # ==============================================

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        RESULT_DIR / "depth_experiment.csv",
        index=False
    )

    print("\n===== DEPTH COMPARISON =====")

    display_columns = [
        "Max_Depth",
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
        .round(4)
        .to_string(index=False)
    )


    # ==============================================
    # 4. SELECT BEST DEPTH
    # ==============================================

    ranked_results = results_df.sort_values(
        by=[
            "Validation_F1_macro",
            "Number_of_Leaves",
            "Actual_Depth"
        ],
        ascending=[False, True, True]
    )

    best_row = ranked_results.iloc[0]

    best_depth = str(best_row["Max_Depth"])

    best_model = trained_models[best_depth]

    joblib.dump(
        best_model,
        MODEL_DIR / "decision_tree_best_depth.joblib"
    )

    best_info = {
        "max_depth": (
            None if best_depth == "None"
            else int(best_depth)
        ),
        "actual_depth": int(
            best_model.get_depth()
        ),
        "number_of_leaves": int(
            best_model.get_n_leaves()
        ),
        "validation_accuracy": float(
            best_row["Validation_Accuracy"]
        ),
        "validation_f1_macro": float(
            best_row["Validation_F1_macro"]
        ),
        "validation_roc_auc": float(
            best_row["Validation_ROC_AUC"]
        )
    }

    with open(
        RESULT_DIR / "best_depth_summary.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            best_info,
            f,
            indent=4
        )

    print("\n===== BEST DEPTH =====")

    print(
        json.dumps(
            best_info,
            indent=4
        )
    )


    # ==============================================
    # 5. ACCURACY CURVE
    # ==============================================

    x = range(len(results_df))

    plt.figure(figsize=(12, 6))

    plt.plot(
        x,
        results_df["Train_Accuracy"],
        marker="o",
        label="Train Accuracy"
    )

    plt.plot(
        x,
        results_df["Validation_Accuracy"],
        marker="s",
        label="Validation Accuracy"
    )

    plt.xticks(
        x,
        results_df["Max_Depth"]
    )

    plt.xlabel("Maximum Depth")
    plt.ylabel("Accuracy")
    plt.title("Decision Tree Depth vs Accuracy")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "10_depth_accuracy.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # ==============================================
    # 6. F1-MACRO CURVE
    # ==============================================

    plt.figure(figsize=(12, 6))

    plt.plot(
        x,
        results_df["Train_F1_macro"],
        marker="o",
        label="Train F1-macro"
    )

    plt.plot(
        x,
        results_df["Validation_F1_macro"],
        marker="s",
        label="Validation F1-macro"
    )

    plt.axvline(
        x=int(best_row.name),
        linestyle="--",
        color="gray",
        label=f"Best depth: {best_depth}"
    )

    plt.xticks(
        x,
        results_df["Max_Depth"]
    )

    plt.xlabel("Maximum Depth")
    plt.ylabel("F1-macro")
    plt.title("Decision Tree Depth vs F1-macro")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "11_depth_f1_macro.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # ==============================================
    # 7. MODEL COMPLEXITY
    # ==============================================

    plt.figure(figsize=(12, 6))

    plt.bar(
        x,
        results_df["Number_of_Leaves"]
    )

    plt.xticks(
        x,
        results_df["Max_Depth"]
    )

    plt.xlabel("Maximum Depth")
    plt.ylabel("Number of Leaves")
    plt.title("Decision Tree Model Complexity")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "12_depth_complexity.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # ==============================================
    # 8. GENERALIZATION GAP
    # ==============================================

    plt.figure(figsize=(12, 6))

    plt.plot(
        x,
        results_df["Accuracy_Gap"],
        marker="o",
        label="Accuracy Gap"
    )

    plt.plot(
        x,
        results_df["F1_Gap"],
        marker="s",
        label="F1-macro Gap"
    )

    plt.axhline(
        y=0,
        color="gray",
        linestyle="--"
    )

    plt.xticks(
        x,
        results_df["Max_Depth"]
    )

    plt.xlabel("Maximum Depth")
    plt.ylabel("Train - Validation Score")
    plt.title("Generalization Gap by Tree Depth")

    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "13_depth_generalization_gap.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


    # ==============================================
    # 9. BEST MODEL CONFUSION MATRIX
    # ==============================================

    save_confusion_matrix(
        best_model,
        X_val,
        y_val,
        f"Best Decision Tree - Depth {best_depth}",
        "14_best_depth_confusion_matrix.png"
    )


    # ==============================================
    # 10. VISUALIZE BEST TREE
    # ==============================================

    plt.figure(figsize=(24, 12))

    plot_tree(
        best_model,
        feature_names=FEATURES,
        class_names=[
            str(label)
            for label in best_model.classes_
        ],
        filled=True,
        rounded=True,
        max_depth=3,
        fontsize=9
    )

    plt.title(
        f"Best Decision Tree - Depth {best_depth}"
        " (First 3 Levels of Splits)"
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "15_best_depth_tree.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\n===== COMPLETED =====")

    print("Best depth:", best_depth)
    print("Models saved to:", MODEL_DIR)
    print("Results saved to:", RESULT_DIR)
    print("Figures saved to:", FIGURE_DIR)


if __name__ == "__main__":
    main()