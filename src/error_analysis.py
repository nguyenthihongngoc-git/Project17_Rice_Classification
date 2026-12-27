
"""
Project 17 - Rice Classification
Step 12: Error Analysis

Analyze misclassified samples on the validation set.
No test data is used.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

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

TARGET = "Class"

CLASSES = ["Cammeo", "Osmancik"]

MODELS = {
    "DT_Depth1":
        "decision_tree_depth1.joblib",

    "DT_BestDepth":
        "decision_tree_best_depth.joblib",

    "DT_Pruned":
        "decision_tree_pruned.joblib",

    "DT_Pruned_CV":
        "decision_tree_pruned_cv.joblib",

    "RF_Original":
        "random_forest_best.joblib",

    "RF_Tuned":
        "random_forest_tuned.joblib"
}

# ==================================================
# 2. LOAD VALIDATION DATA
# ==================================================

df = pd.read_csv(
    DATA_DIR / "validation.csv"
)

X = df[FEATURES]
y = df[TARGET]

assert X.shape[1] == 7
assert "group_id" not in X.columns

print("\n===== VALIDATION DATA =====")
print("Shape:", X.shape)
print("Features:", X.columns.tolist())

print("\nClass distribution:")
print(y.value_counts())

# ==================================================
# 3. ANALYZE ALL MODELS
# ==================================================

summary_rows = []
error_frames = []
feature_rows = []
confidence_rows = []

prediction_table = df[FEATURES].copy()

prediction_table.insert(
    0, "Sample_ID", np.arange(len(df))
)

prediction_table["Actual_Class"] = y

error_flags = pd.DataFrame(index=df.index)

model_results = {}

print("\n===== MODEL ERROR ANALYSIS =====")

for model_name, filename in MODELS.items():

    print(f"\nAnalyzing: {model_name}")

    model = joblib.load(
        MODEL_DIR / filename
    )

    assert list(model.feature_names_in_) == FEATURES

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    confidence = probabilities.max(axis=1)

    positive_index = list(
        model.classes_
    ).index("Osmancik")

    osmancik_probability = probabilities[
        :, positive_index
    ]

    incorrect = predictions != y.to_numpy()
    correct = ~incorrect

    total_errors = int(incorrect.sum())

    prediction_table[
        f"{model_name}_Prediction"
    ] = predictions

    prediction_table[
        f"{model_name}_Confidence"
    ] = confidence

    prediction_table[
        f"{model_name}_P_Osmancik"
    ] = osmancik_probability

    error_flags[model_name] = incorrect

    model_results[model_name] = {
        "predictions": predictions,
        "confidence": confidence,
        "incorrect": incorrect
    }

    print("Correct:", int(correct.sum()))
    print("Incorrect:", total_errors)

    print(
        "Error rate:",
        round(total_errors / len(df), 4)
    )

    # ----------------------------------------------
    # Error summary by actual class
    # ----------------------------------------------

    for class_name in CLASSES:

        class_mask = (
            y.to_numpy() == class_name
        )

        class_total = int(class_mask.sum())

        class_errors = int(
            (class_mask & incorrect).sum()
        )

        class_correct = (
            class_total - class_errors
        )

        summary_rows.append({
            "Model": model_name,
            "Actual_Class": class_name,
            "Total_Samples": class_total,
            "Correct": class_correct,
            "Incorrect": class_errors,
            "Error_Rate":
                class_errors / class_total
        })

        print(
            f"{class_name}: "
            f"{class_errors}/{class_total} errors"
        )

        # Compare features within the same class
        correct_group = X.loc[
            class_mask & correct
        ]

        incorrect_group = X.loc[
            class_mask & incorrect
        ]

        for feature in FEATURES:

            correct_mean = correct_group[
                feature
            ].mean()

            incorrect_mean = incorrect_group[
                feature
            ].mean()

            feature_rows.append({
                "Model": model_name,
                "Actual_Class": class_name,
                "Feature": feature,

                "Correct_Count":
                    len(correct_group),

                "Incorrect_Count":
                    len(incorrect_group),

                "Correct_Mean":
                    correct_mean,

                "Incorrect_Mean":
                    incorrect_mean,

                "Mean_Difference":
                    incorrect_mean - correct_mean,

                "Correct_Median":
                    correct_group[feature].median(),

                "Incorrect_Median":
                    incorrect_group[feature].median(),

                "Correct_Std":
                    correct_group[feature].std(),

                "Incorrect_Std":
                    incorrect_group[feature].std()
            })

    # ----------------------------------------------
    # Extract misclassified samples
    # ----------------------------------------------

    errors = prediction_table.loc[
        incorrect,
        ["Sample_ID"] + FEATURES
    ].copy()

    errors["Model"] = model_name

    errors["Actual_Class"] = (
        y.to_numpy()[incorrect]
    )

    errors["Predicted_Class"] = (
        predictions[incorrect]
    )

    errors["Confidence"] = (
        confidence[incorrect]
    )

    errors["P_Osmancik"] = (
        osmancik_probability[incorrect]
    )

    error_frames.append(errors)

    # ----------------------------------------------
    # Confidence statistics
    # ----------------------------------------------

    confidence_rows.append({
        "Model": model_name,

        "Mean_Confidence_Correct":
            float(confidence[correct].mean()),

        "Mean_Confidence_Incorrect":
            float(confidence[incorrect].mean()),

        "Incorrect_Confidence_GE_90":
            int(
                (
                    incorrect
                    & (confidence >= 0.90)
                ).sum()
            ),

        "Incorrect_Confidence_LE_60":
            int(
                (
                    incorrect
                    & (confidence <= 0.60)
                ).sum()
            )
    })

# ==================================================
# 4. SAVE ERROR ANALYSIS RESULTS
# ==================================================

summary = pd.DataFrame(summary_rows)

summary.to_csv(
    RESULT_DIR / "error_analysis_summary.csv",
    index=False
)

errors_df = pd.concat(
    error_frames,
    ignore_index=True
)

errors_df.to_csv(
    RESULT_DIR / "misclassified_samples.csv",
    index=False
)

feature_stats = pd.DataFrame(feature_rows)

feature_stats.to_csv(
    RESULT_DIR / "error_feature_statistics.csv",
    index=False
)

confidence_stats = pd.DataFrame(
    confidence_rows
)

confidence_stats.to_csv(
    RESULT_DIR / "error_confidence_statistics.csv",
    index=False
)

# ==================================================
# 5. COMMON MISCLASSIFIED SAMPLES
# ==================================================

prediction_table["Number_of_Models_Wrong"] = (
    error_flags.sum(axis=1)
)

prediction_table.to_csv(
    RESULT_DIR / "validation_predictions.csv",
    index=False
)

common_errors = prediction_table.loc[
    prediction_table["Number_of_Models_Wrong"]
    == len(MODELS)
].copy()

common_errors.to_csv(
    RESULT_DIR / "common_misclassified_samples.csv",
    index=False
)

print("\n===== COMMON ERRORS =====")

print(
    "Wrong in all models:",
    len(common_errors)
)

print(
    "Wrong in at least one model:",
    int(error_flags.any(axis=1).sum())
)

print(
    "Correct in all models:",
    int((~error_flags.any(axis=1)).sum())
)

# ==================================================
# 6. ERROR OVERLAP MATRIX
# ==================================================

flags = error_flags.astype(int)

overlap = flags.T.dot(flags)

overlap.to_csv(
    RESULT_DIR / "error_overlap_matrix.csv"
)

print("\n===== ERROR OVERLAP MATRIX =====")
print(overlap.to_string())

plt.figure(figsize=(10, 8))

sns.heatmap(
    overlap,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Misclassification Overlap Between Models")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "38_error_overlap_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==================================================
# 7. ERROR RATE BY CLASS
# ==================================================

plot_summary = summary.copy()

plot_summary["Error_Percent"] = (
    plot_summary["Error_Rate"] * 100
)

plt.figure(figsize=(12, 6))

sns.barplot(
    data=plot_summary,
    x="Model",
    y="Error_Percent",
    hue="Actual_Class"
)

plt.title("Validation Error Rate by Rice Class")

plt.xlabel("Model")
plt.ylabel("Error Rate (%)")

plt.xticks(rotation=20)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "39_error_rate_by_class.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==================================================
# 8. SCATTER PLOTS OF MISCLASSIFIED SAMPLES
# ==================================================

feature_pairs = [
    ("Major_Axis_Length", "Perimeter"),
    ("Area", "Eccentricity"),
    ("Major_Axis_Length", "Minor_Axis_Length")
]

selected_models = [
    "DT_Depth1",
    "DT_Pruned_CV",
    "RF_Original",
    "RF_Tuned"
]

class_colors = {
    "Cammeo": "#2563eb",
    "Osmancik": "#16a34a"
}

for i, (feature_x, feature_y) in enumerate(
    feature_pairs, start=40
):

    fig, axes = plt.subplots(
        2, 2,
        figsize=(15, 12)
    )

    for ax, model_name in zip(
        axes.flat, selected_models
    ):

        incorrect = model_results[
            model_name
        ]["incorrect"]

        for class_name in CLASSES:

            class_mask = (
                y.to_numpy() == class_name
            )

            correct_mask = (
                class_mask & ~incorrect
            )

            ax.scatter(
                X.loc[correct_mask, feature_x],
                X.loc[correct_mask, feature_y],
                color=class_colors[class_name],
                alpha=0.35,
                s=20,
                label=f"{class_name} - Correct"
            )

        ax.scatter(
            X.loc[incorrect, feature_x],
            X.loc[incorrect, feature_y],
            color="red",
            marker="x",
            s=45,
            label="Misclassified"
        )

        ax.set_title(model_name)
        ax.set_xlabel(feature_x)
        ax.set_ylabel(feature_y)

        ax.legend(fontsize=8)

    fig.suptitle(
        f"Error Regions: {feature_x} vs {feature_y}",
        fontsize=15
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    fig.savefig(
        FIGURE_DIR /
        f"{i:02d}_error_scatter.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

# ==================================================
# 9. CONFIDENCE DISTRIBUTION
# ==================================================

confidence_frames = []

for model_name in MODELS:

    result = model_results[model_name]

    confidence_frames.append(
        pd.DataFrame({
            "Model": model_name,

            "Confidence":
                result["confidence"],

            "Prediction_Status":
                np.where(
                    result["incorrect"],
                    "Incorrect",
                    "Correct"
                )
        })
    )

confidence_df = pd.concat(
    confidence_frames,
    ignore_index=True
)

plt.figure(figsize=(13, 7))

sns.boxplot(
    data=confidence_df,
    x="Model",
    y="Confidence",
    hue="Prediction_Status"
)

plt.title(
    "Prediction Confidence: Correct vs Incorrect"
)

plt.xlabel("Model")
plt.ylabel("Maximum Predicted Probability")

plt.xticks(rotation=20)

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "43_error_confidence_boxplot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ==================================================
# 10. FEATURE ANALYSIS
# ==================================================

plot_df = df[FEATURES + [TARGET]].copy()

plot_df["Prediction_Status"] = np.where(
    model_results["RF_Tuned"]["incorrect"],
    "Incorrect",
    "Correct"
)

fig, axes = plt.subplots(
    3, 3,
    figsize=(17, 14)
)

for ax, feature in zip(
    axes.flat, FEATURES
):

    sns.boxplot(
        data=plot_df,
        x=TARGET,
        y=feature,
        hue="Prediction_Status",
        ax=ax
    )

    ax.set_title(feature)

for ax in axes.flat[len(FEATURES):]:
    ax.set_visible(False)

fig.suptitle(
    "RF Tuned - Feature Distribution by Error Status",
    fontsize=16
)

fig.tight_layout(
    rect=[0, 0, 1, 0.96]
)

fig.savefig(
    FIGURE_DIR / "44_error_feature_boxplots.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# ==================================================
# 11. PRINT FINAL RESULTS
# ==================================================

print("\n===== ERROR SUMMARY =====")

print(
    summary.round(4).to_string(index=False)
)

print("\n===== CONFIDENCE SUMMARY =====")

print(
    confidence_stats.round(4).to_string(
        index=False
    )
)

print("\n===== RF TUNED FEATURE STATISTICS =====")

rf_feature_stats = feature_stats.loc[
    feature_stats["Model"] == "RF_Tuned"
]

print(
    rf_feature_stats[
        [
            "Actual_Class",
            "Feature",
            "Correct_Mean",
            "Incorrect_Mean",
            "Mean_Difference"
        ]
    ].round(4).to_string(index=False)
)

print("\n===== MOST DIFFICULT SAMPLES =====")

print(
    prediction_table[
        [
            "Sample_ID",
            "Actual_Class",
            "Major_Axis_Length",
            "Perimeter",
            "Number_of_Models_Wrong"
        ]
    ].sort_values(
        "Number_of_Models_Wrong",
        ascending=False
    ).head(10).to_string(index=False)
)

print("\n===== ERROR ANALYSIS COMPLETED =====")
print("Results saved successfully.")
print("No test data was used.")
