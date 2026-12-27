
from pathlib import Path
import joblib
import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_validate

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
RESULT_DIR = ROOT / "reports" / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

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


models = {
    "Decision Tree Depth 1": "decision_tree_depth1.joblib",
    "Decision Tree Best Depth": "decision_tree_best_depth.joblib",
    "Decision Tree Pruned": "decision_tree_pruned.joblib",
    "Decision Tree Pruned CV": "decision_tree_pruned_cv.joblib",
    "Random Forest": "random_forest_best.joblib"
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision_macro": "precision_macro",
    "recall_macro": "recall_macro",
    "f1_macro": "f1_macro",
    "roc_auc": "roc_auc"
}

results = []

print("\n===== 5-FOLD MODEL CROSS VALIDATION =====")

for name, filename in models.items():

    print("\nEvaluating:", name)

    model = joblib.load(MODEL_DIR / filename)

    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=True
    )

    row = {"Model": name}

    for metric in scoring:

        train_mean = scores[f"train_{metric}"].mean()
        test_mean = scores[f"test_{metric}"].mean()
        test_std = scores[f"test_{metric}"].std()

        row[f"Train_{metric}_mean"] = train_mean
        row[f"CV_{metric}_mean"] = test_mean
        row[f"CV_{metric}_std"] = test_std

        if metric == "accuracy":
            row["CV_Accuracy_Gap"] = train_mean - test_mean

        print(
            f"{metric}: "
            f"{test_mean:.4f} "
            f"+/- {test_std:.4f}"
        )

    results.append(row)

result_df = pd.DataFrame(results)

result_df = result_df.sort_values(
    "CV_f1_macro_mean",
    ascending=False
)

result_df.to_csv(
    RESULT_DIR / "model_cross_validation.csv",
    index=False
)

print("\n===== FINAL CV COMPARISON =====")
print(result_df.round(4).to_string(index=False))

print("\nSaved:", RESULT_DIR / "model_cross_validation.csv")
print("\nCROSS VALIDATION COMPLETED")
