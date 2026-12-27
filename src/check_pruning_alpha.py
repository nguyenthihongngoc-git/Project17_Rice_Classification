
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from pathlib import Path

# Load training data
ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(
    ROOT / "data" / "processed" / "train.csv"
)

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

# Two best alpha values
alphas = [
    0.008791176372110528,
    0.011458035245512373
]

models = []

print("\n===== ALPHA COMPARISON =====")

for alpha in alphas:

    model = DecisionTreeClassifier(
        criterion="gini",
        ccp_alpha=alpha,
        random_state=42
    )

    model.fit(X, y)

    models.append(model)

    print("\nAlpha:", alpha)
    print("Depth:", model.get_depth())
    print("Leaves:", model.get_n_leaves())
    print("Nodes:", model.tree_.node_count)


# Compare tree structures safely

model_1 = models[0]
model_2 = models[1]

same_structure = False

if (
    model_1.tree_.node_count
    == model_2.tree_.node_count
):
    same_structure = (
        (model_1.tree_.children_left == model_2.tree_.children_left).all()
        and
        (model_1.tree_.children_right == model_2.tree_.children_right).all()
        and
        (model_1.tree_.feature == model_2.tree_.feature).all()
        and
        (model_1.tree_.threshold == model_2.tree_.threshold).all()
    )

print("\n===== STRUCTURE COMPARISON =====")
print("Same tree structure:", same_structure)


# Compare both models on validation data

val_df = pd.read_csv(
    ROOT / "data" / "processed" / "validation.csv"
)

X_val = val_df[FEATURES]
y_val = val_df["Class"]

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score
)

print("\n===== VALIDATION COMPARISON =====")

for alpha, model in zip(alphas, models):

    predictions = model.predict(X_val)

    probabilities = model.predict_proba(X_val)

    positive_index = list(
        model.classes_
    ).index("Osmancik")

    auc = roc_auc_score(
        (y_val == "Osmancik").astype(int),
        probabilities[:, positive_index]
    )

    print("\nAlpha:", alpha)
    print("Depth:", model.get_depth())
    print("Leaves:", model.get_n_leaves())

    print(
        "Accuracy:",
        round(accuracy_score(y_val, predictions), 4)
    )

    print(
        "Precision-macro:",
        round(
            precision_score(
                y_val, predictions,
                average="macro"
            ), 4
        )
    )

    print(
        "Recall-macro:",
        round(
            recall_score(
                y_val, predictions,
                average="macro"
            ), 4
        )
    )

    print(
        "F1-macro:",
        round(
            f1_score(
                y_val, predictions,
                average="macro"
            ), 4
        )
    )

    print("ROC-AUC:", round(auc, 4))
