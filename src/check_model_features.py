
# Audit all saved model features

from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"

EXPECTED_FEATURES = [
    "Area",
    "Perimeter",
    "Major_Axis_Length",
    "Minor_Axis_Length",
    "Eccentricity",
    "Convex_Area",
    "Extent"
]

passed = 0
failed = 0

print("\n===== MODEL FEATURE AUDIT =====")

for path in sorted(MODEL_DIR.glob("*.joblib")):

    model = joblib.load(path)

    features = list(
        getattr(model, "feature_names_in_", [])
    )

    n_features = getattr(
        model, "n_features_in_", None
    )

    print("\nModel:", path.name)
    print("Number of features:", n_features)
    print("Features:", features)

    if (
        features == EXPECTED_FEATURES
        and n_features == 7
    ):
        print("Status: PASS")
        passed += 1

    else:
        print("Status: NEED REVIEW")

        missing = [
            f for f in EXPECTED_FEATURES
            if f not in features
        ]

        unexpected = [
            f for f in features
            if f not in EXPECTED_FEATURES
        ]

        print("Missing features:", missing)
        print("Unexpected features:", unexpected)

        failed += 1

print("\n===== AUDIT SUMMARY =====")
print("Total models:", passed + failed)
print("Passed:", passed)
print("Need review:", failed)

if failed == 0 and passed > 0:
    print("ALL MODELS PASSED")
else:
    print("MODEL AUDIT NEEDS REVIEW")
