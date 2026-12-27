from pathlib import Path
import json

import pandas as pd
import numpy as np

from sklearn.model_selection import (
    train_test_split,
    StratifiedGroupKFold
)

# ==============================
# 1. CAU HINH
# ==============================

ROOT = Path(__file__).resolve().parents[1]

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
SEED = 42


def main():

    # ==============================
    # 2. DOC DU LIEU
    # ==============================

    df = pd.read_csv(
        ROOT / "data/raw/rice.csv"
    )

    print("\n===== 1. DATASET INFORMATION =====")

    print("Shape:", df.shape)
    print("\nData types:")
    print(df.dtypes)

    # ==============================
    # 3. KIEM TRA SCHEMA
    # ==============================

    expected_columns = FEATURES + [TARGET]

    assert list(df.columns) == expected_columns, \
        "Sai cau truc du lieu"

    assert set(df[TARGET].unique()) == {
        "Cammeo", "Osmancik"
    }, "Nhan khong hop le"

    for col in FEATURES:
        assert pd.api.types.is_numeric_dtype(
            df[col]
        ), f"{col} khong phai kieu so"

    print("\nSchema: PASSED")

    # ==============================
    # 4. KIEM TRA MISSING VALUES
    # ==============================

    print("\n===== 2. MISSING VALUES =====")

    missing = df.isnull().sum()

    print(missing)

    total_missing = int(missing.sum())

    print("Total missing:", total_missing)

    # ==============================
    # 5. KIEM TRA DUPLICATE
    # ==============================

    print("\n===== 3. DUPLICATE RECORDS =====")

    duplicates = int(df.duplicated().sum())

    feature_duplicates = int(
        df.duplicated(subset=FEATURES).sum()
    )

    print("Full duplicates:", duplicates)

    print(
        "Feature duplicates:",
        feature_duplicates
    )

    # Kiem tra cung dac trung nhung khac nhan

    conflicts = int(
        (
            df.groupby(FEATURES)[TARGET]
            .nunique() > 1
        ).sum()
    )

    print("Label conflicts:", conflicts)

    # ==============================
    # 6. KIEM TRA GIA TRI KHONG HOP LE
    # ==============================

    print("\n===== 4. INVALID VALUES =====")

    invalid = {}

    for col in FEATURES:

        if col in ["Eccentricity", "Extent"]:

            count = (
                ~df[col].between(0, 1)
            ).sum()

        else:

            count = (df[col] <= 0).sum()

        invalid[col] = int(count)

        print(col, ":", count)

    non_finite = int(
        (~np.isfinite(df[FEATURES])).sum().sum()
    )

    total_invalid = sum(invalid.values())

    print("Total invalid:", total_invalid)
    print("Non-finite values:", non_finite)

    # ==============================
    # 7. KIEM TRA TRUOC KHI CHIA
    # ==============================

    if total_missing > 0:
        raise ValueError(
            "Phat hien missing values"
        )

    if total_invalid > 0 or non_finite > 0:
        raise ValueError(
            "Phat hien gia tri khong hop le"
        )

    if conflicts > 0:
        raise ValueError(
            "Phat hien xung dot nhan"
        )

    # Tao ma nhom theo 7 dac trung

    df["group_id"] = (
        pd.util.hash_pandas_object(
            df[FEATURES],
            index=False
        ).astype(str)
    )

    # ==============================
    # 8. CHIA DU LIEU
    # ==============================

    print("\n===== 5. DATA SPLIT =====")

    if feature_duplicates == 0:

        train, remaining = train_test_split(
            df,
            test_size=0.30,
            random_state=SEED,
            stratify=df[TARGET]
        )

        val, test = train_test_split(
            remaining,
            test_size=0.50,
            random_state=SEED,
            stratify=remaining[TARGET]
        )

        split_method = "Stratified Split"

    else:

        splitter = StratifiedGroupKFold(
            n_splits=20,
            shuffle=True,
            random_state=SEED
        )

        folds = [
            df.iloc[idx]
            for _, idx in splitter.split(
                df[FEATURES],
                df[TARGET],
                groups=df["group_id"]
            )
        ]

        train = pd.concat(folds[:14])
        val = pd.concat(folds[14:17])
        test = pd.concat(folds[17:])

        split_method = "Stratified Group Split"

    print("Method:", split_method)

    # ==============================
    # 9. KIEM TRA DATA LEAKAGE
    # ==============================

    print("\n===== 6. DATA LEAKAGE =====")

    assert set(train.group_id).isdisjoint(
        val.group_id
    )

    assert set(train.group_id).isdisjoint(
        test.group_id
    )

    assert set(val.group_id).isdisjoint(
        test.group_id
    )

    assert len(train) + len(val) + len(test) \
        == len(df)

    print("Train - Validation: PASSED")
    print("Train - Test: PASSED")
    print("Validation - Test: PASSED")
    print("Total records: PASSED")

    # ==============================
    # 10. KIEM TRA OUTLIER TREN TRAIN
    # ==============================

    print("\n===== 7. OUTLIER CHECK (TRAIN) =====")

    outlier_report = []

    for col in FEATURES:

        q1 = train[col].quantile(0.25)
        q3 = train[col].quantile(0.75)

        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        count = int(
            (
                (train[col] < lower)
                | (train[col] > upper)
            ).sum()
        )

        outlier_report.append({
            "Feature": col,
            "Q1": q1,
            "Q3": q3,
            "IQR": iqr,
            "Lower": lower,
            "Upper": upper,
            "Outlier_count": count
        })

        print(col, ":", count)

    # Khong tu dong xoa outlier

    # ==============================
    # 11. LUU CAC TAP DU LIEU
    # ==============================

    output = ROOT / "data/processed"
    output.mkdir(parents=True, exist_ok=True)

    reports = ROOT / "reports/results"
    reports.mkdir(parents=True, exist_ok=True)

    split_summary = []

    print("\n===== 8. SPLIT SUMMARY =====")

    for name, part in [
        ("train", train),
        ("validation", val),
        ("test", test)
    ]:

        part.to_csv(
            output / f"{name}.csv",
            index=False
        )

        counts = part[TARGET].value_counts()

        summary = {
            "Split": name,
            "Samples": len(part),
            "Percentage": round(
                len(part) / len(df) * 100, 2
            ),
            "Cammeo": int(
                counts.get("Cammeo", 0)
            ),
            "Osmancik": int(
                counts.get("Osmancik", 0)
            )
        }

        split_summary.append(summary)

    summary_df = pd.DataFrame(split_summary)

    print(summary_df.to_string(index=False))

    summary_df.to_csv(
        reports / "split_summary.csv",
        index=False
    )

    pd.DataFrame(outlier_report).to_csv(
        reports / "outlier_report.csv",
        index=False
    )

    # ==============================
    # 12. LUU BAO CAO CHAT LUONG
    # ==============================

    quality_report = {
        "total_samples": len(df),
        "original_columns": 8,
        "missing_values": total_missing,
        "missing_by_feature": {
            k: int(v) for k, v in missing.items()
        },
        "full_duplicates": duplicates,
        "feature_duplicates": feature_duplicates,
        "label_conflicts": conflicts,
        "invalid_values": total_invalid,
        "invalid_by_feature": invalid,
        "non_finite_values": non_finite,
        "split_method": split_method,
        "random_seed": SEED,
        "data_leakage_check": "PASSED"
    }

    with open(
        reports / "data_quality.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            quality_report,
            f,
            indent=4
        )

    print("\n===== HOAN THANH =====")

    print("Data saved to:", output)
    print("Reports saved to:", reports)


if __name__ == "__main__":
    main()