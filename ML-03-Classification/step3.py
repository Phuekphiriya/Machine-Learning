import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_DIR = os.path.join(BASE_DIR, "result_csv")

TEST_SIZE = 0.2
RANDOM_STATE = 42
WINDOW_SIZE = 16
CLASS_NAMES = ["Low", "Medium", "High"]
TARGET = "Signal_Level"


def main():
    os.makedirs(CSV_DIR, exist_ok=True)
    df = pd.read_csv(os.path.join(CSV_DIR, "01_data_loaded.csv"))

    cleaned = df.dropna(how="all").copy()
    if cleaned.isna().sum().sum() > 0:
        cleaned = cleaned.interpolate(method="linear", limit_direction="both").fillna(0.0)

    vals = cleaned.to_numpy(dtype=float)
    feat = cleaned.copy()
    feat["Sample_Idx"] = np.arange(len(cleaned))
    feat["Row_Mean"] = np.mean(vals, axis=1)
    feat["Row_Std"] = np.std(vals, axis=1)
    feat["Row_RMS"] = np.sqrt(np.mean(vals ** 2, axis=1))
    feat["Row_MaxAbs"] = np.max(np.abs(vals), axis=1)
    feat["Win_RMS"] = feat["Row_RMS"].rolling(window=WINDOW_SIZE, min_periods=1).mean()
    feat["Win_Diff"] = (
        feat["Row_RMS"].diff().rolling(window=WINDOW_SIZE, min_periods=1).std().fillna(0.0)
    )

    score = cleaned.mean(axis=1)
    feat[TARGET], bins = pd.qcut(
        score, q=3, labels=[0, 1, 2], retbins=True, duplicates="drop"
    )
    feat[TARGET] = feat[TARGET].astype(int)

    bin_table = pd.DataFrame({
        "class": CLASS_NAMES[: len(bins) - 1],
        "min_val": np.round(bins[:-1], 6),
        "max_val": np.round(bins[1:], 6),
    })

    feature_cols = [c for c in feat.columns if c != TARGET]
    X = feat[feature_cols]
    y = feat[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    feat.to_csv(os.path.join(CSV_DIR, "03_preprocessed_data.csv"), index=False)
    bin_table.to_csv(os.path.join(CSV_DIR, "03_class_thresholds.csv"), index=False)
    pd.concat([X_train, y_train], axis=1).to_csv(os.path.join(CSV_DIR, "train_data.csv"))
    pd.concat([X_test, y_test], axis=1).to_csv(os.path.join(CSV_DIR, "test_data.csv"))

    count = pd.DataFrame({
        "train": y_train.value_counts().sort_index(),
        "test": y_test.value_counts().sort_index(),
    })
    count.index = CLASS_NAMES[: len(count)]
    count.to_csv(os.path.join(CSV_DIR, "03_class_count.csv"))
    print("Step 3 done | Train:", X_train.shape, "| Test:", X_test.shape)


if __name__ == "__main__":
    main()