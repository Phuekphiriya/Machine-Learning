import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_DIR = os.path.join(BASE_DIR, "result_csv")

INPUT_CANDIDATES = [
    os.path.join(BASE_DIR, "features_raw.csv"),
    os.path.join(BASE_DIR, "data_", "features_raw.csv"),
]


def resolve_input_csv():
    for path in INPUT_CANDIDATES:
        if os.path.isfile(path):
            return os.path.abspath(path)
    raise FileNotFoundError("Could not find features_raw.csv")


def main():
    os.makedirs(CSV_DIR, exist_ok=True)
    csv_path = resolve_input_csv()
    df = pd.read_csv(csv_path)
    df = df.loc[:, ~df.columns.str.contains("^Unnamed", na=False)].copy()
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    df = df[numeric_cols].apply(pd.to_numeric, errors="coerce")

    summary = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "count": df.count(),
        "missing": df.isna().sum(),
        "missing_%": (df.isna().mean() * 100).round(2),
        "mean": df.mean().round(4),
        "std": df.std().round(4),
        "min": df.min().round(6),
        "max": df.max().round(6),
    })
    summary.to_csv(os.path.join(CSV_DIR, "01_data_summary.csv"))
    df.to_csv(os.path.join(CSV_DIR, "01_data_loaded.csv"), index=False)
    print("Step 1 done | shape:", df.shape)


if __name__ == "__main__":
    main()