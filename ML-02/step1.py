# step1.py
# Step 1: Load raw multi-channel EEG signals from features_raw.csv
# Output: results/eeg_raw.csv

import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)

# ค้นหาไฟล์ features_raw.csv อัตโนมัติทั้งในโฟลเดอร์เดียวกับสคริปต์และโฟลเดอร์แม่
CANDIDATE_FILES = [
    os.path.join(BASE_DIR, "features_raw.csv"),
    os.path.join(PARENT_DIR, "features_raw.csv"),
    os.path.join(os.getcwd(), "features_raw.csv"),
]

OUT_DIR = os.path.join(BASE_DIR, "results")

EEG_CHANNELS = [
    "Fp1", "AF3", "F3", "F7", "FC5", "FC1", "C3", "T7",
    "CP5", "CP1", "P3", "P7", "PO3", "O1", "Oz", "Pz",
    "Fp2", "AF4", "Fz", "F4", "F8", "FC6", "FC2", "Cz",
    "C4", "T8", "CP6", "CP2", "P4", "P8", "PO4", "O2",
]


def resolve_input_file():
    for path in CANDIDATE_FILES:
        if os.path.isfile(path):
            return os.path.abspath(path)
    raise FileNotFoundError(
        "ไม่พบไฟล์ features_raw.csv ในตำแหน่งที่ตรวจสอบ:\n" + "\n".join(CANDIDATE_FILES)
    )


def load_one_csv(path):
    df = pd.read_csv(path)
    # ลบคอลัมน์ว่างส่วนเกิน เช่น 'Unnamed: 32'
    df = df.loc[:, ~df.columns.str.contains("^Unnamed", na=False)]

    available_channels = [ch for ch in EEG_CHANNELS if ch in df.columns]
    if not available_channels:
        raise ValueError("ไม่พบคอลัมน์สัญญาณ EEG ที่คาดหวังในไฟล์ CSV")

    df = df[available_channels].copy()
    return df


def load_all_data(file_path, format_as_segments=False):
    df_raw = load_one_csv(file_path)
    file_name = os.path.basename(file_path)

    if not format_as_segments:
        df_out = df_raw.copy()
        df_out.insert(0, "time_idx", range(len(df_out)))
        df_out.insert(0, "file", file_name)
        return df_out

    rows = []
    for ch in df_raw.columns:
        signal = df_raw[ch].tolist()
        rows.append([file_name, ch] + signal)

    n_points = len(df_raw)
    columns = ["file", "channel"] + [f"x{i}" for i in range(n_points)]
    return pd.DataFrame(rows, columns=columns)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    input_path = resolve_input_file()
    df = load_all_data(input_path, format_as_segments=False)

    print("Using input file:", input_path)
    print("Data shape:", df.shape)
    print("Channels count:", len(EEG_CHANNELS))
    print(df.head(3))

    out_path = os.path.join(OUT_DIR, "eeg_raw.csv")
    df.to_csv(out_path, index=False)
    print("Saved ->", out_path)