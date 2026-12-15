# step2.py
# Step 2: Prepare data for clustering (No scipy required)
#   2.1 Low-pass filter 40 Hz (remove high frequency noise via FFT)
#   2.2 Extract features from each EEG channel/segment
#       - time domain: mean, std, min, max, range, skewness, kurtosis,
#                      line length, zero crossing
#       - frequency domain: band power of delta, theta, alpha, beta, gamma
# Input : results/eeg_raw.csv (or features_raw.csv fallback)
# Output: results/eeg_features.csv

import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)
OUT_DIR = os.path.join(BASE_DIR, "results")

FS = 128.0         # sampling rate (Hz) — ปรับเป็น 173.61 หากใช้ข้อมูล Bonn EEG
CUTOFF = 40.0      # low-pass cutoff (Hz)

EEG_CHANNELS = [
    "Fp1", "AF3", "F3", "F7", "FC5", "FC1", "C3", "T7",
    "CP5", "CP1", "P3", "P7", "PO3", "O1", "Oz", "Pz",
    "Fp2", "AF4", "Fz", "F4", "F8", "FC6", "FC2", "Cz",
    "C4", "T8", "CP6", "CP2", "P4", "P8", "PO4", "O2",
]

# EEG frequency bands (Hz)
BANDS = {
    "delta": [0.5, 4],
    "theta": [4, 8],
    "alpha": [8, 13],
    "beta": [13, 30],
    "gamma": [30, 40],
}


def find_raw_csv():
    candidates = [
        os.path.join(OUT_DIR, "eeg_raw.csv"),
        os.path.join(BASE_DIR, "features_raw.csv"),
        os.path.join(PARENT_DIR, "features_raw.csv"),
        os.path.join(os.getcwd(), "features_raw.csv"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return os.path.abspath(path)
    raise FileNotFoundError(
        "ไม่พบไฟล์ input ที่ต้องการ:\n" + "\n".join(candidates)
    )


def lowpass_filter(signal, cutoff=CUTOFF, fs=FS):
    # FFT-based low-pass filter (ไม่ต้องใช้ scipy)
    sig = np.asarray(signal, dtype=float)
    n = len(sig)
    if n == 0:
        return sig
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    spectrum = np.fft.rfft(sig)
    spectrum[freqs > cutoff] = 0.0
    return np.fft.irfft(spectrum, n=n)


def band_power(signal, fs=FS):
    # Power spectral density via FFT periodogram (ไม่ต้องใช้ scipy)
    sig = np.asarray(signal, dtype=float)
    n = len(sig)
    if n == 0:
        return {name: 0.0 for name in BANDS}
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    psd = (np.abs(np.fft.rfft(sig)) ** 2) / (n * fs)
    step = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
    powers = {}
    for name, (low, high) in BANDS.items():
        idx = (freqs >= low) & (freqs < high)
        powers[name] = float(np.sum(psd[idx]) * step)
    return powers


def calc_skew_kurtosis(signal):
    x = np.asarray(signal, dtype=float)
    mean_val = np.mean(x)
    std_val = np.std(x)
    if std_val == 0:
        return 0.0, 0.0
    z = (x - mean_val) / std_val
    skewness_val = float(np.mean(z ** 3))
    kurtosis_val = float(np.mean(z ** 4) - 3.0)
    return skewness_val, kurtosis_val


def extract_features(signal):
    x = np.asarray(signal, dtype=float)
    skew_val, kurt_val = calc_skew_kurtosis(x)

    f = {}
    # time domain
    f["mean"] = float(np.mean(x))
    f["std"] = float(np.std(x))
    f["min"] = float(np.min(x))
    f["max"] = float(np.max(x))
    f["range"] = float(np.max(x) - np.min(x))
    f["skewness"] = skew_val
    f["kurtosis"] = kurt_val
    f["line_length"] = float(np.sum(np.abs(np.diff(x))))
    f["zero_cross"] = int(np.sum(np.diff(np.sign(x - np.mean(x))) != 0))

    # frequency domain (log scale + relative power)
    powers = band_power(x)
    total = sum(powers.values())
    for name, val in powers.items():
        f["log_" + name] = float(np.log10(val + 1e-10))
        f["rel_" + name] = float(val / total) if total > 0 else 0.0
    return f


def build_signal_records(df, source_name):
    df = df.loc[:, ~df.columns.str.contains("^Unnamed", na=False)]
    signal_cols = [c for c in df.columns if c.startswith("x") and c[1:].isdigit()]

    if len(signal_cols) > 0:
        id_col = "channel" if "channel" in df.columns else ("label" if "label" in df.columns else None)
        records = []
        for i in range(len(df)):
            sig = df.loc[i, signal_cols].values.astype(float)
            records.append({
                "file": df.loc[i, "file"] if "file" in df.columns else source_name,
                "channel": df.loc[i, id_col] if id_col else f"row_{i}",
                "signal": sig,
            })
        return records

    ch_cols = [c for c in EEG_CHANNELS if c in df.columns]
    if not ch_cols:
        ch_cols = [c for c in df.columns if c not in ["file", "time_idx", "label", "channel"]]

    file_val = df["file"].iloc[0] if "file" in df.columns and len(df) > 0 else source_name
    records = []
    for ch in ch_cols:
        sig = df[ch].dropna().values.astype(float)
        records.append({
            "file": file_val,
            "channel": ch,
            "signal": sig,
        })
    return records


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    input_path = find_raw_csv()
    raw = pd.read_csv(input_path)
    print("Loaded input:", input_path, "| shape:", raw.shape)

    records = build_signal_records(raw, os.path.basename(input_path))
    feature_rows = []

    for rec in records:
        filtered_sig = lowpass_filter(rec["signal"])
        feats = extract_features(filtered_sig)
        feats["file"] = rec["file"]
        feats["channel"] = rec["channel"]
        feature_rows.append(feats)

    features = pd.DataFrame(feature_rows)
    front_cols = ["file", "channel"]
    other_cols = [c for c in features.columns if c not in front_cols]
    features = features[front_cols + other_cols]

    out_path = os.path.join(OUT_DIR, "eeg_features.csv")
    features.to_csv(out_path, index=False)
    print("Feature table:", features.shape)
    print("Saved ->", out_path)