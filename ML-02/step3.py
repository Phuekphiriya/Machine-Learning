# step3.py
# Step 3: K-Means clustering (No sklearn or scipy required)
#   3.1 Standardize features (mean = 0, std = 1)
#   3.2 Elbow method + silhouette for k = 2..10 to choose k
#   3.3 Train K-Means with k = 5 and k = 2
#   3.4 Reduce to 2D with PCA via SVD (only for plotting)
# Input : results/eeg_features.csv
# Output: results/elbow_result.csv
#         results/cluster_result.csv
#         results/cluster_centers.csv

import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)
OUT_DIR = os.path.join(BASE_DIR, "results")

K_MAIN = 5
RANDOM_STATE = 42
META_CANDIDATES = ["file", "channel", "label", "time_idx"]


def find_features_csv():
    candidates = [
        os.path.join(OUT_DIR, "eeg_features.csv"),
        os.path.join(BASE_DIR, "eeg_features.csv"),
        os.path.join(PARENT_DIR, "eeg_features.csv"),
        os.path.join(os.getcwd(), "eeg_features.csv"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return os.path.abspath(path)
    raise FileNotFoundError(
        "ไม่พบไฟล์ eeg_features.csv กรุณารัน step2.py ก่อน:\n" + "\n".join(candidates)
    )


def load_features(csv_path):
    df = pd.read_csv(csv_path)
    df = df.loc[:, ~df.columns.str.contains("^Unnamed", na=False)]

    drop_cols = [c for c in META_CANDIDATES if c in df.columns]
    feature_cols = [c for c in df.columns if c not in drop_cols]
    if "mean" in feature_cols:
        feature_cols.remove("mean")

    numeric_df = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    valid_mask = ~numeric_df.isna().any(axis=1)
    df = df.loc[valid_mask].reset_index(drop=True)
    df[feature_cols] = numeric_df.loc[valid_mask].reset_index(drop=True)

    return df, feature_cols


def standardize_matrix(X_raw):
    mean_vec = np.mean(X_raw, axis=0)
    std_vec = np.std(X_raw, axis=0, ddof=0)
    std_safe = np.where(std_vec == 0, 1.0, std_vec)
    X_scaled = (X_raw - mean_vec) / std_safe
    return X_scaled, mean_vec, std_safe


def inverse_standardize(X_scaled, mean_vec, std_safe):
    return X_scaled * std_safe + mean_vec


def kmeans_numpy(X, k, n_init=10, max_iter=300, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    n_samples = len(X)
    best_inertia = np.inf
    best_labels = None
    best_centers = None

    for _ in range(n_init):
        init_idx = rng.choice(n_samples, size=k, replace=False)
        centers = X[init_idx].copy()
        labels = np.zeros(n_samples, dtype=int)

        for _ in range(max_iter):
            # ระยะทางกำลังสองระหว่างแต่ละจุดกับจุดศูนย์กลางแต่ละกลุ่ม
            diff = X[:, None, :] - centers[None, :, :]
            sq_dists = np.sum(diff ** 2, axis=2)
            new_labels = np.argmin(sq_dists, axis=1)

            new_centers = np.zeros_like(centers)
            for c in range(k):
                mask = new_labels == c
                if np.any(mask):
                    new_centers[c] = np.mean(X[mask], axis=0)
                else:
                    new_centers[c] = X[rng.integers(0, n_samples)]

            if np.array_equal(new_labels, labels) and np.allclose(new_centers, centers):
                break
            labels = new_labels
            centers = new_centers

        inertia = float(np.sum((X - centers[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
            best_centers = centers.copy()

    return best_labels, best_centers, best_inertia


def silhouette_numpy(X, labels):
    n_samples = len(X)
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2 or len(unique_labels) >= n_samples:
        return 0.0

    diff = X[:, None, :] - X[None, :, :]
    dist_matrix = np.sqrt(np.sum(diff ** 2, axis=2))
    sil_values = np.zeros(n_samples, dtype=float)

    for i in range(n_samples):
        c_i = labels[i]
        same_mask = labels == c_i
        same_mask[i] = False
        a_i = float(np.mean(dist_matrix[i, same_mask])) if np.any(same_mask) else 0.0

        b_i = np.inf
        for c_other in unique_labels:
            if c_other == c_i:
                continue
            other_mask = labels == c_other
            if np.any(other_mask):
                b_i = min(b_i, float(np.mean(dist_matrix[i, other_mask])))

        denom = max(a_i, b_i)
        sil_values[i] = (b_i - a_i) / denom if denom > 0 else 0.0

    return float(np.mean(sil_values))


def pca_2d_numpy(X):
    X_centered = X - np.mean(X, axis=0)
    _, s_vals, vt = np.linalg.svd(X_centered, full_matrices=False)
    total_var = float(np.sum(s_vals ** 2))
    if total_var > 0:
        explained_ratio = (s_vals ** 2) / total_var
    else:
        explained_ratio = np.zeros(len(s_vals), dtype=float)
    X_pca = X_centered @ vt[:2].T
    return X_pca, explained_ratio[:2]


def run_elbow(X, k_min=2, k_max=10):
    n_samples = len(X)
    if n_samples < 3:
        raise ValueError(f"จำนวนแถวข้อมูลน้อยเกินไป ({n_samples} แถว) สำหรับทำ K-Means")

    upper_k = min(k_max, n_samples - 1)
    result = []
    for k in range(k_min, upper_k + 1):
        labels, _, inertia = kmeans_numpy(X, k=k, n_init=10, seed=RANDOM_STATE)
        sil = silhouette_numpy(X, labels)
        result.append([k, inertia, sil])
        print(
            "k =", k,
            " inertia =", round(inertia, 2),
            " silhouette =", round(sil, 4),
        )
    return pd.DataFrame(result, columns=["k", "inertia", "silhouette"])


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    features_path = find_features_csv()
    df, feature_cols = load_features(features_path)
    print("Loaded features from:", features_path)
    print("Samples:", len(df), "| Use", len(feature_cols), "features:", feature_cols)

    # 3.1 Standardize
    X_raw = df[feature_cols].to_numpy(dtype=float)
    X, mean_vec, std_safe = standardize_matrix(X_raw)

    # 3.2 Elbow method
    print("\n--- Elbow method ---")
    elbow = run_elbow(X, k_min=2, k_max=10)
    elbow.to_csv(os.path.join(OUT_DIR, "elbow_result.csv"), index=False)

    # 3.3 K-Means with k = 5 and k = 2
    k5_actual = min(K_MAIN, len(df) - 1)
    print("\n--- Train K-Means k =", k5_actual, "---")
    cluster_k5, centers_k5_scaled, _ = kmeans_numpy(X, k=k5_actual, n_init=10, seed=RANDOM_STATE)

    print("--- Train K-Means k = 2 ---")
    cluster_k2, _, _ = kmeans_numpy(X, k=2, n_init=10, seed=RANDOM_STATE)

    # 3.4 PCA 2D for plotting
    X_pca, exp_ratio = pca_2d_numpy(X)
    print("PCA explained variance:", np.round(exp_ratio, 3))

    # save cluster result
    id_cols = [c for c in ["file", "channel", "label"] if c in df.columns]
    result = df[id_cols].copy()
    result["cluster_k5"] = cluster_k5
    result["cluster_k2"] = cluster_k2
    result["pc1"] = X_pca[:, 0]
    result["pc2"] = X_pca[:, 1]
    result.to_csv(os.path.join(OUT_DIR, "cluster_result.csv"), index=False)

    # save cluster centers (back to original scale)
    centers_orig = inverse_standardize(centers_k5_scaled, mean_vec, std_safe)
    centers = pd.DataFrame(centers_orig, columns=feature_cols)
    centers.insert(0, "cluster", range(k5_actual))
    centers.to_csv(os.path.join(OUT_DIR, "cluster_centers.csv"), index=False)

    print("\nCluster size (k=" + str(k5_actual) + "):")
    print(result["cluster_k5"].value_counts().sort_index())
    print(
        "Saved -> results/elbow_result.csv, results/cluster_result.csv, results/cluster_centers.csv"
    )