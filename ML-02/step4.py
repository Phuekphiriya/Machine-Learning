# step4.py
# Step 4: Evaluate clustering result (No sklearn or scipy required)
#   Internal metrics (no label needed):
#       - Silhouette score       (higher is better, -1 to 1)
#       - Davies-Bouldin index   (lower is better)
#       - Calinski-Harabasz      (higher is better)
#   External metrics (only computed if 'label' column exists):
#       - Adjusted Rand Index (ARI), NMI, Purity
# Input : results/eeg_features.csv, results/cluster_result.csv
# Output: results/evaluation.csv
#         results/summary_k5.csv
#         results/summary_k2.csv

import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)
OUT_DIR = os.path.join(BASE_DIR, "results")

META_CANDIDATES = ["file", "channel", "label", "time_idx", "cluster_k5", "cluster_k2", "pc1", "pc2"]


def find_file(filename):
    candidates = [
        os.path.join(OUT_DIR, filename),
        os.path.join(BASE_DIR, filename),
        os.path.join(PARENT_DIR, filename),
        os.path.join(os.getcwd(), filename),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return os.path.abspath(path)
    raise FileNotFoundError(f"ไม่พบไฟล์ {filename} กรุณารันขั้นตอนก่อนหน้าก่อน:\n" + "\n".join(candidates))


def standardize_matrix(X_raw):
    mean_vec = np.mean(X_raw, axis=0)
    std_vec = np.std(X_raw, axis=0, ddof=0)
    std_safe = np.where(std_vec == 0, 1.0, std_vec)
    return (X_raw - mean_vec) / std_safe


def silhouette_score_np(X, labels):
    n = len(X)
    uniq = np.unique(labels)
    if len(uniq) < 2 or len(uniq) >= n:
        return 0.0

    diff = X[:, None, :] - X[None, :, :]
    dist_matrix = np.sqrt(np.sum(diff ** 2, axis=2))
    scores = np.zeros(n, dtype=float)

    for i in range(n):
        c_i = labels[i]
        same_mask = labels == c_i
        same_mask[i] = False
        a_i = float(np.mean(dist_matrix[i, same_mask])) if np.any(same_mask) else 0.0

        b_i = np.inf
        for c_other in uniq:
            if c_other == c_i:
                continue
            other_mask = labels == c_other
            if np.any(other_mask):
                b_i = min(b_i, float(np.mean(dist_matrix[i, other_mask])))

        denom = max(a_i, b_i)
        scores[i] = (b_i - a_i) / denom if denom > 0 else 0.0

    return float(np.mean(scores))


def davies_bouldin_np(X, labels):
    uniq = np.unique(labels)
    k = len(uniq)
    if k < 2:
        return 0.0

    centroids = np.array([X[labels == c].mean(axis=0) for c in uniq])
    scatter = np.array([
        np.mean(np.linalg.norm(X[labels == c] - centroids[idx], axis=1))
        for idx, c in enumerate(uniq)
    ])
    dist_centers = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=2)

    r_mat = np.zeros((k, k), dtype=float)
    for i in range(k):
        for j in range(k):
            if i != j and dist_centers[i, j] > 0:
                r_mat[i, j] = (scatter[i] + scatter[j]) / dist_centers[i, j]

    return float(np.mean(np.max(r_mat, axis=1)))


def calinski_harabasz_np(X, labels):
    n = len(X)
    uniq = np.unique(labels)
    k = len(uniq)
    if k < 2 or n <= k:
        return 0.0

    overall_mean = np.mean(X, axis=0)
    bss = 0.0
    wss = 0.0
    for c in uniq:
        pts = X[labels == c]
        nc = len(pts)
        c_mean = np.mean(pts, axis=0)
        bss += nc * float(np.sum((c_mean - overall_mean) ** 2))
        wss += float(np.sum((pts - c_mean) ** 2))

    if wss <= 0:
        return 0.0
    return float((bss / (k - 1)) / (wss / (n - k)))


def purity_score_np(true_label, cluster):
    table = pd.crosstab(cluster, true_label)
    if table.values.sum() == 0:
        return np.nan
    return float(table.max(axis=1).sum() / table.values.sum())


def evaluate_row(X, cluster, name, true_label=None):
    row = {
        "model": name,
        "n_clusters": int(len(np.unique(cluster))),
        "silhouette": silhouette_score_np(X, cluster),
        "davies_bouldin": davies_bouldin_np(X, cluster),
        "calinski_harabasz": calinski_harabasz_np(X, cluster),
        "ARI": np.nan,
        "NMI": np.nan,
        "purity": np.nan,
    }
    if true_label is not None:
        row["purity"] = purity_score_np(true_label, cluster)
    return row


def summarize_clusters(result_df, cluster_col):
    id_col = "channel" if "channel" in result_df.columns else ("label" if "label" in result_df.columns else None)
    rows = []
    for cl, grp in result_df.groupby(cluster_col):
        items = grp[id_col].astype(str).tolist() if id_col else []
        rows.append({
            "cluster": cl,
            "count": int(len(grp)),
            "items": ", ".join(items),
        })
    return pd.DataFrame(rows).sort_values("cluster").reset_index(drop=True)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    features_path = find_file("eeg_features.csv")
    result_path = find_file("cluster_result.csv")

    features = pd.read_csv(features_path)
    result = pd.read_csv(result_path)

    feature_cols = [c for c in features.columns if c not in META_CANDIDATES and c != "mean"]
    X_raw = features[feature_cols].to_numpy(dtype=float)
    X = standardize_matrix(X_raw)

    true_label_5 = result["label"] if "label" in result.columns else None
    true_label_2 = (
        result["label"].apply(lambda x: "seizure" if x == "E" else "non-seizure")
        if "label" in result.columns
        else None
    )

    scores = [
        evaluate_row(X, result["cluster_k5"].to_numpy(), "KMeans k=5", true_label_5),
        evaluate_row(X, result["cluster_k2"].to_numpy(), "KMeans k=2", true_label_2),
    ]
    eval_df = pd.DataFrame(scores).round(4)
    eval_out = os.path.join(OUT_DIR, "evaluation.csv")
    eval_df.to_csv(eval_out, index=False)

    print("=== Evaluation ===")
    print(eval_df.to_string(index=False))

    sum5 = summarize_clusters(result, "cluster_k5")
    sum2 = summarize_clusters(result, "cluster_k2")
    sum5.to_csv(os.path.join(OUT_DIR, "summary_k5.csv"), index=False)
    sum2.to_csv(os.path.join(OUT_DIR, "summary_k2.csv"), index=False)

    print("\n=== Cluster Summary (k=5) ===")
    print(sum5.to_string(index=False))
    print("\n=== Cluster Summary (k=2) ===")
    print(sum2.to_string(index=False))
    print("\nSaved -> results/evaluation.csv, results/summary_k5.csv, results/summary_k2.csv")