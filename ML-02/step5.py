# step5.py
# Step 6: Fine-tune K-Means by changing its parameters (No sklearn required)
# Input : results/eeg_features.csv
# Output: results/tuning_result.csv
#         results/tuning_best_per_k.csv
#         results/tuning_stability.csv
#         results/cluster_result_tuned.csv
#         results/crosstab_tuned.csv

import os
import time
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)
OUT_DIR = os.path.join(BASE_DIR, "results")

RANDOM_STATE = 42
K_LIST = [2, 3, 4, 5, 6]
INIT_LIST = ["k-means++", "random"]
N_INIT_LIST = [1, 10, 20]
MAX_ITER_LIST = [10, 100, 300]
SCALER_LIST = ["standard", "minmax", "robust"]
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
    return None


def scale_matrix(X_raw, scaler_name):
    X = np.asarray(X_raw, dtype=float)
    if scaler_name == "standard":
        mean_v = np.mean(X, axis=0)
        std_v = np.std(X, axis=0, ddof=0)
        std_safe = np.where(std_v == 0, 1.0, std_v)
        return (X - mean_v) / std_safe
    if scaler_name == "minmax":
        min_v = np.min(X, axis=0)
        max_v = np.max(X, axis=0)
        span = np.where((max_v - min_v) == 0, 1.0, max_v - min_v)
        return (X - min_v) / span
    if scaler_name == "robust":
        med_v = np.median(X, axis=0)
        q75 = np.percentile(X, 75, axis=0)
        q25 = np.percentile(X, 25, axis=0)
        iqr = np.where((q75 - q25) == 0, 1.0, q75 - q25)
        return (X - med_v) / iqr
    raise ValueError("Unknown scaler: " + str(scaler_name))


def init_centers(X, k, init_method, rng):
    n_samples, n_features = X.shape
    if init_method == "k-means++":
        centers = np.empty((k, n_features), dtype=float)
        first_idx = int(rng.integers(0, n_samples))
        centers[0] = X[first_idx]
        for c_idx in range(1, k):
            diff = X[:, None, :] - centers[None, :c_idx, :]
            min_sq_dist = np.min(np.sum(diff ** 2, axis=2), axis=1)
            total_dist = float(np.sum(min_sq_dist))
            if total_dist > 0:
                probs = min_sq_dist / total_dist
            else:
                probs = np.ones(n_samples, dtype=float) / n_samples
            chosen = int(rng.choice(n_samples, p=probs))
            centers[c_idx] = X[chosen]
        return centers

    chosen_indices = rng.choice(n_samples, size=k, replace=False)
    return X[chosen_indices].copy()


def kmeans_fit_predict(X, k, init="k-means++", n_init=10, max_iter=300, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    n_samples = len(X)
    best_inertia = np.inf
    best_labels = None
    best_n_iter = 0

    for _ in range(n_init):
        centers = init_centers(X, k, init, rng)
        labels = np.zeros(n_samples, dtype=int)
        iters_run = 0

        for step in range(1, max_iter + 1):
            iters_run = step
            diff = X[:, None, :] - centers[None, :, :]
            sq_dists = np.sum(diff ** 2, axis=2)
            new_labels = np.argmin(sq_dists, axis=1)

            new_centers = np.zeros_like(centers)
            for c in range(k):
                mask = new_labels == c
                if np.any(mask):
                    new_centers[c] = np.mean(X[mask], axis=0)
                else:
                    new_centers[c] = X[int(rng.integers(0, n_samples))]

            if np.array_equal(new_labels, labels) and np.allclose(new_centers, centers):
                break
            labels = new_labels
            centers = new_centers

        inertia = float(np.sum((X - centers[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels.copy()
            best_n_iter = iters_run

    return best_labels, best_inertia, best_n_iter


def silhouette_score_np(X, labels):
    n_samples = len(X)
    uniq = np.unique(labels)
    if len(uniq) < 2 or len(uniq) >= n_samples:
        return 0.0

    diff = X[:, None, :] - X[None, :, :]
    dist_matrix = np.sqrt(np.sum(diff ** 2, axis=2))
    scores = np.zeros(n_samples, dtype=float)

    for i in range(n_samples):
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


def purity_score_np(true_label, cluster):
    if true_label is None:
        return np.nan
    table = pd.crosstab(cluster, true_label)
    if table.values.sum() == 0:
        return np.nan
    return float(table.max(axis=1).sum() / table.values.sum())


def run_one(X, label_5, label_2, k, init, n_init, max_iter, seed):
    t0 = time.time()
    cluster, inertia, n_iter = kmeans_fit_predict(
        X, k=k, init=init, n_init=n_init, max_iter=max_iter, seed=seed
    )
    elapsed = time.time() - t0

    has_labels = label_5 is not None
    metrics = {
        "inertia": inertia,
        "n_iter": n_iter,
        "time_sec": elapsed,
        "silhouette": silhouette_score_np(X, cluster),
        "ARI_5class": np.nan,
        "NMI_5class": np.nan,
        "purity_5class": purity_score_np(label_5, cluster) if has_labels else np.nan,
        "ARI_seizure": np.nan,
        "purity_seizure": purity_score_np(label_2, cluster) if has_labels else np.nan,
    }
    return metrics, cluster


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    feat_path = find_file("eeg_features.csv")
    if feat_path is None:
        raise FileNotFoundError("ไม่พบไฟล์ eeg_features.csv กรุณารัน step2.py ก่อน")

    df = pd.read_csv(feat_path)
    df = df.loc[:, ~df.columns.str.contains("^Unnamed", na=False)]
    feature_cols = [c for c in df.columns if c not in META_CANDIDATES and c != "mean"]

    numeric_df = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    valid_mask = ~numeric_df.isna().any(axis=1)
    df = df.loc[valid_mask].reset_index(drop=True)
    X_raw = numeric_df.loc[valid_mask].to_numpy(dtype=float)

    label_5 = df["label"] if "label" in df.columns else None
    label_2 = (
        df["label"].apply(lambda x: "seizure" if x == "E" else "non-seizure")
        if "label" in df.columns
        else None
    )

    valid_k_list = [k for k in K_LIST if 2 <= k < len(df)]
    X_scaled = {s: scale_matrix(X_raw, s) for s in SCALER_LIST}

    print("=== Experiment 1: Grid search ===")
    rows = []
    total = len(SCALER_LIST) * len(valid_k_list) * len(INIT_LIST) * len(N_INIT_LIST) * len(MAX_ITER_LIST)
    count = 0

    for scaler in SCALER_LIST:
        for k in valid_k_list:
            for init in INIT_LIST:
                for n_init in N_INIT_LIST:
                    for max_iter in MAX_ITER_LIST:
                        score, _ = run_one(
                            X_scaled[scaler], label_5, label_2,
                            k, init, n_init, max_iter, RANDOM_STATE
                        )
                        row = {
                            "scaler": scaler,
                            "k": k,
                            "init": init,
                            "n_init": n_init,
                            "max_iter": max_iter,
                        }
                        row.update(score)
                        rows.append(row)
                        count += 1
        print("scaler", scaler, "done (", count, "/", total, ")")

    tuning = pd.DataFrame(rows).round(4)
    tuning.to_csv(os.path.join(OUT_DIR, "tuning_result.csv"), index=False)

    sorted_tuning = tuning.sort_values(["silhouette", "n_init", "max_iter"], ascending=False)
    best_per_k = sorted_tuning.drop_duplicates(["scaler", "k"]).sort_values(["scaler", "k"]).reset_index(drop=True)
    best_per_k.to_csv(os.path.join(OUT_DIR, "tuning_best_per_k.csv"), index=False)

    print("\nBest setting for each scaler and k (by silhouette):")
    show_cols = ["scaler", "k", "init", "n_init", "max_iter", "inertia", "silhouette"]
    print(best_per_k[show_cols].to_string(index=False))

    target_k = 5 if 5 in valid_k_list else valid_k_list[-1]
    print("\n=== Experiment 2: Stability (10 seeds, standard scaler, k=" + str(target_k) + ") ===")
    stab_rows = []
    for init in INIT_LIST:
        for n_init in N_INIT_LIST:
            for seed in range(10):
                score, _ = run_one(
                    X_scaled["standard"], label_5, label_2,
                    target_k, init, n_init, 300, seed
                )
                row = {"init": init, "n_init": n_init, "seed": seed}
                row.update(score)
                stab_rows.append(row)

    stability = pd.DataFrame(stab_rows).round(4)
    stability.to_csv(os.path.join(OUT_DIR, "tuning_stability.csv"), index=False)

    summary = stability.groupby(["init", "n_init"]).agg(
        inertia_mean=("inertia", "mean"),
        inertia_std=("inertia", "std"),
        silhouette_mean=("silhouette", "mean"),
        silhouette_std=("silhouette", "std"),
    ).round(4)
    print(summary)

    tuned = best_per_k[(best_per_k["scaler"] == "standard") & (best_per_k["k"] == target_k)].iloc[0]
    print(
        "\nTuned model (standard, k=" + str(target_k) + "):",
        "init =", tuned["init"],
        ", n_init =", int(tuned["n_init"]),
        ", max_iter =", int(tuned["max_iter"]),
    )

    _, cluster = run_one(
        X_scaled["standard"], label_5, label_2,
        target_k, tuned["init"], int(tuned["n_init"]), int(tuned["max_iter"]), RANDOM_STATE
    )

    base_path = find_file("cluster_result.csv")
    id_cols = [c for c in ["file", "channel", "label"] if c in df.columns]
    result = df[id_cols].copy()

    if base_path is not None:
        base = pd.read_csv(base_path)
        for coord in ["pc1", "pc2"]:
            if coord in base.columns and len(base) == len(result):
                result[coord] = base[coord]

    result["cluster_tuned"] = cluster
    result.to_csv(os.path.join(OUT_DIR, "cluster_result_tuned.csv"), index=False)

    group_col = "label" if "label" in result.columns else "channel"
    ct = pd.crosstab(result[group_col], result["cluster_tuned"])
    ct.to_csv(os.path.join(OUT_DIR, "crosstab_tuned.csv"))
    print(ct)

    print(
        "\nSaved -> results/tuning_result.csv, tuning_best_per_k.csv, "
        "tuning_stability.csv, cluster_result_tuned.csv, crosstab_tuned.csv"
    )