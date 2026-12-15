# plot_result.py
# Step 6: Read available .csv results from results/ and plot figures into figures/
# Input : results/*.csv
# Output: figures/*.png

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(BASE_DIR, "figures")
FS = 128.0

COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown", "tab:pink"]


def resolve_path(filename):
    candidates = [
        os.path.join(OUT_DIR, filename),
        os.path.join(BASE_DIR, filename),
        os.path.join(os.getcwd(), filename),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return os.path.abspath(p)
    return None


def plot_raw_signal():
    raw_path = resolve_path("eeg_raw.csv")
    if raw_path is None:
        print("Skip 1_raw_signal.png: eeg_raw.csv not found")
        return

    raw = pd.read_csv(raw_path)
    raw = raw.loc[:, ~raw.columns.str.contains("^Unnamed", na=False)]
    signal_cols = [c for c in raw.columns if c.startswith("x") and c[1:].isdigit()]

    if len(signal_cols) > 0:
        time_arr = np.arange(len(signal_cols)) / FS
        group_col = "label" if "label" in raw.columns else ("channel" if "channel" in raw.columns else None)
        groups = sorted(raw[group_col].unique())[:5] if group_col else list(range(min(5, len(raw))))

        fig, axes = plt.subplots(len(groups), 1, figsize=(12, 2.2 * len(groups)), sharex=True)
        if len(groups) == 1:
            axes = [axes]

        for i, g in enumerate(groups):
            row = raw[raw[group_col] == g].iloc[0] if group_col else raw.iloc[g]
            sig = row[signal_cols].to_numpy(dtype=float)
            title_txt = f"{group_col}: {g}" if group_col else f"Row {g}"
            axes[i].plot(time_arr, sig, color=COLORS[i % len(COLORS)], linewidth=0.6)
            axes[i].set_title(title_txt, fontsize=10)
            axes[i].set_ylabel("uV")

        axes[-1].set_xlabel("Time (s)")
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "1_raw_signal.png"), dpi=150)
        plt.close()
        print("Saved -> figures/1_raw_signal.png")
        return

    ch_cols = [c for c in raw.columns if c not in ["file", "time_idx", "label", "channel"]]
    sample_chs = ch_cols[:5]
    time_arr = (
        raw["time_idx"].to_numpy(dtype=float) / FS
        if "time_idx" in raw.columns
        else np.arange(len(raw)) / FS
    )

    fig, axes = plt.subplots(len(sample_chs), 1, figsize=(12, 9), sharex=True)
    for i, ch in enumerate(sample_chs):
        sig = raw[ch].to_numpy(dtype=float)
        axes[i].plot(time_arr, sig, color=COLORS[i % len(COLORS)], linewidth=0.6)
        axes[i].set_title(f"Channel: {ch}", fontsize=10)
        axes[i].set_ylabel("uV")

    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "1_raw_signal.png"), dpi=150)
    plt.close()
    print("Saved -> figures/1_raw_signal.png")


def plot_feature_boxplot():
    feat_path = resolve_path("eeg_features.csv")
    if feat_path is None:
        print("Skip 2_feature_boxplot.png: eeg_features.csv not found")
        return

    feat = pd.read_csv(feat_path)
    candidate_cols = ["std", "line_length", "zero_cross", "log_delta", "log_alpha", "log_beta"]
    show = [c for c in candidate_cols if c in feat.columns]
    if not show:
        return

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    for i, col in enumerate(show):
        vals = feat[col].dropna().to_numpy(dtype=float)
        axes[i].boxplot([vals], tick_labels=[col])
        axes[i].set_title(col)
        axes[i].set_ylabel("Value")

    for j in range(len(show), len(axes)):
        axes[j].axis("off")

    plt.suptitle("Feature distribution across EEG channels")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "2_feature_boxplot.png"), dpi=150)
    plt.close()
    print("Saved -> figures/2_feature_boxplot.png")


def plot_elbow():
    elbow_path = resolve_path("elbow_result.csv")
    if elbow_path is None:
        print("Skip 3_elbow.png: elbow_result.csv not found")
        return

    elbow = pd.read_csv(elbow_path)
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(elbow["k"], elbow["inertia"], "o-", color="tab:blue", label="Inertia (WCSS)")
    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("Inertia (WCSS)", color="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(elbow["k"], elbow["silhouette"], "s--", color="tab:red", label="Silhouette")
    ax2.set_ylabel("Silhouette score", color="tab:red")

    plt.title("Elbow method and Silhouette score")
    fig.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "3_elbow.png"), dpi=150)
    plt.close()
    print("Saved -> figures/3_elbow.png")


def plot_cluster_pca():
    res_path = resolve_path("cluster_result.csv")
    if res_path is None:
        print("Skip PCA plots: cluster_result.csv not found")
        return

    res = pd.read_csv(res_path)
    if "pc1" not in res.columns or "pc2" not in res.columns:
        return

    id_col = "channel" if "channel" in res.columns else ("label" if "label" in res.columns else None)

    if "cluster_k5" in res.columns:
        fig, ax = plt.subplots(figsize=(9, 6.5))
        for idx_c, c in enumerate(sorted(res["cluster_k5"].unique())):
            sub = res[res["cluster_k5"] == c]
            ax.scatter(
                sub["pc1"], sub["pc2"],
                s=45, color=COLORS[idx_c % len(COLORS)],
                label=f"Cluster {c} (n={len(sub)})"
            )
            if id_col:
                for _, r in sub.iterrows():
                    ax.annotate(
                        str(r[id_col]),
                        (r["pc1"], r["pc2"]),
                        fontsize=7.5,
                        xytext=(3, 2),
                        textcoords="offset points",
                    )
        ax.set_title("K-Means PCA 2D (k=5)")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "4_cluster_pca_k5.png"), dpi=150)
        plt.close()
        print("Saved -> figures/4_cluster_pca_k5.png")

    if "cluster_k2" in res.columns:
        fig, ax = plt.subplots(figsize=(8.5, 6))
        for idx_c, c in enumerate(sorted(res["cluster_k2"].unique())):
            sub = res[res["cluster_k2"] == c]
            ax.scatter(
                sub["pc1"], sub["pc2"],
                s=45, color=COLORS[idx_c % len(COLORS)],
                label=f"Cluster {c} (n={len(sub)})"
            )
            if id_col:
                for _, r in sub.iterrows():
                    ax.annotate(
                        str(r[id_col]),
                        (r["pc1"], r["pc2"]),
                        fontsize=7.5,
                        xytext=(3, 2),
                        textcoords="offset points",
                    )
        ax.set_title("K-Means PCA 2D (k=2)")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(FIG_DIR, "5_cluster_pca_k2.png"), dpi=150)
        plt.close()
        print("Saved -> figures/5_cluster_pca_k2.png")


def plot_evaluation():
    ev_path = resolve_path("evaluation.csv")
    if ev_path is None:
        print("Skip 8_evaluation.png: evaluation.csv not found")
        return

    ev = pd.read_csv(ev_path)
    metrics = [c for c in ["silhouette", "ARI", "NMI", "purity"] if c in ev.columns and ev[c].notna().any()]
    if not metrics:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    width = 0.35
    x = np.arange(len(metrics))
    for i in range(len(ev)):
        values = ev.loc[i, metrics].to_numpy(dtype=float)
        pos = x + i * width
        bars = ax.bar(pos, values, width, label=str(ev.loc[i, "model"]))
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)

    ax.set_xticks(x + width / 2)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Clustering evaluation")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "8_evaluation.png"), dpi=150)
    plt.close()
    print("Saved -> figures/8_evaluation.png")


def plot_tuning_scaler_k():
    best_path = resolve_path("tuning_best_per_k.csv")
    if best_path is None:
        return

    best = pd.read_csv(best_path)
    if "silhouette" not in best.columns or "scaler" not in best.columns:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    for j, scaler in enumerate(["standard", "minmax", "robust"]):
        sub = best[best["scaler"] == scaler].sort_values("k")
        if len(sub) > 0:
            ax.plot(sub["k"], sub["silhouette"], "o-", color=COLORS[j], label=scaler)
    ax.set_title("Tuning: Silhouette score by scaler and k")
    ax.set_xlabel("k")
    ax.set_xticks(sorted(best["k"].unique()))
    ax.set_ylabel("Silhouette score")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "9_tuning_scaler_k.png"), dpi=150)
    plt.close()
    print("Saved -> figures/9_tuning_scaler_k.png")


def plot_tuning_params():
    tune_path = resolve_path("tuning_result.csv")
    if tune_path is None:
        return

    t = pd.read_csv(tune_path)
    t = t[(t["scaler"] == "standard") & (t["k"] == 5)]
    if len(t) == 0:
        return

    params = [p for p in ["init", "n_init", "max_iter"] if p in t.columns]
    fig, axes = plt.subplots(2, len(params), figsize=(5 * len(params), 7))
    if len(params) == 1:
        axes = axes.reshape(2, 1)

    for i, p in enumerate(params):
        mean_score = t.groupby(p)[["inertia", "silhouette"]].mean()
        names = [str(v) for v in mean_score.index]

        axes[0, i].bar(names, mean_score["inertia"], color="tab:blue")
        axes[0, i].set_ylim(mean_score["inertia"].min() * 0.97, mean_score["inertia"].max() * 1.01)
        axes[0, i].set_title(f"{p} -> inertia")

        axes[1, i].bar(names, mean_score["silhouette"], color="tab:red")
        axes[1, i].set_ylim(mean_score["silhouette"].min() * 0.97, mean_score["silhouette"].max() * 1.01)
        axes[1, i].set_title(f"{p} -> silhouette")

    plt.suptitle("Tuning parameter average effect (standard scaler, k=5)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "10_tuning_params.png"), dpi=150)
    plt.close()
    print("Saved -> figures/10_tuning_params.png")


def plot_tuning_stability():
    st_path = resolve_path("tuning_stability.csv")
    if st_path is None:
        return

    st = pd.read_csv(st_path)
    groups = []
    names = []
    for init in ["k-means++", "random"]:
        for n_init in [1, 10, 20]:
            sub = st[(st["init"] == init) & (st["n_init"] == n_init)]
            if len(sub) > 0:
                groups.append(sub)
                names.append(f"{init}\nn_init={n_init}")

    if not groups:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].boxplot([g["inertia"].to_numpy() for g in groups], tick_labels=names)
    axes[0].set_title("Inertia over 10 random seeds")
    axes[1].boxplot([g["silhouette"].to_numpy() for g in groups], tick_labels=names)
    axes[1].set_title("Silhouette over 10 random seeds")
    plt.suptitle("Tuning stability (standard scaler, k=5)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "11_tuning_stability.png"), dpi=150)
    plt.close()
    print("Saved -> figures/11_tuning_stability.png")


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)

    plot_raw_signal()
    plot_feature_boxplot()
    plot_elbow()
    plot_cluster_pca()
    plot_evaluation()

    if resolve_path("tuning_result.csv") is not None:
        plot_tuning_scaler_k()
        plot_tuning_params()
        plot_tuning_stability()

    print("Done -> figures/")