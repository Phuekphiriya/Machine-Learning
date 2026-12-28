import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_DIR = os.path.join(BASE_DIR, "result_csv")
PLOT_DIR = os.path.join(BASE_DIR, "result_plot")
MODEL_DIR = os.path.join(BASE_DIR, "model")

TARGET = "Signal_Level"
RANDOM_STATE = 42

PARAM_GRID = {
    "criterion": ["gini", "entropy"],
    "max_depth": [4, 6, 8, 10, 12, 15, 20, None],
    "min_samples_split": [2, 10, 20, 50],
    "min_samples_leaf": [1, 5, 10, 20],
}
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def main():
    os.makedirs(CSV_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    train_df = pd.read_csv(os.path.join(CSV_DIR, "train_data.csv"), index_col=0)
    feature_cols = [c for c in train_df.columns if c != TARGET]
    X_train, y_train = train_df[feature_cols], train_df[TARGET].astype(int)

    grid = GridSearchCV(
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        PARAM_GRID, cv=CV, scoring="accuracy", n_jobs=-1, return_train_score=True
    )
    grid.fit(X_train, y_train)
    best_params = grid.best_params_

    cv_result = pd.DataFrame(grid.cv_results_)
    keep = [
        "params", "param_criterion", "param_max_depth",
        "param_min_samples_split", "param_min_samples_leaf",
        "mean_train_score", "mean_test_score", "std_test_score", "rank_test_score",
    ]
    cv_result[keep].sort_values("rank_test_score").to_csv(
        os.path.join(CSV_DIR, "05_grid_search_result.csv"), index=False
    )

    best_row = dict(best_params)
    best_row["best_cv_accuracy"] = round(grid.best_score_, 4)
    pd.DataFrame([best_row]).to_csv(os.path.join(CSV_DIR, "05_best_params.csv"), index=False)

    curve_rows = []
    for d in range(1, 26):
        p = dict(best_params)
        p["max_depth"] = d
        cv_scores = cross_validate(
            DecisionTreeClassifier(random_state=RANDOM_STATE, **p),
            X_train, y_train, cv=CV, scoring="accuracy", return_train_score=True
        )
        curve_rows.append({
            "max_depth": d,
            "train_accuracy": cv_scores["train_score"].mean(),
            "val_accuracy": cv_scores["test_score"].mean(),
        })
    curve = pd.DataFrame(curve_rows)
    curve.round(4).to_csv(os.path.join(CSV_DIR, "05_depth_curve.csv"), index=False)

    plt.figure(figsize=(9, 5))
    plt.plot(curve["max_depth"], curve["train_accuracy"], marker="o", label="Train")
    plt.plot(curve["max_depth"], curve["val_accuracy"], marker="o", label="Validation (5-fold)")
    plt.title("Accuracy vs max_depth")
    plt.xlabel("max_depth")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "05_depth_curve.png"), dpi=120)
    plt.close()

    best_model = DecisionTreeClassifier(random_state=RANDOM_STATE, **best_params)
    best_model.fit(X_train, y_train)
    joblib.dump(best_model, os.path.join(MODEL_DIR, "dt_best.pkl"))
    print("Step 5 done | Best params:", best_params, "| CV acc:", round(grid.best_score_, 4))


if __name__ == "__main__":
    main()