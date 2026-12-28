import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, classification_report
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_DIR = os.path.join(BASE_DIR, "result_csv")
PLOT_DIR = os.path.join(BASE_DIR, "result_plot")
MODEL_DIR = os.path.join(BASE_DIR, "model")

CLASS_NAMES = ["Low", "Medium", "High"]
TARGET = "Signal_Level"


def eval_model(model, X_test, y_test, name):
    y_pred = model.predict(X_test)
    print(f"\n===== {name} =====")
    print(classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=4, zero_division=0))

    report = classification_report(
        y_test, y_pred, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    pd.DataFrame(report).T.round(4).to_csv(os.path.join(CSV_DIR, f"06_report_{name}.csv"))
    pd.DataFrame({"actual": y_test.values, "predict": y_pred}, index=y_test.index).to_csv(
        os.path.join(CSV_DIR, f"06_prediction_{name}.csv")
    )

    return {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "depth": model.get_depth(),
        "n_leaves": model.get_n_leaves(),
    }


def main():
    os.makedirs(CSV_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)

    test_df = pd.read_csv(os.path.join(CSV_DIR, "test_data.csv"), index_col=0)
    feature_cols = [c for c in test_df.columns if c != TARGET]
    X_test, y_test = test_df[feature_cols], test_df[TARGET].astype(int)

    base_model = joblib.load(os.path.join(MODEL_DIR, "dt_base.pkl"))
    best_model = joblib.load(os.path.join(MODEL_DIR, "dt_best.pkl"))

    imp = pd.Series(best_model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    imp.to_csv(os.path.join(CSV_DIR, "05_best_feature_importance.csv"), header=["importance"])
    top_imp = imp.head(15).sort_values(ascending=True)
    plt.figure(figsize=(9, 6))
    plt.barh(top_imp.index, top_imp.values, color="teal")
    plt.title("Feature importance (tuned tree - top 15)")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "05_best_feature_importance.png"), dpi=120)
    plt.close()

    compare = pd.DataFrame([
        eval_model(base_model, X_test, y_test, "baseline"),
        eval_model(best_model, X_test, y_test, "tuned"),
    ]).round(4)
    compare.to_csv(os.path.join(CSV_DIR, "06_compare_models.csv"), index=False)

    metrics = ["accuracy", "precision", "recall", "f1"]
    ax = compare.set_index("model")[metrics].T.plot(
        kind="bar", figsize=(8, 5), color=["gray", "seagreen"]
    )
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", fontsize=8)
    plt.title("Baseline vs Tuned Decision Tree (test set)")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "06_compare_models.png"), dpi=120)
    plt.close()

    print("\n--- Compare models ---")
    print(compare.to_string(index=False))


if __name__ == "__main__":
    main()