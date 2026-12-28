import os
import joblib
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_DIR = os.path.join(BASE_DIR, "result_csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")

TARGET = "Signal_Level"
RANDOM_STATE = 42


def main():
    os.makedirs(CSV_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    train_df = pd.read_csv(os.path.join(CSV_DIR, "train_data.csv"), index_col=0)
    test_df = pd.read_csv(os.path.join(CSV_DIR, "test_data.csv"), index_col=0)
    feature_cols = [c for c in train_df.columns if c != TARGET]

    X_train, y_train = train_df[feature_cols], train_df[TARGET].astype(int)
    X_test, y_test = test_df[feature_cols], test_df[TARGET].astype(int)

    model = DecisionTreeClassifier(random_state=RANDOM_STATE)
    model.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_pred = model.predict(X_test)
    test_acc = accuracy_score(y_test, test_pred)
    test_f1 = f1_score(y_test, test_pred, average="macro", zero_division=0)

    pd.DataFrame([{
        "model": "baseline",
        "depth": model.get_depth(),
        "n_leaves": model.get_n_leaves(),
        "train_accuracy": round(train_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "test_f1": round(test_f1, 4),
    }]).to_csv(os.path.join(CSV_DIR, "04_baseline_result.csv"), index=False)

    joblib.dump(model, os.path.join(MODEL_DIR, "dt_base.pkl"))
    print(f"Step 4 done | Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f} | Test F1: {test_f1:.4f}")


if __name__ == "__main__":
    main()