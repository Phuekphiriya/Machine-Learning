## =============================================================
## load_data.py
## Step 1 : Load the raw data from the .txt file in data_ folder
## Dataset : Individual Household Electric Power Consumption (UCI)
## Can run alone : python load_data.py
## =============================================================

import os
import pandas as pd

## ----- folder settings -----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data_")
CSV_DIR = os.path.join(BASE_DIR, "result_csv")
DATA_FILE = os.path.join(DATA_DIR, "household_power_consumption.txt")


def load_data(file_path=DATA_FILE):
    ## read the txt file, columns are separated by ";"
    ## missing values in this file are written as "?"
    print("Loading data from :", file_path)
    df = pd.read_csv(file_path, sep=";", na_values="?", low_memory=False)

    ## join Date + Time into one datetime column
    df["Datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"],
                                    format="%d/%m/%Y %H:%M:%S")
    df = df.drop(columns=["Date", "Time"])
    df = df.set_index("Datetime")

    print("Data shape :", df.shape)
    return df


def data_summary(df):
    ## make a simple summary table for each column
    summary = pd.DataFrame()
    summary["dtype"] = df.dtypes.astype(str)
    summary["count"] = df.count()
    summary["missing"] = df.isna().sum()
    summary["missing_%"] = (df.isna().mean() * 100).round(3)
    summary["mean"] = df.mean().round(4)
    summary["std"] = df.std().round(4)
    summary["min"] = df.min()
    summary["max"] = df.max()
    return summary


def main():
    os.makedirs(CSV_DIR, exist_ok=True)

    df = load_data()

    print("\n--- First 5 rows ---")
    print(df.head())

    print("\n--- Time range ---")
    print("Start :", df.index.min())
    print("End   :", df.index.max())

    summary = data_summary(df)
    print("\n--- Data summary ---")
    print(summary)

    ## save the result
    summary.to_csv(os.path.join(CSV_DIR, "01_data_summary.csv"))
    df.head(20).to_csv(os.path.join(CSV_DIR, "01_data_head.csv"))
    print("\nSaved summary to result_csv/01_data_summary.csv")


if __name__ == "__main__":
    main()
