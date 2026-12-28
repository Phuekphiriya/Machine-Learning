import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_DIR = os.path.join(BASE_DIR, "result_csv")
PLOT_DIR = os.path.join(BASE_DIR, "result_plot")


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)
    df = pd.read_csv(os.path.join(CSV_DIR, "01_data_loaded.csv"))

    corr = df.corr()
    plt.figure(figsize=(10, 8))
    plt.imshow(corr, cmap="coolwarm", aspect="auto", vmin=-1, vmax=1)
    plt.colorbar(label="Correlation")
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=90, fontsize=7)
    plt.yticks(range(len(corr.index)), corr.index, fontsize=7)
    plt.title("EEG Channel Correlation Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "02_correlation.png"), dpi=120)
    plt.close()
    print("Step 2 done | saved 02_correlation.png")


if __name__ == "__main__":
    main()