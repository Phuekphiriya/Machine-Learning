# EEG Data Clustering with K-Means (Work 2 - Question 1)

## Overview
การจัดกลุ่มข้อมูลสัญญาณไฟฟ้าสมอง (Electroencephalography: EEG) จากชุดข้อมูล `features_raw.csv` (32 แชนเนล) ด้วยอัลกอริทึม **K-Means Clustering** เพื่อศึกษาการแบ่งกลุ่มรูปแบบสัญญาณและประเมินคุณภาพการจัดกลุ่ม

## Dataset
- Input file: `features_raw.csv` (8,064 rows, 33 raw columns -> 32 numeric EEG feature columns after removing `Unnamed: 32`, 0 missing values)

## Workflow Flowchart
![EEG Clustering Workflow](flowchart.png)

## Steps
1. Load dataset and remove extra/missing column (`Unnamed: 32`).
2. Standardize features using `StandardScaler`.
3. Evaluate candidate cluster counts (`k = 2` to `8`) using the Elbow Method (`elbow.png`).
4. Fit K-Means with `k = 3` and compute the Silhouette Score.
5. Project 32 dimensions into 2D using `PCA` and plot cluster distribution (`clusters_pca.png`).

## How to Run
```bash
pip install pandas numpy scikit-learn matplotlib
python main.py
python make_flowchart.py