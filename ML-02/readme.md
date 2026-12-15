# Multi-Channel EEG Clustering Pipeline

โปรเจกต์สำหรับโหลดสัญญาณ EEG แบบหลายช่องสัญญาณ สกัดคุณลักษณะ (Feature Extraction) จัดกลุ่มข้อมูลด้วยอัลกอริทึม **K-Means** ประเมินผล จูนพารามิเตอร์ และสร้างกราฟแสดงผล โดยเขียน K-Means, PCA (ผ่าน SVD), การประเมินผล และ FFT filter/PSD ด้วย `numpy` และ `pandas` โดยไม่ต้องพึ่งพา `scipy` หรือ `scikit-learn`[cite: 1, 2, 3, 4, 5, 6]

---

## โครงสร้างไฟล์และขั้นตอนการทำงาน

* `step1.py` — ค้นหาและโหลดข้อมูลดิบจาก `features_raw.csv` (รองรับ 32 ช่องสัญญาณ EEG: `Fp1`, `AF3`, `F3`, `F7`, `FC5`, `FC1`, `C3`, `T7`, `CP5`, `CP1`, `P3`, `P7`, `PO3`, `O1`, `Oz`, `Pz`, `Fp2`, `AF4`, `Fz`, `F4`, `F8`, `FC6`, `FC2`, `Cz`, `C4`, `T8`, `CP6`, `CP2`, `P4`, `P8`, `PO4`, `O2`) ลบคอลัมน์ `Unnamed*` และบันทึกเป็น `results/eeg_raw.csv`[cite: 1]
* `step2.py` — กรองสัญญาณความถี่สูงด้วย Low-pass filter (`FS = 128.0 Hz`, `CUTOFF = 40.0 Hz`) ผ่าน FFT และสกัดฟีเจอร์ทั้ง Time Domain (`mean`, `std`, `min`, `max`, `range`, `skewness`, `kurtosis`, `line_length`, `zero_cross`) และ Frequency Domain (`delta` 0.5–4 Hz, `theta` 4–8 Hz, `alpha` 8–13 Hz, `beta` 13–30 Hz, `gamma` 30–40 Hz ทั้งแบบ `log_` และ `rel_`) บันทึกเป็น `results/eeg_features.csv`[cite: 2]
* `step3.py` — ทำ Standardization (`mean = 0, std = 1`, ตัดฟีเจอร์ `mean` ออก) ทดสอบ Elbow method และ Silhouette score สำหรับ `k = 2..10` เทรน K-Means ที่ `k = 5` และ `k = 2` (`RANDOM_STATE = 42`, `n_init = 10`) ลดมิติเหลือ 2D ด้วย PCA (SVD) เพื่อพล็อตกราฟ และบันทึกผลลัพธ์ลงโฟลเดอร์ `results/`[cite: 3]
* `step4.py` — ประเมินผลการจัดกลุ่ม (`k = 5` และ `k = 2`) ด้วย Silhouette score, Davies-Bouldin index, Calinski-Harabasz index รวมถึง Purity (กรณีมีคอลัมน์ `label`) พร้อมสรุปสมาชิกในแต่ละคลัสเตอร์[cite: 4]
* `step5.py` — จูนพารามิเตอร์ K-Means แบบ Grid Search (`k` ใน `[2, 3, 4, 5, 6]`, `init` ใน `["k-means++", "random"]`, `n_init` ใน `[1, 10, 20]`, `max_iter` ใน `[10, 100, 300]`, และ scaler แบบ `standard`, `minmax`, `robust`) ทดสอบความเสถียรข้าม 10 seeds และสร้างตาราง crosstab[cite: 5]
* `step6.py` (`plot_result.py`) — อ่านไฟล์ผลลัพธ์ `.csv` ใน `results/` เพื่อสร้างกราฟ `.png` เก็บไว้ในโฟลเดอร์ `figures/`[cite: 6]

---

## วิธีใช้งาน

### 1. เตรียมข้อมูลและไลบรารี
วางไฟล์ `features_raw.csv` ไว้ในโฟลเดอร์เดียวกับสคริปต์ โฟลเดอร์แม่ หรือ Current Working Directory[cite: 1] และติดตั้งแพ็กเกจที่จำเป็น:

```bash
pip install numpy pandas matplotlib
```

### 2. รัน Pipeline ตามลำดับ

```bash
python step1.py
python step2.py
python step3.py
python step4.py
python step5.py
python step6.py
```

---

## ไฟล์ผลลัพธ์ที่สร้างขึ้น

### ในโฟลเดอร์ `results/`
* `eeg_raw.csv` — สัญญาณ EEG ดิบที่จัดรูปแบบแล้ว[cite: 1]
* `eeg_features.csv` — ตารางคุณลักษณะที่สกัดได้จากแต่ละแชนเนล/เซกเมนต์[cite: 2]
* `elbow_result.csv` — ค่า Inertia และ Silhouette score สำหรับแต่ละค่า `k`[cite: 3]
* `cluster_result.csv` — ผลการจัดกลุ่ม (`cluster_k5`, `cluster_k2`) พร้อมพิกัด `pc1`, `pc2`[cite: 3]
* `cluster_centers.csv` — จุดศูนย์กลางคลัสเตอร์ (`k = 5`) ที่แปลงกลับเป็นสเกลเดิมแล้ว[cite: 3]
* `evaluation.csv`, `summary_k5.csv`, `summary_k2.csv` — ตารางเมตริกการประเมินผลและสรุปสมาชิกแต่ละกลุ่ม[cite: 4]
* `tuning_result.csv`, `tuning_best_per_k.csv`, `tuning_stability.csv`, `cluster_result_tuned.csv`, `crosstab_tuned.csv` — ผลลัพธ์จากการจูนพารามิเตอร์และทดสอบความเสถียร[cite: 5]

### ในโฟลเดอร์ `figures/`
* `1_raw_signal.png` — กราฟสัญญาณดิบตัวอย่าง[cite: 6]
* `2_feature_boxplot.png` — Boxplot การกระจายตัวของฟีเจอร์ (`std`, `line_length`, `zero_cross`, `log_delta`, `log_alpha`, `log_beta`)[cite: 6]
* `3_elbow.png` — กราฟ Elbow method (Inertia) และ Silhouette score[cite: 6]
* `4_cluster_pca_k5.png` และ `5_cluster_pca_k2.png` — การกระจายตัวของคลัสเตอร์บนระนาบ PCA 2D[cite: 6]
* `8_evaluation.png` — เปรียบเทียบคะแนนการประเมินผล[cite: 6]
* `9_tuning_scaler_k.png`, `10_tuning_params.png`, `11_tuning_stability.png` — กราฟผลจากการจูนพารามิเตอร์และความเสถียร[cite: 6]

---

## การตั้งค่าสำคัญที่ปรับแก้ได้ในโค้ด
* `FS` และ `CUTOFF` ใน `step2.py` (และ `FS` ใน `step6.py`): ค่าเริ่มต้นคือ Sampling Rate `128.0 Hz` และ Low-pass Cutoff `40.0 Hz` (สามารถปรับ `FS` เช่น `173.61` ตามชุดข้อมูลที่ใช้)[cite: 2, 6]
* `K_MAIN` และ `RANDOM_STATE` ใน `step3.py`: ค่าเริ่มต้น `K_MAIN = 5` และ `RANDOM_STATE = 42`[cite: 3]
* `K_LIST`, `INIT_LIST`, `N_INIT_LIST`, `MAX_ITER_LIST`, `SCALER_LIST` ใน `step5.py`: รายการพารามิเตอร์สำหรับ Grid Search[cite: 5]
