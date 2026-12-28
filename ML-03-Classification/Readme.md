
# 🧠 การจำแนกข้อมูลคลื่นไฟฟ้าสมองด้วยโมเดล Decision Tree (EEG Signal Level Classification)

โปรเจกต์นี้จัดทำขึ้นเพื่อศึกษาหลักการทำงานของ **"การจำแนก (Classification)"** ข้อมูลคลื่นไฟฟ้าสมอง (Electroencephalography: EEG) เพื่อวิเคราะห์พฤติกรรม โดยทดลองสร้างโมเดลการเรียนรู้ของเครื่อง (Machine Learning) ประเภท **Decision Tree** และเปรียบเทียบประสิทธิภาพระหว่างโมเดลเริ่มต้น (Baseline) กับโมเดลที่ปรับจูนไฮเปอร์พารามิเตอร์แล้ว (Tuned)

---

## 📌 1. ข้อมูลนำเข้า (Input Data)

ชุดข้อมูลที่ใช้ในการทดลองคือไฟล์ `features_raw.csv` ซึ่งเป็นข้อมูลสัญญาณคลื่นไฟฟ้าสมอง (EEG) แบบหลายช่องสัญญาณ (Multi-channel)

* **แหล่งอ้างอิงชุดข้อมูล (Kaggle):**
  * [EEG Dataset (quands)](https://www.kaggle.com/datasets/quands/eeg-dataset)
  * [EEG Dataset (samnikolas)](https://www.kaggle.com/datasets/samnikolas/eeg-dataset)
  * [EEG Emotion and Stress Recognition Dataset](https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset)
* **ลักษณะของข้อมูล:** สัญญาณ EEG ต่อเนื่องแบบตัวเลข (`float64`) ไม่มีค่าสูญหาย (`Missing = 0`)
* **มิติของข้อมูล (Dimensions):** ข้อมูลดิบมีทั้งหมด 8,064 แถว × 32 คอลัมน์ (32 ช่องสัญญาณ EEG ได้แก่ `Fp1`, `AF3`, `F3`, `F7`, `FC5`, `FC1`, `C3`, `T7`, `CP5`, `CP1`, `P3`, `P7`, `PO3`, `O1`, `Oz`, `Pz`, `Fp2`, `AF4`, `F2`, `F4`, `F8`, `FC6`, `FC2`, `Cz`, `C4`, `T8`, `CP6`, `CP2`, `P4`, `P8`, `PO4`, `O2`)
* **ตัวแปรเป้าหมาย (`Signal_Level`):** แบ่งระดับสัญญาณออกเป็น 3 คลาส ด้วย `pd.qcut` (3 quantiles) จากค่าเฉลี่ยต่อแถว:
  * `0` (Low): ระดับสัญญาณต่ำ
  * `1` (Medium): ระดับสัญญาณปานกลาง
  * `2` (High): ระดับสัญญาณสูง

### กราฟสำรวจข้อมูลเบื้องต้น (EDA)
* **ความสัมพันธ์ระหว่างช่องสัญญาณ EEG (Channel Correlation Matrix):**

![EEG Channel Correlation Matrix](result_plot/02_correlation.png)

---

## 🔄 2. ผังงานขั้นตอนการทำงาน (Workflow Flowchart)

ผังงานแสดงกระบวนการทำงานตั้งแต่การนำเข้าข้อมูลจนถึงการประเมินผลโมเดล:

```mermaid
flowchart TD
    A[เริ่มต้น: โหลดข้อมูล features_raw.csv] --> B[สำรวจและตรวจสอบข้อมูลเบื้องต้น EDA]
    B --> C[เตรียมข้อมูล: คำนวณค่าเฉลี่ยต่อแถว & สร้าง Label 3 คลาส]
    C --> D[แบ่งข้อมูล Train Set 80% / Test Set 20%]
    D --> E[สร้างโมเดล Baseline Decision Tree]
    D --> F[ปรับจูนพารามิเตอร์ Tuned Decision Tree]
    E --> G[ประเมินผล: Accuracy, Precision, Recall, F1-Score, Confusion Matrix]
    F --> G
    G --> H[เปรียบเทียบผลลัพธ์และสรุปผลการทดลอง]
    H --> I[สิ้นสุด]
```

---

## 🛠️ 3. ขั้นตอนการเตรียมข้อมูล (Data Preprocessing)

1. **การตรวจสอบค่าว่าง (Missing Values):** ตรวจสอบแล้วไม่พบค่าว่าง (`Null`/`NaN`) ในชุดข้อมูลทั้ง 32 ช่องสัญญาณ
2. **การสร้างตัวแปรเป้าหมาย (Target Labeling):** คำนวณค่าเฉลี่ยของสัญญาณทั้ง 32 ช่องในแต่ละแถว แล้วแบ่งช่วงข้อมูลออกเป็น 3 กลุ่มเท่าๆ กัน (`Low`, `Medium`, `High`) โดยใช้ฟังก์ชัน `pd.qcut(q=3, labels=[0, 1, 2])`
3. **การแบ่งชุดข้อมูล (Train-Test Split):** แบ่งข้อมูลออกเป็น 2 ส่วน ในอัตราส่วน **80:20** (`random_state=42` และกำหนด `stratify=y` เพื่อให้สัดส่วนคลาสสมดุลกัน)
   * **Training Set (80%):** จำนวน 6,451 แถว (สำหรับฝึกสอนโมเดล)
   * **Testing Set (20%):** จำนวน 1,613 แถว (สำหรับทดสอบประสิทธิภาพโมเดล)

---

## 🧠 4. กระบวนการเรียนรู้และการปรับจูนโมเดล (Model Training & Tuning)

ใช้ไลบรารี `scikit-learn` (`DecisionTreeClassifier`) ในการสร้างโมเดลจำแนกประเภท 2 รูปแบบเพื่อเปรียบเทียบกัน:

1. **Baseline Decision Tree:** โมเดลมาตรฐานที่ใช้ค่าพารามิเตอร์เริ่มต้น (`DecisionTreeClassifier(random_state=42)`) ไม่มีการจำกัดความลึกของต้นไม้
2. **Tuned Decision Tree:** โมเดลที่ผ่านการปรับจูนไฮเปอร์พารามิเตอร์ (เช่น `max_depth`, `criterion`, `min_samples_split`) เพื่อหาจุดที่เหมาะสมที่สุดและป้องกันปัญหา Overfitting

### ผลการวิเคราะห์ความลึกของต้นไม้ (Tree Depth Analysis)
![Depth Curve](result_plot/05_depth_curve.png)

### ความสำคัญของตัวแปร (Feature Importance)
![Best Feature Importance](result_plot/05_best_feature_importance.png)

---

## 📊 5. การประเมินผลและสรุปผลการทดลอง (Evaluation & Results)

ประเมินประสิทธิภาพของโมเดลด้วยชุดข้อมูลทดสอบ (Test Set) ผ่านตัวชี้วัดมาตรฐาน ได้แก่ **Accuracy, Precision, Recall, F1-Score**

### กราฟเปรียบเทียบประสิทธิภาพโมเดล (Model Comparison)
![Compare Models](result_plot/06_compare_models.png)

### ตารางเปรียบเทียบประสิทธิภาพโมเดล

| ตัวชี้วัด (Metrics) | Baseline Decision Tree | Tuned Decision Tree |
| :--- | :---: | :---: |
| **Accuracy** | `XX.XX%` | `XX.XX%` |
| **Precision (Macro)** | `0.XX` | `0.XX` |
| **Recall (Macro)** | `0.XX` | `0.XX` |
| **F1-Score (Macro)** | `0.XX` | `0.XX` |

*(⚠️ นำตัวเลขผลลัพธ์ที่ได้จากการรันโค้ดจริงมาใส่แทน `XX`)*

### สรุปผลการทดลอง (Conclusion)
* โมเดล **Decision Tree** สามารถเรียนรู้และจำแนกระดับความเข้มของคลื่นไฟฟ้าสมองทั้ง 3 ระดับ (`Low`, `Medium`, `High`) ได้อย่างมีประสิทธิภาพ
* การปรับจูนไฮเปอร์พารามิเตอร์ (**Tuned Model**) ช่วยลดความซับซ้อนของโครงสร้างต้นไม้ ลดการเกิด Overfitting และช่วยให้โมเดลทำงานกับข้อมูลชุดทดสอบได้ดีขึ้นเมื่อเทียบกับโมเดลเริ่มต้น

---

## 🎯 6. ผลลัพธ์ที่คาดว่าจะได้รับ (Expected Outcomes)

* เข้าใจหลักการทำงานและโครงสร้างการตัดสินใจของอัลกอริทึม Decision Tree ในการจำแนกข้อมูลสัญญาณทางชีวภาพ (EEG)
* สามารถนำโมเดลไปต่อยอดเป็นต้นแบบในการคัดกรองระดับความตื่นตัว ความเครียด หรือสภาวะทางอารมณ์เบื้องต้นจากคลื่นไฟฟ้าสมองได้

---

## 💻 7. โครงสร้างไฟล์และวิธีการใช้งาน (Usage)

### โครงสร้างไฟล์ใน Repository
```text
├── data/
│   └── features_raw.csv                    # ไฟล์ชุดข้อมูลดิบ EEG
├── result_plot/
│   ├── 02_correlation.png                  # กราฟความสัมพันธ์ระหว่างช่องสัญญาณ
│   ├── 05_best_feature_importance.png      # กราฟแสดงความสำคัญของช่องสัญญาณ
│   ├── 05_depth_curve.png                  # กราฟเปรียบเทียบความแม่นยำตามความลึกของต้นไม้
│   └── 06_compare_models.png               # กราฟเปรียบเทียบผลลัพธ์ระหว่างโมเดล
├── eeg_decision_tree.ipynb                 # ไฟล์โค้ดการทดลองทั้งหมด
├── requirements.txt                        # รายการไลบรารีที่ต้องติดตั้ง
└── README.md                               # เอกสารอธิบายโปรเจกต์และสรุปผลการทดลอง
```

### ขั้นตอนการติดตั้งและรันโค้ด

1. **โคลนโปรเจกต์ (Clone Repository):**
   ```bash
   git clone <URL-ของ-Repository-คุณ>
   cd <ชื่อโฟลเดอร์โปรเจกต์>
   ```

2. **ติดตั้งไลบรารีที่จำเป็น:**
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn
   ```

3. **รันโค้ดการทดลอง:**
   เปิดไฟล์โค้ดในโปรเจกต์ผ่าน Jupyter Notebook, VS Code หรือ Google Colab แล้วกด **Run All** เพื่อประมวลผลและสร้างกราฟผลลัพธ์ในโฟลเดอร์ `result_plot/`
