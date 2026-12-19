# ML-02-Clustering

**Machine Learning 04-624-201 · ใบงานที่ 2 (Clustering) · ข้อ 1: EEG**

EEG Clustering เป็นโปรเจกต์ Python ที่ใช้ K-Means จัดกลุ่มสัญญาณ EEG 32 ช่อง ตามลักษณะการทำงานของสมอง โดยไม่ใช้ label ประกอบด้วยการโหลดข้อมูล การกรองสัญญาณ การสกัดคุณลักษณะ การจัดกลุ่ม การประเมินประสิทธิภาพ และการปรับจูนพารามิเตอร์ ผลลัพธ์ทุกขั้นบันทึกเป็นไฟล์ `.csv` และแสดงผลด้วยกราฟ

**ความสำคัญของการจัดกลุ่ม:** สัญญาณที่บอกพฤติกรรมของระบบตามเวลา เช่น **EEG** (สภาวะของสมอง: ผ่อนคลาย ตื่นตัว ง่วง หรือมี artifact), **ECG** (การเต้นหัวใจปกติกับผิดปกติ), **เครื่องจักร** (โหมดปกติกับการสั่นผิดปกติ) และ **พลังงานไฟฟ้า** (รูปแบบการใช้ไฟรายวัน) มีปริมาณมาก การติด label ต้องใช้ผู้เชี่ยวชาญและใช้เวลานาน การจัดกลุ่มช่วยหาโครงสร้างของข้อมูลได้โดยไม่ต้องมี label และชี้ว่าช่วงเวลาใดควรตรวจสอบต่อ

### Dataset and Experiment Setup

| รายการ | ค่า |
| --- | --- |
| Dataset | [EEG Dataset (Kaggle)](https://www.kaggle.com/datasets/samnikolas/eeg-dataset) ไฟล์ `features_raw.csv` |
| ข้อมูล | 8,064 แถว × 32 ช่อง (ระบบ 10–20) ไม่มี label |
| ความยาว | 63 วินาที สุ่มตัวอย่างที่ 128 Hz (น่าจะเป็นรูปแบบเดียวกับ DEAP [1]: baseline 3 วินาที + trial 60 วินาที) |
| ทำความสะอาด | ลบคอลัมน์ว่าง `Unnamed: 32` ไม่มีค่า NaN พบ artifact ขนาดใหญ่ที่ FC2 (std 87.6 µV), CP6 และ PO4 |
| Preprocessing | Butterworth band-pass 1–45 Hz อันดับ 4 (`filtfilt`) |
| Windowing | หน้าต่าง 2 วินาที เลื่อนทีละ 0.5 วินาที → 123 หน้าต่าง |
| Features | 9 คุณลักษณะ × 32 ช่อง = 288: relative band power (delta, theta, alpha, beta, gamma จาก Welch PSD) + std, peak-to-peak, zero crossing, line length |
| Scaling | StandardScaler (mean 0, std 1) แล้ว PCA เก็บความแปรปรวน 95% → 31 องค์ประกอบ |
| Algorithm | K-Means, init=k-means++, n_init=10, random_state=42 |
| เปรียบเทียบ | Hierarchical (Ward), DBSCAN, GMM |
| การเลือก k | Elbow method (SSE) + silhouette score, k = 2–10 → **k = 2** |
| Visualization | PCA 2 มิติ (PC1 + PC2 อธิบายความแปรปรวนได้ 59.6%) |

### Workflow

<table>
  <tr>
    <td align="center" width="50%"><img src="figures/flowchart.png" alt="Flowchart ขั้นตอนการทำงาน"></td>
  </tr>
  <tr>
    <td align="center"><b>Flowchart</b><br/>โหลดข้อมูล → กรอง → แบ่งหน้าต่าง → สกัดคุณลักษณะ → Scale + PCA → เลือก k → K-Means → ประเมินผล → ปรับจูน</td>
  </tr>
</table>

## Project Structure

```text
ML-02-Clustering/
├── k_cluster_run.py      # รันทั้งโปรเจกต์
├── config.py             # ค่าที่ใช้ร่วมกัน: path, FS, หน้าต่าง, ย่านความถี่
├── data.py               # Step 0: ดาวน์โหลด features_raw.csv จาก Kaggle
├── load_data.py          # Step 1: โหลด + ทำความสะอาด -> results/eeg_clean.csv
├── preprocess.py         # Step 2: กรอง + หน้าต่าง + features -> results/eeg_features.csv
├── k_mean.py             # Step 3: PCA + elbow + K-Means -> results/cluster_result.csv
├── evaluation.py         # Step 4: metrics -> results/evaluation.csv
├── tune_kmean.py         # Step 5: ปรับจูนพารามิเตอร์ K-Means -> results/tuning_*.csv
├── plot_result.py        # Step 6: อ่าน csv -> figures/*.png
├── requirements.txt      # Python packages
├── TODO.md               # รายการงาน
├── results/              # ไฟล์ผลลัพธ์ .csv ทั้งหมด
└── figures/              # รูป .png ทั้งหมด
```

### Clustering Performance

ชุดข้อมูลนี้ **ไม่มี label** จึงคำนวณ Accuracy, Precision, Recall และ F1 ไม่ได้ จึงประเมินด้วยเกณฑ์ภายใน (Silhouette และ Calinski-Harabasz ยิ่งสูงยิ่งดี, Davies-Bouldin ยิ่งต่ำยิ่งดี) และวัดความสอดคล้องกับ K-Means ด้วย ARI

| Model | Noise | Silhouette | Davies-Bouldin | Calinski-Harabasz | ARI เทียบ K-Means |
|---|---:|---:|---:|---:|---:|
| **K-Means, k = 2** | 0% | **0.344** | **1.142** | **75.9** | 1.000 |
| Hierarchical (Ward) | 0% | 0.331 | 1.211 | 67.0 | 0.841 |
| DBSCAN (eps 12.2) | 19.5% | 0.419* | 0.909* | 88.2* | 0.642 |
| GMM | 0% | 0.309 | 1.257 | 71.7 | 0.497 |

\* คำนวณโดยไม่รวมจุด noise 24 จุด จึงเทียบกับวิธีอื่นตรง ๆ ไม่ได้

**Summary:** K-Means ได้คะแนนดีที่สุดในบรรดาวิธีที่จัดทุกหน้าต่างเข้ากลุ่ม และ Hierarchical ได้กลุ่มแทบเหมือนกัน (ARI 0.84)

| | กลุ่ม 0 | กลุ่ม 1 |
|---|---:|---:|
| สัดส่วนเวลา | 66% (81 หน้าต่าง) | 34% (42 หน้าต่าง) |
| theta | 0.358 | **0.688** |
| alpha / beta / gamma | **0.194 / 0.278 / 0.163** | 0.118 / 0.122 / 0.058 |
| std (µV) | 9.9 | **23.4** |
| ลักษณะ | แอมพลิจูดต่ำ คลื่นเร็ว (ตื่นตัว) | แอมพลิจูดสูง ~2.4 เท่า theta เด่น |

<table>
  <tr>
    <td align="center" width="50%"><img src="figures/cluster_pca.png" alt="กลุ่มบน PC1 และ PC2"></td>
  </tr>
  <tr>
    <td align="center"><b>PCA: K-Means เทียบกับอัลกอริทึมอื่น (k = 2)</b><br/>สองกลุ่มแยกกันตามแนว PC1 (48.9% ของความแปรปรวน)</td>
  </tr>
</table>

<table>
  <tr>
    <td align="center" width="50%"><img src="figures/cluster_timeline.png" alt="กลุ่มตามเวลา"></td>
  </tr>
  <tr>
    <td align="center"><b>กลุ่มตามเวลา</b><br/>ช่วง 47 วินาทีแรก กลุ่ม 1 ปรากฏเป็นช่วงละ 3–5 วินาที (เปลี่ยนกลุ่ม 17 ครั้ง) และค่า theta สูงขึ้นตรงกับกลุ่ม 1 พอดี</td>
  </tr>
</table>

---
### Fine-Tuning K-Means Parameters

| Parameter | Values tested | Effect on result |
|---|---|---|
| `scaler` | standard, minmax, robust | ทั้งสามแบบได้กลุ่มแทบเหมือนกัน (ARI 0.87–0.97) |
| `n_clusters` | 2, 3, 4, 5, 6 | k = 2 ดีที่สุดสำหรับ standard และ minmax ส่วน robust ดีที่สุดที่ k = 3–4 |
| `n_init` | 1, 10, 20 | n_init = 1 ผลไม่เสถียร (ARI ต่ำสุด 0.52) ส่วน 10 ขึ้นไปได้ผลเดียวกันทุก seed |
| `init` | k-means++, random | ได้ผลเหมือนกันเมื่อ n_init ≥ 10 |
| `max_iter` | 100, 300 | ลู่เข้าในประมาณ 5 รอบ 100 รอบจึงเพียงพอ |

**Conclusion:** การปรับจูนได้ผลเหมือนโมเดลพื้นฐาน (k-means++, n_init = 10) การปรับปรุงข้อมูล เช่น กำจัด artifact น่าจะได้ผลมากกว่าการปรับพารามิเตอร์ K-Means ต่อ

<table>
  <tr>
    <td align="center" width="50%"><img src="figures/tuning.png" alt="ผลของ scaler และ k"></td>
  </tr>
  <tr>
    <td align="center"><b>Scaler และ k</b><br/>silhouette ของ minmax สูงกว่า แต่คำนวณในพื้นที่คุณลักษณะต่างกัน จึงไม่ได้แปลว่าจัดกลุ่มได้ดีกว่า</td>
  </tr>
</table>

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=python&logoColor=white)

## Installation

รันคำสั่งต่อไปนี้ในโฟลเดอร์ `ML-02-Clustering` ใช้ **Python 3.9 ขึ้นไป**

### 1. Set Up

```bash
git clone https://github.com/Thathinon/Machine-Learning.git
cd Machine-Learning/ML-02-Clustering
python3 -m venv .venv                 # Windows: py -m venv .venv
```

### 2. Install

```bash
.venv/bin/pip install -r requirements.txt                       # macOS / Linux
.\.venv\Scripts\python.exe -m pip install -r requirements.txt   # Windows
```

### 3. Dataset

`data.py` ดาวน์โหลดข้อมูลจาก Kaggle ให้อัตโนมัติตอนรันครั้งแรก (อาจต้องล็อกอิน Kaggle) หรือดาวน์โหลด `features_raw.csv` จาก [Kaggle](https://www.kaggle.com/datasets/samnikolas/eeg-dataset) มาวางไว้เองที่

```text
ML-02-Clustering/features_raw.csv
```

### 4. Run

```bash
.venv/bin/python k_cluster_run.py               # macOS / Linux
.\.venv\Scripts\python.exe k_cluster_run.py     # Windows
```

ใช้เวลาประมาณ 30 วินาที ได้ไฟล์ `.csv` 19 ไฟล์ใน `results/` และรูป 8 รูปใน `figures/`

## Summary

K-Means แบ่งสัญญาณ EEG ออกเป็น 2 สภาวะ: กลุ่มแอมพลิจูดต่ำที่มีคลื่นเร็ว (66% ของเวลา) และกลุ่มแอมพลิจูดสูงที่มี theta เด่น (34%) ผลนี้เสถียร ได้กลุ่มเดิมเมื่อเปลี่ยนอัลกอริทึม scaler และ seed แต่ค่า silhouette 0.34 แสดงว่าสองกลุ่มแยกกันในระดับปานกลาง และเนื่องจากไม่มี label และไม่มีช่อง EOG จึงยังแยกไม่ได้ว่ากลุ่ม 1 เป็นคลื่น theta จริง (เช่น ง่วง) หรือเป็น artifact จากการขยับตาหรือร่างกาย นอกจากนี้ข้อมูลมาจากผู้ทดลองคนเดียวเพียง 63 วินาที การกำจัด artifact (เช่น ICA) และใช้ข้อมูลมากขึ้นอาจช่วยปรับปรุงผลลัพธ์ได้

## References

[1] S. Koelstra et al., "DEAP: A Database for Emotion Analysis Using Physiological Signals," *IEEE Transactions on Affective Computing*, vol. 3, no. 1, pp. 18–31, 2012.

[2] J. MacQueen, "Some methods for classification and analysis of multivariate observations," in *Proc. 5th Berkeley Symposium on Mathematical Statistics and Probability*, vol. 1, pp. 281–297, 1967.

[3] M. Ester, H.-P. Kriegel, J. Sander, and X. Xu, "A density-based algorithm for discovering clusters in large spatial databases with noise," in *Proc. KDD-96*, pp. 226–231, 1996.

[4] P. J. Rousseeuw, "Silhouettes: a graphical aid to the interpretation and validation of cluster analysis," *Journal of Computational and Applied Mathematics*, vol. 20, pp. 53–65, 1987.

[5] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.
