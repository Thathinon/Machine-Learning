# To-do list: ใบงานที่ 2 ข้อ 1 EEG Clustering

ชุดข้อมูล: `samnikolas/eeg-dataset` (`features_raw.csv`)
วิธีติ๊ก: เปลี่ยน `- [ ]` เป็น `- [x]` เมื่อทำเสร็จ

**สถานะล่าสุด:** เสร็จครบขั้นที่ 0–9 · README เป็นภาษาไทยตามโครงของอาจารย์ · ชื่อ/รหัส/กลุ่ม จะใส่ไว้ที่ README หน้าแรกของ repo
รันทั้งหมดด้วย `../.venv/bin/python k_cluster_run.py` (ประมาณ 30 วินาที)

---

## ขั้นที่ 0: เตรียมข้อมูล
- [x] ดาวน์โหลดชุดข้อมูลจาก Kaggle → `features_raw.csv`
- [x] ตั้งค่า `.venv` และเลือก Interpreter ใน VS Code → รันโค้ด Python ได้
- [x] `data.py` ดาวน์โหลดให้อัตโนมัติถ้ายังไม่มีไฟล์ (สำหรับคนที่ clone repo ไป)
- [x] `config.py` เก็บค่าที่ทุกขั้นใช้ร่วมกัน (path, FS, WIN, STEP, BANDS)

## ขั้นที่ 1: `load_data.py` โหลดและสำรวจข้อมูล
- [x] อ่านไฟล์ csv → `df` ขนาด 8064 × 33
- [x] ลบคอลัมน์ `Unnamed: 32` → `df` ขนาด 8064 × 32
- [x] ตรวจค่าว่าง → 0 ค่า
- [x] ดูสถิติด้วย `describe()` → พบว่า FC2, CP6, PO4 มีสัญญาณรบกวน → `results/data_overview.csv`
- [x] คำนวณความยาวสัญญาณ → 63 วินาที
- [x] วาดกราฟสัญญาณดิบ → `figures/raw_signal.png`
- [x] บันทึกข้อมูลที่สะอาดแล้ว → `results/eeg_clean.csv`

## ขั้นที่ 2: `preprocess.py` กรองสัญญาณและสกัด feature
- [x] 2.1 กรองความถี่ 1–45 Hz (Butterworth) → `figures/filter_compare.png`, `results/filter_check.csv`
- [x] 2.2 หั่นเป็นช่วง 2 วินาที เลื่อนทีละ 0.5 วินาที → 123 ช่วง ช่วงละ 256 × 32
- [x] 2.3 สกัด feature ด้านความถี่ (δ θ α β γ) → relative band power 5 ค่าต่อช่อง (ฟังก์ชัน `band_power`)
- [x] 2.4 สกัด feature ด้านเวลา (std, ptp, zero crossing, line length) → 4 ค่าต่อช่อง (ฟังก์ชัน `time_features`)
- [x] 2.5 รวมเป็นตารางแล้วบันทึก → `results/eeg_features.csv` (123 แถว × 288 feature)

### 📝 บันทึกข้อค้นพบขั้นที่ 1–2
- ข้อมูล: 32 ช่อง, 128 Hz, 8064 แถว = 63 วินาที (รูปแบบตรงกับ DEAP: baseline 3 วินาที + trial 60 วินาที), ไม่มี label
- คอลัมน์ `Unnamed: 32` เกิดจาก `,` ท้ายหัวตาราง → ลบออก, ไม่มีค่าว่าง
- FC2 (std 87.6, ช่วง −840 ถึง +598 µV), CP6, PO4 (std ~37) มี artifact ขนาดใหญ่ ส่วน Cz, Oz, Fp1 std ~4
- Band-pass 1–45 Hz แทบไม่เปลี่ยนสัญญาณ (std เปลี่ยน −1.4% ถึง +0.7%) เพราะพลังงาน 99.4% อยู่ในช่วง 4–45 Hz อยู่แล้ว
  → ข้อมูลผ่านการกรองมาจากต้นทาง, artifact ของ FC2 อยู่ในย่าน EEG จึงกรองออกไม่ได้
- กราฟส่วนต่างก่อน/หลังกรอง: ตัดคลื่นถี่ > 45 Hz ขนาด ~±5 µV และมี edge effect ช่วง 0–0.3 วินาทีแรก
- Window 2 วินาที เลื่อน 0.5 วินาที → 123 window (ถ้าไม่ซ้อนกันจะได้แค่ 31)
- Relative band power ของ window 0: Cz เด่นที่ β (0.53) ส่วน FC2 เด่นที่ θ (0.91)

## ขั้นที่ 3: `k_mean.py` ทำ clustering
- [x] 3.1 Scaling ด้วย StandardScaler → feature ทุกตัวอยู่ในสเกลเดียวกัน
- [x] 3.2 ลดมิติด้วย PCA (เก็บ variance ไว้ 95%) → 288 → 31 มิติ → `results/pca_info.csv`
- [x] 3.3 หา k ด้วย Elbow (SSE) และ Silhouette สำหรับ k = 2–10 → `results/elbow_result.csv`, `figures/elbow.png` → **k = 2** (silhouette 0.344)
- [x] 3.4 รัน K-Means ด้วยค่า k ที่ได้ → กลุ่ม 0 = 81 window, กลุ่ม 1 = 42 window
- [x] 3.5 (เสริม) เทียบกับ Hierarchical, DBSCAN และ GMM ตามสไลด์ → `results/dbscan_sweep.csv`
- [x] 3.6 บันทึกผล → `results/cluster_result.csv`, `results/cluster_centers.csv`

## ขั้นที่ 4: `evaluation.py` ประเมินผล
- [x] 4.1 คำนวณตัวชี้วัดภายใน: SSE, Isolation, Silhouette, Davies-Bouldin, Calinski-Harabasz → `results/evaluation.csv`, `results/algorithm_agreement.csv`
- [x] 4.2 ทำโปรไฟล์ของแต่ละกลุ่ม (ค่าเฉลี่ย band power + feature ด้านเวลา) → `results/cluster_profiles.csv`, `results/cluster_top_features.csv`
- [x] 4.3 ตีความ: กลุ่ม 0 = แอมพลิจูดต่ำ β/γ เด่น (66% ของเวลา), กลุ่ม 1 = แอมพลิจูดสูง 2.4 เท่า θ เด่น (34%)
- [x] 4.4 ดูว่าแต่ละกลุ่มเกิดช่วงเวลาไหน → `results/cluster_segments.csv` (เปลี่ยนกลุ่ม 17 ครั้ง, หลังวินาทีที่ 47 อยู่กลุ่ม 0 ตลอด)

> ⚠️ ใบงานแนะนำให้ใช้ Accuracy, Precision, Recall และ F1 แต่ตัวชี้วัดเหล่านี้ต้องมี label
> ข้อมูลชุดนี้ไม่มี label จึงใช้ตัวชี้วัดภายในแทน (อธิบายไว้ใน README หัวข้อ 6 แล้ว)

## ขั้นที่ 5: `tune_kmean.py` จูนพารามิเตอร์
- [x] 5.1 ลองหลายค่า: scaler × k × init × n_init × max_iter → 180 รอบ → `results/tuning_result.csv`
- [x] 5.2 เลือกชุดค่าที่ดีที่สุดของแต่ละ k → `results/tuning_best_per_k.csv`, `results/tuning_scaler_agreement.csv`
- [x] 5.3 ทดสอบความเสถียรด้วย seed 10 ค่า → `results/tuning_stability.csv`, `results/tuning_summary.csv`

## ขั้นที่ 6: `plot_result.py` วาดกราฟทั้งหมด
- [x] 6.1 กราฟ Elbow + Silhouette → `figures/elbow.png`
- [x] 6.2 ผล clustering บน PCA 2 มิติ (4 อัลกอริทึม) → `figures/cluster_pca.png`
- [x] 6.3 กลุ่มตามแกนเวลา → `figures/cluster_timeline.png`
- [x] 6.4 Band power ของแต่ละกลุ่ม → `figures/cluster_profiles.png`
- [x] 6.5 กราฟผล tuning → `figures/tuning.png`
- [x] 6.6 ผังงาน (Flowchart) ตามที่ใบงานกำหนด → `figures/flowchart.png`

## ขั้นที่ 7: `k_cluster_run.py` รันทุกขั้นในคำสั่งเดียว
- [x] เรียกขั้นที่ 0–6 ตามลำดับ → รันคำสั่งเดียวได้ผลครบ (ทดสอบจากโฟลเดอร์ว่าง ผ่าน)
- [x] สร้าง `requirements.txt` → รายชื่อ library พร้อมเวอร์ชัน
- [x] ย้ายไฟล์ผลลัพธ์ไปไว้ใน `results/` และ `figures/`
- [x] เปลี่ยนชื่อตัวแปร `windowns` → `windows`

## ขั้นที่ 8: `README.md` เขียนรายงาน
- [x] ความสำคัญของ clustering → หัวข้อ 1
- [x] Input Data → หัวข้อ 2
- [x] Preprocessing → หัวข้อ 4
- [x] Learning Process → หัวข้อ 5
- [x] Evaluation → หัวข้อ 6 (รวมเหตุผลที่ไม่ใช้ Accuracy)
- [x] Expected Results → หัวข้อ 7 และ 8
- [x] Flowchart → หัวข้อ 3 (รูป PNG + Mermaid)
- [x] วิธีติดตั้งและรัน → หัวข้อ 10
- [ ] **กรอกชื่อ / รหัสนักศึกษา / กลุ่ม** ที่ README หน้าแรกของ repo (`~/ML/README.md`)

## ขั้นที่ 9: ส่งงาน
- [x] สร้าง `.gitignore` (ใส่ `.venv/`, PDF และไฟล์ข้อมูล) → ไฟล์ที่ไม่ต้องการจะไม่ถูก commit
- [x] git init → commit (repo อยู่ที่ ~/ML, งานนี้อยู่ในโฟลเดอร์ ML-02-Clustering)
- [x] สร้าง repository บน GitHub แล้ว push → https://github.com/Thathinon/Machine-Learning/tree/main/ML-02-Clustering

---

## โครงสร้างโฟลเดอร์
```
ML-02-Clustering/
├── features_raw.csv        ← ข้อมูลดิบ (ไม่ขึ้น GitHub)
├── config.py               ← ค่าตั้งค่าร่วม
├── data.py                 ← ขั้น 0
├── load_data.py            ← ขั้น 1
├── preprocess.py           ← ขั้น 2
├── k_mean.py               ← ขั้น 3
├── evaluation.py           ← ขั้น 4
├── tune_kmean.py           ← ขั้น 5
├── plot_result.py          ← ขั้น 6
├── k_cluster_run.py        ← ขั้น 7
├── requirements.txt
├── README.md               ← ขั้น 8
├── TODO.md                 ← ไฟล์นี้
├── results/                ← ไฟล์ .csv ทั้งหมด (19 ไฟล์)
└── figures/                ← ไฟล์ .png ทั้งหมด (8 รูป)
```
