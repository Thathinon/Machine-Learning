# ============================================================
# Step 0: ดาวน์โหลดชุดข้อมูลจาก Kaggle
# Input : -
# Output: features_raw.csv (คัดลอกมาไว้ในโฟลเดอร์นี้)
# ============================================================
import os
import shutil

import kagglehub

from config import RAW_FILE

DATASET = "samnikolas/eeg-dataset"

if os.path.exists(RAW_FILE):
    print("มี features_raw.csv อยู่แล้ว ->", RAW_FILE)
else:
    path = kagglehub.dataset_download(DATASET)
    shutil.copy(os.path.join(path, "features_raw.csv"), RAW_FILE)
    print("ดาวน์โหลดแล้ว ->", RAW_FILE)
