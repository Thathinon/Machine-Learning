# ============================================================
# Step 7: รันทุกขั้นตามลำดับในคำสั่งเดียว
#   python k_cluster_run.py
# ============================================================
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = [
    "data.py",          # 0 ดาวน์โหลดข้อมูล (ข้ามถ้ามีไฟล์แล้ว)
    "load_data.py",     # 1 โหลดและสำรวจข้อมูล
    "preprocess.py",    # 2 กรองสัญญาณ + window + feature
    "k_mean.py",        # 3 scaling + PCA + K-Means
    "evaluation.py",    # 4 ประเมินผล
    "tune_kmean.py",    # 5 จูนพารามิเตอร์
    "plot_result.py",   # 6 วาดกราฟ
]

for step in STEPS:
    print(f"\n{'=' * 60}\n▶ {step}\n{'=' * 60}")
    subprocess.run([sys.executable, os.path.join(HERE, step)], check=True, cwd=HERE)

print("\nเสร็จทุกขั้น: ดูผลใน results/ และ figures/")
