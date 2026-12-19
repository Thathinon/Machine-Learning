# ============================================================
# Step 1: โหลดและสำรวจข้อมูล
# Input : features_raw.csv
# Output: results/eeg_clean.csv, results/data_overview.csv,
#         figures/raw_signal.png
# ============================================================
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")                       # บันทึกรูปโดยไม่ต้องเปิดหน้าต่าง
import matplotlib.pyplot as plt

from config import FS, RAW_FILE, out, fig

df = pd.read_csv(RAW_FILE)
print("shape ก่อนลบ:", df.shape)
df = df.drop(columns="Unnamed: 32")         # คอลัมน์ว่างจาก ',' ท้ายหัวตาราง
print("shape หลังลบ:", df.shape)

print(df.columns.tolist())
print(df.head())

print("ค่าว่างทั้งหมด: ", df.isna().sum().sum())
print(df.describe().T)
duration = len(df) / FS
print("ความยาว:", duration, "วินาที")

# ---- สรุปสถิติรายช่อง (ใช้ในรายงาน) ----
overview = df.describe().T[["mean", "std", "min", "max"]].round(3)
overview.index.name = "channel"
overview.to_csv(out("data_overview.csv"))

# ---- กราฟสัญญาณดิบ 5 วินาทีแรก ----
t = np.arange(len(df)) / FS
channels = ["Cz", "Fp1", "FC2"]
n = 5 * FS

fig_, axes = plt.subplots(len(channels), 1, figsize=(10, 6), sharex=True)
for ax, ch in zip(axes, channels):
    ax.plot(t[:n], df[ch][:n], linewidth=0.8)
    ax.set_ylabel(f"{ch} (µV)")
axes[0].set_title("Raw EEG signal (first 5 s)")
axes[-1].set_xlabel("Time (s)")
plt.tight_layout()
plt.savefig(fig("raw_signal.png"), dpi=120)
plt.close()
print("บันทึก figures/raw_signal.png แล้ว")

df.to_csv(out("eeg_clean.csv"), index=False)
print("บันทึก results/eeg_clean.csv แล้ว")
