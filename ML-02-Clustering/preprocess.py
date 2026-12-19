# ============================================================
# Step 2: กรองสัญญาณ หั่น window และสกัด feature
# Input : results/eeg_clean.csv
# Output: results/eeg_features.csv, results/filter_check.csv,
#         figures/filter_compare.png
# ============================================================
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, welch

from config import FS, LOW, HIGH, WIN, STEP, BANDS, out, fig

df = pd.read_csv(out("eeg_clean.csv"))

# ---- 2.1 Band-pass filter 1-45 Hz ----
b, a = butter(4, [LOW, HIGH], btype="bandpass", fs=FS)

df_filt = df.copy()
for ch in df.columns:
    df_filt[ch] = filtfilt(b, a, df[ch])

print("std ก่อนกรอง:\n", df.std().round(2).head(), "\n")
print("std หลังกรอง:\n", df_filt.std().round(2).head())

# ตรวจว่าตัวกรองเปลี่ยนสัญญาณไปแค่ไหน + พลังงานอยู่ที่ความถี่ใด
freqs_all, psd_all = welch(df.values.T, fs=FS, nperseg=4 * FS)
psd_mean = psd_all.mean(axis=0)
check = {
    "std_change_min_%": ((df_filt.std() / df.std() - 1) * 100).min(),
    "std_change_max_%": ((df_filt.std() / df.std() - 1) * 100).max(),
}
for lo, hi, label in [(0, 1, "0-1"), (1, 4, "1-4"), (4, 45, "4-45"), (45, 65, "45-64")]:
    m = (freqs_all >= lo) & (freqs_all < hi)
    check[f"power_{label}Hz_%"] = psd_mean[m].sum() / psd_mean.sum() * 100
pd.DataFrame([check]).round(3).to_csv(out("filter_check.csv"), index=False)
print("ผลตรวจตัวกรอง:", {k: round(v, 2) for k, v in check.items()})

# กราฟเทียบก่อน/หลังกรอง (ช่อง FC2, 5 วินาทีแรก)
ch = "FC2"
n = 5 * FS
t = np.arange(n) / FS

fig_, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
for ax, data, title in zip(axes, [df, df_filt], ["Before filter", "After band-pass 1-45 Hz"]):
    ax.plot(t, data[ch][:n], linewidth=0.8)
    ax.set_title(title)
    ax.set_ylabel(f"{ch} (µV)")
axes[2].plot(t, (df[ch] - df_filt[ch])[:n], color="red", linewidth=0.8)
axes[2].set_title("Difference (removed by filter)")
axes[2].set_ylabel("µV")
axes[-1].set_xlabel("Time (s)")
plt.tight_layout()
plt.savefig(fig("filter_compare.png"), dpi=120)
plt.close()
print("บันทึก figures/filter_compare.png แล้ว")

# ---- 2.2 หั่นเป็น window 2 วินาที เลื่อนทีละ 0.5 วินาที ----
windows = []
starts = []
for start in range(0, len(df_filt) - WIN + 1, STEP):
    seg = df_filt.iloc[start:start + WIN]
    windows.append(seg)
    starts.append(start / FS)
print("จำนวน window:", len(windows))
print("ขนาดแต่ละ window:", windows[0].shape)
print("เวลาเริ่มช่วงแรก/สุดท้าย:", starts[0], starts[-1])


# ---- 2.3 Feature ด้านความถี่: relative band power ----
def band_power(x):
    """รับสัญญาณ 1 ช่อง 1 window → คืน dict ของ relative power 5 ย่าน (รวมกัน = 1)"""
    freqs, psd = welch(x, fs=FS, nperseg=WIN)
    total = psd[(freqs >= LOW) & (freqs < HIGH)].sum()
    result = {}
    for name, (lo, hi) in BANDS.items():
        mask = (freqs >= lo) & (freqs < hi)
        result[name] = psd[mask].sum() / total
    return result


# ---- 2.4 Feature ด้านเวลา ----
def time_features(x):
    """รับสัญญาณ 1 ช่อง 1 window → คืน dict ของ feature ด้านเวลา"""
    return {
        "std": np.std(x),                                  # แกว่งแรงแค่ไหน
        "ptp": np.ptp(x),                                  # max - min (peak-to-peak)
        "zero_cross": np.sum(np.diff(np.sign(x)) != 0),    # ตัดศูนย์กี่ครั้ง (ยิ่งมาก = ยิ่งถี่)
        "line_length": np.sum(np.abs(np.diff(x))),         # ความยาวเส้นกราฟ (ทั้งแรงและถี่)
    }


# ---- 2.5 รวมเป็นตาราง ----
rows = []
for i, seg in enumerate(windows):                 # ลูปนอก: ทุก window
    row = {"window": i, "t_start": starts[i], "t_center": starts[i] + WIN / FS / 2}
    for ch in seg.columns:                        # ลูปใน: ทุกช่อง
        x = seg[ch].values
        for name, value in band_power(x).items():
            row[f"{ch}_{name}"] = value           # เช่น "Cz_alpha"
        for name, value in time_features(x).items():
            row[f"{ch}_{name}"] = value           # เช่น "Cz_std"
    rows.append(row)

features = pd.DataFrame(rows)
features.to_csv(out("eeg_features.csv"), index=False)
print("ขนาดตาราง feature:", features.shape)       # (123, 3 + 32 × 9) = (123, 291)
print(features.iloc[:3, :8])
print("บันทึก results/eeg_features.csv แล้ว")
