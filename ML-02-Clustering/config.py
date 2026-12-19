# ============================================================
# config.py : ค่าตั้งค่าที่ทุกขั้นใช้ร่วมกัน
# ============================================================
import os

# ---- path ----
HERE = os.path.dirname(os.path.abspath(__file__))   # โฟลเดอร์ ML-02
RAW_FILE = os.path.join(HERE, "features_raw.csv")    # ข้อมูลดิบจาก Kaggle
OUT_DIR = os.path.join(HERE, "results")              # ไฟล์ .csv ผลลัพธ์
FIG_DIR = os.path.join(HERE, "figures")              # ไฟล์ .png รูปภาพ
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)


def out(name):
    """path ของไฟล์ใน results/"""
    return os.path.join(OUT_DIR, name)


def fig(name):
    """path ของไฟล์ใน figures/"""
    return os.path.join(FIG_DIR, name)


# ---- สัญญาณ ----
FS = 128                    # sampling rate (Hz) = 128 แถวต่อ 1 วินาที
LOW, HIGH = 1, 45           # ช่วงความถี่ของ band-pass filter (Hz)
WIN = 2 * FS                # ความยาว window = 2 วินาที = 256 แถว
STEP = int(0.5 * FS)        # เลื่อนทีละ 0.5 วินาที = 64 แถว

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13),
         "beta": (13, 30), "gamma": (30, 45)}
TIME_FEATURES = ["std", "ptp", "zero_cross", "line_length"]

# ---- clustering ----
RANDOM_STATE = 42
K_RANGE = range(2, 11)      # ค่า k ที่ลองใน elbow
PCA_VARIANCE = 0.95         # เก็บ variance ไว้ 95%
ID_COLS = ["window", "t_start", "t_center"]   # คอลัมน์ที่ไม่ใช่ feature
