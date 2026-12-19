# ============================================================
# Step 6: วาดกราฟทั้งหมดจากไฟล์ใน results/
# Input : results/*.csv
# Output: figures/*.png
# ============================================================
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from config import BANDS, out, fig

COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
NOISE = "#bbbbbb"


def save(name):
    plt.tight_layout()
    plt.savefig(fig(name), dpi=130)
    plt.close()
    print("บันทึก figures/" + name)


def plot_elbow():
    e = pd.read_csv(out("elbow_result.csv"))
    best_k = int(e.loc[e["silhouette"].idxmax(), "k"])
    fig_, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(e["k"], e["sse"], "o-", color=COLORS[0], label="SSE (Elbow)")
    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("SSE", color=COLORS[0])
    ax2 = ax1.twinx()
    ax2.plot(e["k"], e["silhouette"], "s--", color=COLORS[1], label="Silhouette")
    ax2.set_ylabel("Silhouette", color=COLORS[1])
    ax2.axvline(best_k, color="gray", linestyle=":")
    ax2.annotate(f"best k = {best_k}", (best_k, e["silhouette"].max()),
                 xytext=(10, -5), textcoords="offset points")
    ax1.set_title("Choosing k: Elbow (SSE) and Silhouette")
    save("elbow.png")


def align_to(ref, labels):
    """เปลี่ยนหมายเลขกลุ่มให้ตรงกับ K-Means มากที่สุด (สีจะได้ตรงกัน) ไม่เปลี่ยนผลการจัดกลุ่ม"""
    ct = pd.crosstab(labels, ref)
    mapping = {k: k for k in set(labels)}
    for k in ct.index:
        if k != -1:
            mapping[k] = ct.loc[k].idxmax()
    if len(set(v for k, v in mapping.items() if k != -1)) < len(ct.index.drop(-1, errors="ignore")):
        return labels                                  # map ไม่ได้แบบ 1:1 → ใช้เลขเดิม
    return np.array([mapping[k] for k in labels])


def plot_cluster_pca():
    r = pd.read_csv(out("cluster_result.csv"))
    pca = pd.read_csv(out("pca_info.csv"))
    var = pca["explained"].values[:2] * 100
    algos = ["KMeans", "Hierarchical", "DBSCAN", "GMM"]
    fig_, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
    for ax, a in zip(axes.ravel(), algos):
        labels = align_to(r["cluster_KMeans"].values, r[f"cluster_{a}"].values)
        for k in sorted(set(labels)):
            m = labels == k
            ax.scatter(r["pc1"][m], r["pc2"][m], s=25, alpha=0.8,
                       color=NOISE if k == -1 else COLORS[k % len(COLORS)],
                       label="noise" if k == -1 else f"cluster {k}")
        ax.set_title(a)
        ax.legend(fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel(f"PC1 ({var[0]:.1f}%)")
    for ax in axes[:, 0]:
        ax.set_ylabel(f"PC2 ({var[1]:.1f}%)")
    plt.suptitle("Clusters on the first two principal components")
    save("cluster_pca.png")


def plot_timeline():
    r = pd.read_csv(out("cluster_result.csv"))
    f = pd.read_csv(out("eeg_features.csv"))
    t = r["t_center"]
    labels = r["cluster_KMeans"].values
    fig_, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True,
                                    gridspec_kw={"height_ratios": [1, 2]})
    ax1.scatter(t, labels, c=[COLORS[k] for k in labels], s=18)
    ax1.set_yticks(sorted(set(labels)))
    ax1.set_ylabel("K-Means cluster")
    ax1.set_title("Cluster of each 2-s window over time")
    for name in ["theta", "alpha", "beta", "gamma"]:
        cols = [c for c in f.columns if c.endswith(f"_{name}")]
        ax2.plot(t, f[cols].mean(axis=1), label=name)
    for k, x in zip(labels, t):                          # ระบายพื้นหลังตามกลุ่ม
        ax2.axvspan(x - 0.25, x + 0.25, color=COLORS[k], alpha=0.12, lw=0)
    ax2.set_ylabel("Relative band power\n(mean of 32 channels)")
    ax2.set_xlabel("Time (s)")
    ax2.legend(fontsize=9, loc="upper left", bbox_to_anchor=(1.01, 1))
    save("cluster_timeline.png")


def plot_profiles():
    p = pd.read_csv(out("cluster_profiles.csv"), index_col="cluster")
    bands = list(BANDS)
    fig_, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5),
                                    gridspec_kw={"width_ratios": [3, 2]})
    w = 0.8 / len(p)
    x = np.arange(len(bands))
    for i, (k, row) in enumerate(p.iterrows()):
        ax1.bar(x + i * w, row[bands], w, color=COLORS[k],
                label=f"cluster {k} ({row['time_%']:.0f}% of time)")
    ax1.set_xticks(x + w * (len(p) - 1) / 2)
    ax1.set_xticklabels(["δ delta", "θ theta", "α alpha", "β beta", "γ gamma"])
    ax1.set_ylabel("Relative band power")
    ax1.set_title("Frequency profile of each cluster")
    ax1.legend()
    feats = ["std", "zero_cross"]
    x2 = np.arange(len(feats))
    for i, (k, row) in enumerate(p.iterrows()):
        ax2.bar(x2 + i * w, row[feats], w, color=COLORS[k], label=f"cluster {k}")
    ax2.set_xticks(x2 + w * (len(p) - 1) / 2)
    ax2.set_xticklabels(["std (µV)", "zero crossings / 2 s"])
    ax2.set_title("Time-domain profile")
    ax2.legend()
    save("cluster_profiles.png")


def plot_tuning():
    best = pd.read_csv(out("tuning_best_per_k.csv"))
    summ = pd.read_csv(out("tuning_summary.csv"))
    fig_, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for i, (s, g) in enumerate(best.groupby("scaler")):
        ax1.plot(g["k"], g["silhouette"], "o-", color=COLORS[i], label=s)
    ax1.set_xlabel("k")
    ax1.set_xticks(sorted(best["k"].unique()))
    ax1.set_ylabel("Best silhouette")
    ax1.set_title("Effect of scaler and k")
    ax1.legend(title="scaler")
    lab = summ["init"] + "\nn_init=" + summ["n_init"].astype(str)
    bars = ax2.bar(range(len(summ)), summ["sse_std"],
                   color=[COLORS[0] if i == "k-means++" else COLORS[1] for i in summ["init"]])
    ax2.bar_label(bars, fmt="%.1f", fontsize=8)
    ax2.set_xticks(range(len(summ)))
    ax2.set_xticklabels(lab, fontsize=8)
    ax2.set_ylabel("Std of SSE over 10 seeds")
    ax2.set_title("Stability (lower = more stable)")
    save("tuning.png")


def plot_flowchart():
    steps = [
        ("Kaggle EEG dataset", "features_raw.csv · 32 ch · 128 Hz · 63 s"),
        ("1. Load & explore", "drop empty column · check NaN · statistics"),
        ("2.1 Band-pass filter", "Butterworth order 4 · 1–45 Hz"),
        ("2.2 Windowing", "2 s window · 0.5 s step → 123 windows"),
        ("2.3–2.5 Feature extraction", "5 relative band powers + 4 time features × 32 ch = 288"),
        ("3. Scaling + PCA", "StandardScaler · PCA 95% variance → 31 PCs"),
        ("3. Choose k & cluster", "Elbow + Silhouette · K-Means (+ Hier., DBSCAN, GMM)"),
        ("4. Evaluate", "SSE · Silhouette · DB · CH · cluster profiles"),
        ("5. Fine-tune", "scaler × k × init × n_init × max_iter · 10-seed stability"),
        ("6. Results", "figures · README report"),
    ]
    h, gap = 0.62, 0.28
    total = len(steps) * (h + gap)
    fig_, ax = plt.subplots(figsize=(7.5, total * 0.95))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, total)
    ax.axis("off")
    for i, (title, sub) in enumerate(steps):
        y = total - (i + 1) * (h + gap) + gap / 2
        color = "#dbe9f6" if 0 < i < len(steps) - 1 else "#fde2c8"
        ax.add_patch(FancyBboxPatch((1, y), 8, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    fc=color, ec="#333333", lw=1.2))
        ax.text(5, y + h * 0.64, title, ha="center", va="center", fontsize=11, weight="bold")
        ax.text(5, y + h * 0.28, sub, ha="center", va="center", fontsize=8.5)
        if i < len(steps) - 1:
            ax.annotate("", xy=(5, y - gap + 0.02), xytext=(5, y - 0.02),
                        arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.3))
    ax.set_title("EEG clustering workflow", fontsize=13, weight="bold")
    save("flowchart.png")


if __name__ == "__main__":
    plot_elbow()
    plot_cluster_pca()
    plot_timeline()
    plot_profiles()
    plot_tuning()
    plot_flowchart()
