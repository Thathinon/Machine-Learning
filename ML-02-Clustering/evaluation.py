# ============================================================
# Step 4: ประเมินผล (ไม่มี label → ใช้ตัวชี้วัดภายใน) และตีความกลุ่ม
# Input : results/eeg_features.csv, results/cluster_result.csv
# Output: results/evaluation.csv, results/algorithm_agreement.csv,
#         results/cluster_profiles.csv, results/cluster_top_features.csv,
#         results/cluster_segments.csv
# ============================================================
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score)

from config import BANDS, TIME_FEATURES, ID_COLS, out
from k_mean import load_X

ALGOS = ["KMeans", "Hierarchical", "DBSCAN", "GMM"]


def internal_metrics(X, labels):
    """ตัวชี้วัดภายในตามสไลด์ (ไม่นับ noise = -1 ของ DBSCAN)"""
    mask = labels != -1
    Xc, lc = X[mask], labels[mask]
    ks = np.unique(lc)
    centers = np.array([Xc[lc == k].mean(axis=0) for k in ks])
    sse = sum(((Xc[lc == k] - centers[i]) ** 2).sum() for i, k in enumerate(ks))
    return {
        "n_clusters": len(ks),
        "noise_%": 100 * (~mask).mean(),
        "SSE": sse,                                    # ความแน่น (ยิ่งน้อยยิ่งดี)
        "isolation_min": pdist(centers).min(),         # ระยะห่างระหว่างศูนย์กลาง (ยิ่งมากยิ่งดี)
        "silhouette": silhouette_score(Xc, lc),        # -1..1 (ยิ่งมากยิ่งดี)
        "davies_bouldin": davies_bouldin_score(Xc, lc),        # ยิ่งน้อยยิ่งดี
        "calinski_harabasz": calinski_harabasz_score(Xc, lc),  # ยิ่งมากยิ่งดี
    }


if __name__ == "__main__":
    features, X, _ = load_X()
    result = pd.read_csv(out("cluster_result.csv"))

    # ---- 4.1 ตัวชี้วัดภายในของแต่ละอัลกอริทึม ----
    rows = [{"algorithm": a, **internal_metrics(X, result[f"cluster_{a}"].values)} for a in ALGOS]
    evaluation = pd.DataFrame(rows)
    evaluation.to_csv(out("evaluation.csv"), index=False)
    print(evaluation.round(3).to_string(index=False))

    # ความสอดคล้องระหว่างอัลกอริทึม (ARI เทียบกับ K-Means)
    agree = pd.DataFrame([{"algorithm": a,
                           "ARI_vs_KMeans": adjusted_rand_score(result["cluster_KMeans"],
                                                                result[f"cluster_{a}"])}
                          for a in ALGOS[1:]])
    agree.to_csv(out("algorithm_agreement.csv"), index=False)
    print(agree.round(3).to_string(index=False))

    # ---- 4.2 โปรไฟล์ของแต่ละกลุ่ม K-Means (เฉลี่ยทุกช่อง) ----
    labels = result["cluster_KMeans"].values
    feat = features.drop(columns=ID_COLS)
    profile = {}
    for name in list(BANDS) + TIME_FEATURES:
        cols = [c for c in feat.columns if c.endswith(f"_{name}")]
        profile[name] = feat[cols].mean(axis=1).groupby(labels).mean()
    profile = pd.DataFrame(profile)
    profile.insert(0, "n_windows", np.bincount(labels))
    profile.insert(1, "time_%", 100 * np.bincount(labels) / len(labels))
    profile.index.name = "cluster"
    profile.to_csv(out("cluster_profiles.csv"))
    print(profile.round(3).to_string())

    # feature ที่ต่างกันมากที่สุดระหว่างกลุ่ม (effect size = ผลต่างค่าเฉลี่ย / std รวม)
    g = feat.groupby(labels).mean()
    effect = ((g.max() - g.min()) / feat.std()).sort_values(ascending=False)
    top = pd.DataFrame({"feature": effect.index[:15], "effect_size": effect.values[:15]})
    for k in g.index:
        top[f"mean_cluster{k}"] = g.loc[k, top["feature"]].values
    top.to_csv(out("cluster_top_features.csv"), index=False)
    print(top.round(3).to_string(index=False))

    # ---- 4.4 ช่วงเวลาต่อเนื่องของแต่ละกลุ่ม ----
    seg_id = np.concatenate([[0], np.cumsum(labels[1:] != labels[:-1])])
    segments = (result.assign(segment=seg_id)
                .groupby("segment")
                .agg(cluster=("cluster_KMeans", "first"),
                     t_start=("t_start", "first"),
                     t_end=("t_start", "last"),
                     n_windows=("window", "count")))
    segments["t_end"] += 2.0                      # window ยาว 2 วินาที
    segments.to_csv(out("cluster_segments.csv"))
    print("จำนวนครั้งที่เปลี่ยนกลุ่ม:", len(segments) - 1)
    print("บันทึก results/evaluation.csv, cluster_profiles.csv แล้ว")
