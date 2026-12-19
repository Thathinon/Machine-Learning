# ============================================================
# Step 5: จูนพารามิเตอร์ของ K-Means
# Input : results/eeg_features.csv, results/cluster_result.csv
# Output: results/tuning_result.csv, results/tuning_best_per_k.csv,
#         results/tuning_stability.csv, results/tuning_summary.csv
# ============================================================
import time
from itertools import product

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score

from config import RANDOM_STATE, out
from k_mean import load_X

SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}
GRID = {
    "k": [2, 3, 4, 5, 6],
    "init": ["k-means++", "random"],
    "n_init": [1, 10, 20],
    "max_iter": [100, 300],
}


def run_kmeans(X, k, init, n_init, max_iter, seed=RANDOM_STATE):
    start = time.time()
    km = KMeans(n_clusters=k, init=init, n_init=n_init, max_iter=max_iter,
                random_state=seed).fit(X)
    return km, {"sse": km.inertia_, "n_iter": km.n_iter_,
                "time_sec": time.time() - start,
                "silhouette": silhouette_score(X, km.labels_),
                "davies_bouldin": davies_bouldin_score(X, km.labels_)}


if __name__ == "__main__":
    # ---- 5.1 Grid search: scaler × k × init × n_init × max_iter ----
    rows = []
    for scaler_name, scaler in SCALERS.items():
        _, X, pca = load_X(scaler())
        for k, init, n_init, max_iter in product(*GRID.values()):
            _, score = run_kmeans(X, k, init, n_init, max_iter)
            rows.append({"scaler": scaler_name, "n_pc": X.shape[1], "k": k, "init": init,
                         "n_init": n_init, "max_iter": max_iter, **score})
    tuning = pd.DataFrame(rows)
    tuning.to_csv(out("tuning_result.csv"), index=False)
    print("จำนวนรอบที่ลอง:", len(tuning))

    # ---- 5.2 ชุดค่าที่ดีที่สุดของแต่ละ (scaler, k) ตาม silhouette ----
    best = (tuning.sort_values(["silhouette", "n_init", "max_iter"], ascending=False)
            .groupby(["scaler", "k"]).head(1)
            .sort_values(["scaler", "k"]))
    best.to_csv(out("tuning_best_per_k.csv"), index=False)
    print(best[["scaler", "k", "init", "n_init", "max_iter", "sse", "silhouette"]]
          .round(3).to_string(index=False))

    # scaler ต่างกันให้กลุ่มเหมือนกันไหม (k หลัก, ชุดค่าที่ดีที่สุดของแต่ละ scaler)
    base = pd.read_csv(out("cluster_result.csv"))
    main_k = base["cluster_KMeans"].nunique()
    rows = []
    for _, r in best[best["k"] == main_k].iterrows():
        _, Xs, _ = load_X(SCALERS[r["scaler"]]())
        km, _ = run_kmeans(Xs, main_k, r["init"], int(r["n_init"]), int(r["max_iter"]))
        rows.append({"scaler": r["scaler"], "k": main_k, "silhouette": r["silhouette"],
                     "cluster_sizes": "/".join(map(str, sorted(np.bincount(km.labels_)))),
                     "ARI_vs_base": adjusted_rand_score(base["cluster_KMeans"], km.labels_)})
    scaler_cmp = pd.DataFrame(rows)
    scaler_cmp.to_csv(out("tuning_scaler_agreement.csv"), index=False)
    print(scaler_cmp.round(3).to_string(index=False))

    # ---- 5.3 ความเสถียร: 10 seed ที่ค่า k หลัก (StandardScaler) ----
    _, X, _ = load_X()
    rows = []
    for init, n_init in product(["k-means++", "random"], [1, 10, 20]):
        for seed in range(10):
            km, score = run_kmeans(X, main_k, init, n_init, 300, seed=seed)
            rows.append({"init": init, "n_init": n_init, "seed": seed, **score,
                         "ARI_vs_base": adjusted_rand_score(base["cluster_KMeans"], km.labels_)})
    stability = pd.DataFrame(rows)
    stability.to_csv(out("tuning_stability.csv"), index=False)
    summary = (stability.groupby(["init", "n_init"])
               .agg(sse_mean=("sse", "mean"), sse_std=("sse", "std"),
                    silhouette_mean=("silhouette", "mean"),
                    ARI_vs_base_min=("ARI_vs_base", "min"),
                    n_iter_mean=("n_iter", "mean"))
               .reset_index())
    summary.to_csv(out("tuning_summary.csv"), index=False)
    print(f"ความเสถียรที่ k = {main_k}:")
    print(summary.round(3).to_string(index=False))
