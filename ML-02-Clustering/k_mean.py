# ============================================================
# Step 3: Scaling → PCA → หา k → K-Means (+ เทียบอัลกอริทึมอื่นตามสไลด์)
# Input : results/eeg_features.csv
# Output: results/elbow_result.csv, results/pca_info.csv,
#         results/dbscan_sweep.csv, results/cluster_result.csv,
#         results/cluster_centers.csv
# ============================================================
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

from config import RANDOM_STATE, K_RANGE, PCA_VARIANCE, ID_COLS, out


def load_X(scaler=None):
    """อ่านตาราง feature → scaling → PCA 95%  คืน (ตารางเดิม, X หลัง PCA, จำนวน PC)"""
    features = pd.read_csv(out("eeg_features.csv"))
    X = features.drop(columns=ID_COLS).values
    X = (scaler or StandardScaler()).fit_transform(X)          # 3.1 scaling
    pca = PCA(n_components=PCA_VARIANCE, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X)                                 # 3.2 ลดมิติ
    return features, X_pca, pca


def tune_dbscan(X, min_samples_list=(3, 5, 10), max_noise=20):
    """เลือก eps จาก k-distance graph: ลองหลาย quantile แล้วเลือกที่ silhouette สูงสุด"""
    rows = []
    for ms in min_samples_list:
        dist, _ = NearestNeighbors(n_neighbors=ms).fit(X).kneighbors(X)
        kdist = np.sort(dist[:, -1])
        for q in np.arange(0.1, 1.0, 0.1):
            eps = float(np.quantile(kdist, q))
            labels = DBSCAN(eps=eps, min_samples=ms).fit_predict(X)
            mask = labels != -1
            n_clusters = len(set(labels[mask]))
            noise = 100 * (~mask).mean()
            sil = silhouette_score(X[mask], labels[mask]) if n_clusters >= 2 else np.nan
            rows.append({"min_samples": ms, "quantile": round(q, 1), "eps": eps,
                         "n_clusters": n_clusters, "noise_%": noise, "silhouette": sil})
    sweep = pd.DataFrame(rows)
    ok = sweep[(sweep["n_clusters"] >= 2) & (sweep["noise_%"] <= max_noise)]
    best = ok.loc[ok["silhouette"].idxmax()] if len(ok) else sweep.iloc[-1]
    return sweep, best


if __name__ == "__main__":
    features, X, pca = load_X()
    print("feature เดิม:", features.shape[1] - len(ID_COLS), "→ PCA:", X.shape[1],
          f"components (variance {pca.explained_variance_ratio_.sum():.3f})")
    pd.DataFrame({"pc": np.arange(1, X.shape[1] + 1),
                  "explained": pca.explained_variance_ratio_,
                  "cumulative": np.cumsum(pca.explained_variance_ratio_)}
                 ).to_csv(out("pca_info.csv"), index=False)

    # ---- 3.3 Elbow + Silhouette ----
    rows = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        rows.append({"k": k, "sse": km.inertia_,
                     "silhouette": silhouette_score(X, km.labels_),
                     "davies_bouldin": davies_bouldin_score(X, km.labels_),
                     "calinski_harabasz": calinski_harabasz_score(X, km.labels_)})
    elbow = pd.DataFrame(rows)
    elbow.to_csv(out("elbow_result.csv"), index=False)
    print(elbow.round(3).to_string(index=False))

    best_k = int(elbow.loc[elbow["silhouette"].idxmax(), "k"])
    print("k ที่ดีที่สุด (silhouette สูงสุด):", best_k)

    # ---- 3.4 K-Means ----
    km = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_STATE).fit(X)

    # ---- 3.5 อัลกอริทึมอื่นตามสไลด์ ----
    hier = AgglomerativeClustering(n_clusters=best_k, linkage="ward").fit_predict(X)
    gmm = GaussianMixture(n_components=best_k, covariance_type="full",
                          random_state=RANDOM_STATE).fit(X).predict(X)
    sweep, best = tune_dbscan(X)
    sweep.to_csv(out("dbscan_sweep.csv"), index=False)
    dbs = DBSCAN(eps=best["eps"], min_samples=int(best["min_samples"])).fit_predict(X)
    print(f"DBSCAN: eps={best['eps']:.2f}, min_samples={int(best['min_samples'])}, "
          f"{int(best['n_clusters'])} กลุ่ม, noise {best['noise_%']:.1f}%")

    # ---- 3.6 บันทึกผล ----
    result = features[ID_COLS].copy()
    result["cluster_KMeans"] = km.labels_
    result["cluster_Hierarchical"] = hier
    result["cluster_DBSCAN"] = dbs
    result["cluster_GMM"] = gmm
    result["pc1"], result["pc2"] = X[:, 0], X[:, 1]
    result.to_csv(out("cluster_result.csv"), index=False)

    # ค่าเฉลี่ยของ feature เดิม (ก่อน scaling) ในแต่ละกลุ่ม K-Means
    centers = features.drop(columns=ID_COLS).groupby(km.labels_).mean()
    centers.index.name = "cluster"
    centers.to_csv(out("cluster_centers.csv"))

    print("จำนวน window ในแต่ละกลุ่ม (K-Means):", np.bincount(km.labels_).tolist())
    print("บันทึก results/cluster_result.csv แล้ว")
