# EEG Clustering: Finding Brain States Without Labels

**Machine Learning 04-624-201 · Worksheet 2 (Clustering) · Question 1: EEG**

| Name | Student ID | Group |
|---|---|---|
| _(fill in)_ | _(fill in)_ | _(fill in)_ |

This project groups 2-second segments of a 32-channel EEG recording into brain states with **K-Means**, without using any labels. It covers loading and checking the data, band-pass filtering, windowing, feature extraction (relative band power and time-domain features), scaling and PCA, choosing k, evaluation with internal criteria, comparison with Hierarchical, DBSCAN and GMM, and parameter tuning. Every step saves its output as `.csv` in `results/`, and all figures are drawn from those files into `figures/`.

**Summary:** K-Means finds **k = 2** states (silhouette 0.344). One state (66% of the time) has low amplitude and more β/γ activity. The other (34%) has about 2.4× larger amplitude and is dominated by θ (69% of band power). The two states alternate in bursts during the first 47 s. The split is stable: the same grouping comes back with 10 random seeds, with Hierarchical clustering (ARI 0.84) and with other scalers (ARI 0.87–0.97).

---

## 1. Why clustering for behaviour analysis

Clustering finds groups of similar observations **without labels**. This matters for signals that describe how a system behaves over time:

| Signal | What clustering can reveal |
|---|---|
| **EEG** (brain) | Brain states such as relaxed, alert, drowsy, or artifact-contaminated periods, without someone marking every second by hand |
| **ECG** (heart) | Groups of normal and abnormal heartbeats, so rare beat shapes stand out |
| **Machines** | Normal operating modes versus unusual vibration or temperature patterns (early fault detection) |
| **Electric power** | Typical daily load profiles (weekday, weekend, peak), used for planning and spotting abnormal usage |

Labelling these signals is slow and needs experts. Clustering gives a first view of the structure in the data and shows which periods deserve a closer look.

## 2. Input data

| Item | Value |
|---|---|
| Source | Kaggle [`samnikolas/eeg-dataset`](https://www.kaggle.com/datasets/samnikolas/eeg-dataset), file `features_raw.csv` |
| Shape | 8,064 rows × 32 channels (plus one empty column) |
| Channels | International 10–20 system: Fp1, AF3, F3, … Cz, … O2 |
| Sampling rate | 128 Hz → 8,064 / 128 = **63 s** |
| Unit | µV |
| Labels | **None** |

The length (63 s = 3 s baseline + 60 s trial) and channel set match the pre-processed format of the DEAP dataset [1]. The Kaggle page does not confirm this, so it is treated only as a likely origin.

What the data check found (`load_data.py`, `results/data_overview.csv`):
- The header ends with an extra `,`, so pandas creates an empty column `Unnamed: 32`. It was removed.
- No missing values remain.
- Every channel has a mean close to 0 µV, as expected for EEG.
- Most channels have a std of 4–25 µV. **FC2** stands out (std 87.6 µV, values from −840 to +598 µV), followed by CP6 and PO4 (std ≈ 37 µV). These channels carry large artifacts.

<p align="center"><img src="figures/raw_signal.png" width="80%" alt="Raw EEG of Cz, Fp1 and FC2"></p>

## 3. Workflow

<p align="center"><img src="figures/flowchart.png" width="55%" alt="Workflow flowchart"></p>

```mermaid
flowchart TD
    A[features_raw.csv<br>32 ch · 128 Hz · 63 s] --> B[1. Load & explore<br>drop empty column, check NaN]
    B --> C[2.1 Band-pass filter 1–45 Hz]
    C --> D[2.2 Windowing<br>2 s window, 0.5 s step → 123 windows]
    D --> E[2.3–2.5 Feature extraction<br>5 band powers + 4 time features × 32 ch]
    E --> F[3. StandardScaler + PCA 95%]
    F --> G[3. Elbow + Silhouette → k]
    G --> H[K-Means<br>+ Hierarchical, DBSCAN, GMM]
    H --> I[4. Evaluation<br>SSE, Silhouette, DB, CH, profiles]
    I --> J[5. Fine-tuning + stability]
    J --> K[6. Figures & report]
```

## 4. Pre-processing

| Step | What was done | Why |
|---|---|---|
| Clean | Drop `Unnamed: 32` | Empty column caused by the trailing comma |
| Filter | Butterworth band-pass, order 4, 1–45 Hz, `filtfilt` | Keep the EEG range; `filtfilt` runs forward and backward so the signal is not shifted in time |
| Window | 2 s (256 rows), step 0.5 s (64 rows) | Turns one long recording into **123 samples**; overlap keeps short events whole (no overlap would give only 31) |
| Features | Per channel: relative power of δ (1–4), θ (4–8), α (8–13), β (13–30), γ (30–45 Hz) from Welch PSD; std, peak-to-peak, zero crossings, line length | Describe *what kind* of wave each window contains instead of comparing raw samples |
| Scale | `StandardScaler` | Features have very different units and ranges; K-Means uses distances |
| PCA | Keep 95% of variance: **288 → 31 components** | Remove redundancy between neighbouring channels |

**The filter barely changed the signal** (`results/filter_check.csv`): the std of every channel changed by −1.4% to +0.7%, because 99.4% of the power already lies between 4 and 45 Hz. The data were already filtered at the source. The large waves in FC2 are inside the EEG band, so filtering cannot remove them (red line below = what the filter removed: about ±5 µV above 45 Hz, plus an edge effect in the first 0.3 s). **Relative** band power handles this instead: each window's five band powers sum to 1, so a channel with huge amplitude does not get larger values.

<p align="center"><img src="figures/filter_compare.png" width="80%" alt="FC2 before and after filtering"></p>

## 5. Learning process

| Item | Setting |
|---|---|
| Algorithm | K-Means (`sklearn.cluster.KMeans`), `init="k-means++"`, `n_init=10`, `random_state=42` |
| Choosing k | k = 2 … 10; elbow on SSE and the highest silhouette |
| Comparison (from the lecture) | Agglomerative / Hierarchical (Ward), DBSCAN (eps chosen from the k-distance graph), Gaussian Mixture Model |
| Tuning | 3 scalers × k 2–6 × init (k-means++, random) × n_init (1, 10, 20) × max_iter (100, 300) = **180 runs**; stability over 10 seeds |

<p align="center"><img src="figures/elbow.png" width="65%" alt="Elbow and silhouette"></p>

SSE falls smoothly with no sharp elbow, so the silhouette decides: it is highest at **k = 2 (0.344)** and drops to 0.28 at k = 3–4 and below 0.23 from k = 5.

## 6. Evaluation

The worksheet suggests Accuracy, Precision, Recall and F1. **These need true labels, and this dataset has none**, so they cannot be computed. Instead, the clusters are judged with the internal criteria from the lecture, by agreement between algorithms, and by whether the clusters can be explained physiologically.

| Criterion | Meaning | Better |
|---|---|---|
| SSE | Sum of squared distances to the cluster centre (compactness) | Lower |
| Isolation | Minimum distance between cluster centres | Higher |
| Silhouette | How much closer a point is to its own cluster than to the next one (−1 to 1) | Higher |
| Davies–Bouldin | Average similarity between each cluster and its most similar one | Lower |
| Calinski–Harabasz | Between-cluster variance ÷ within-cluster variance | Higher |
| ARI | Agreement between two groupings (1 = identical, 0 = chance) | Higher |

## 7. Results

### 7.1 Algorithm comparison (k = 2, `results/evaluation.csv`)

| Algorithm | Clusters | Noise | Silhouette | Davies–Bouldin | Calinski–Harabasz | ARI vs K-Means |
|---|---|---|---|---|---|---|
| **K-Means** | 2 | 0% | **0.344** | **1.142** | **75.9** | 1.000 |
| Hierarchical (Ward) | 2 | 0% | 0.331 | 1.211 | 67.0 | 0.841 |
| DBSCAN (eps 12.2, min_samples 10) | 2 | 19.5% | 0.419* | 0.909* | 88.2* | 0.642 |
| GMM | 2 | 0% | 0.309 | 1.257 | 71.7 | 0.497 |

\* DBSCAN's scores are computed without its 24 noise points (19.5%). Leaving out the hardest points makes them look better, so they are not directly comparable. Among the methods that assign every window, K-Means scores best on all three criteria, and Hierarchical clustering finds almost the same split.

<p align="center"><img src="figures/cluster_pca.png" width="80%" alt="Clusters on PC1 and PC2"></p>

PC1 alone explains 48.9% of the variance, and the two K-Means clusters separate along it. GMM differs mainly on the upper arm of points (high PC2), which it joins to cluster 1.

### 7.2 What the two clusters mean (`results/cluster_profiles.csv`)

| | Cluster 0 | Cluster 1 |
|---|---|---|
| Windows (time share) | 81 (66%) | 42 (34%) |
| δ delta | 0.007 | 0.014 |
| θ theta | 0.358 | **0.688** |
| α alpha | **0.194** | 0.118 |
| β beta | **0.278** | 0.122 |
| γ gamma | **0.163** | 0.058 |
| std (µV) | 9.9 | **23.4** |
| peak-to-peak (µV) | 65 | **179** |
| zero crossings / 2 s | **71** | 50 |

<p align="center"><img src="figures/cluster_profiles.png" width="85%" alt="Cluster profiles"></p>

- **Cluster 0: low-amplitude, faster activity.** More α, β and γ, and more zero crossings. β/γ activity is linked with an alert, engaged state.
- **Cluster 1: high-amplitude, θ-dominated bursts.** Amplitude is about 2.4× larger across many channels, not only FC2. The features that separate the clusters most (`results/cluster_top_features.csv`) are the std and peak-to-peak of CP5, CP2, CP6, FC5, PO4, P4, O1 and C3.

Cluster 1 could be genuine θ bursts (for example drowsiness or deep relaxation) or residual artifacts such as eye or body movement, which also produce large, slow waves. **Without labels or an EOG channel the two cannot be told apart.** Either way, the clustering reliably flags these periods for a closer look, which is the purpose described in Section 1.

### 7.3 States over time (`results/cluster_segments.csv`)

<p align="center"><img src="figures/cluster_timeline.png" width="90%" alt="Cluster over time"></p>

The recording switches state 17 times. Up to about 47 s, θ bursts (cluster 1) of 3–5 s appear every few seconds, including the first 3 s (the likely baseline). After 47 s the signal stays in cluster 0 for the last 16 s. The θ curve (blue line) rises exactly in the windows labelled cluster 1, which confirms that the clusters follow a real change in the signal.

### 7.4 Fine-tuning (`results/tuning_*.csv`)

<p align="center"><img src="figures/tuning.png" width="85%" alt="Tuning results"></p>

| Scaler | Best k | Best silhouette at k = 2 | Cluster sizes at k = 2 | ARI vs main result |
|---|---|---|---|---|
| StandardScaler | 2 | 0.344 | 42 / 81 | 1.000 |
| MinMaxScaler | 2 | 0.393 | 41 / 82 | 0.967 |
| RobustScaler | 3–4 (0.324) | 0.315 | 46 / 77 | 0.872 |

| Stability (k = 2, 10 seeds) | Std of SSE | Worst ARI vs main result |
|---|---|---|
| k-means++, n_init = 1 | 206.4 | 0.52 |
| random, n_init = 1 | 203.3 | 0.52 |
| n_init = 10 or 20 (either init) | **0.0** | **1.00** |

- **The result does not depend on the scaler.** All three find almost the same two groups (ARI 0.87–0.97). Silhouette values from different scalers are computed in different feature spaces, so the higher MinMax value does not mean a better clustering.
- **n_init matters; init and max_iter do not.** With a single start, an unlucky seed can land in a worse solution (ARI 0.52). With 10 or more starts, every seed reaches the same solution. K-Means converges in about 5 iterations, so max_iter = 100 is already more than enough.
- The tuned setting is the same as the default used in Section 5 (k-means++, n_init = 10), so tuning confirms the main result rather than changing it.

## 8. Discussion

**Performance.** Two well-supported states were found. The silhouette (0.34) shows moderate, not sharp, separation, which is typical for EEG, where states change gradually. The split is reproduced by different algorithms, scalers and seeds.

**Limitations.**
- One subject and one 63 s trial; 123 overlapping windows are not independent samples.
- No labels, so accuracy cannot be measured and the meaning of each cluster is an interpretation.
- Artifacts (FC2, CP6, PO4) remain in the data. Artifact removal (for example ICA) or excluding these channels could change cluster 1.

**Applications.** Flagging artifact-contaminated or unusual segments before further analysis, tracking alertness or drowsiness over time, and giving experts a shortlist of periods to label.

## 9. Project structure

```
ML-02-Clustering/
├── config.py          # Shared settings: paths, FS, window, bands, k range
├── data.py            # Step 0: download features_raw.csv from Kaggle
├── load_data.py       # Step 1: load, clean, explore     → results/eeg_clean.csv
├── preprocess.py      # Step 2: filter, window, features → results/eeg_features.csv
├── k_mean.py          # Step 3: scaling, PCA, elbow, K-Means (+3 algorithms)
├── evaluation.py      # Step 4: internal metrics, cluster profiles, timeline
├── tune_kmean.py      # Step 5: grid search + stability
├── plot_result.py     # Step 6: all figures from results/*.csv
├── k_cluster_run.py   # Step 7: run steps 0–6 in order
├── requirements.txt
├── TODO.md            # Work checklist
├── results/           # All .csv outputs
└── figures/           # All .png figures
```

## 10. Installation and usage

**Get the code**
```bash
git clone https://github.com/Thathinon/Machine-Learning.git
cd Machine-Learning/ML-02-Clustering
```

**macOS / Linux**
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python k_cluster_run.py
```

**Windows (PowerShell)**
```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe k_cluster_run.py
```

`data.py` downloads the dataset with `kagglehub` on the first run. A Kaggle login may be needed; alternatively, download `features_raw.csv` from the Kaggle page and place it in this folder. The full run takes about 30 seconds. Each step can also be run on its own, for example `python k_mean.py`, as long as the earlier steps have produced their files.

**Tech stack:** Python 3.9 · NumPy · pandas · SciPy · scikit-learn · Matplotlib · kagglehub

## References

[1] S. Koelstra et al., "DEAP: A Database for Emotion Analysis Using Physiological Signals," *IEEE Transactions on Affective Computing*, vol. 3, no. 1, pp. 18–31, 2012.

[2] J. MacQueen, "Some methods for classification and analysis of multivariate observations," in *Proc. 5th Berkeley Symposium on Mathematical Statistics and Probability*, vol. 1, pp. 281–297, 1967.

[3] M. Ester, H.-P. Kriegel, J. Sander, and X. Xu, "A density-based algorithm for discovering clusters in large spatial databases with noise," in *Proc. KDD-96*, pp. 226–231, 1996.

[4] P. J. Rousseeuw, "Silhouettes: a graphical aid to the interpretation and validation of cluster analysis," *Journal of Computational and Applied Mathematics*, vol. 20, pp. 53–65, 1987.

[5] D. L. Davies and D. W. Bouldin, "A cluster separation measure," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. PAMI-1, no. 2, pp. 224–227, 1979.

[6] T. Caliński and J. Harabasz, "A dendrite method for cluster analysis," *Communications in Statistics*, vol. 3, no. 1, pp. 1–27, 1974.

[7] P. Welch, "The use of fast Fourier transform for the estimation of power spectra," *IEEE Transactions on Audio and Electroacoustics*, vol. 15, no. 2, pp. 70–73, 1967.

[8] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.
