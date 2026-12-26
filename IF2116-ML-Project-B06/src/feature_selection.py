"""Modul feature selection unsupervised (Milestone 3, dipakai juga oleh Milestone 4)."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler

# Konstanta seleksi fitur, sama dengan nilai di notebook
SEED = 42
N_INIT = 10
N_REPEATS_INT_SEL = 10
VAR_THRESH_MINMAX = 0.01

class SelektorFiturUnsupervised:
    '''Seleksi fitur unsupervised 3-tahap (di-fit HANYA pada fold latih Xtr):
    1) VarianceThreshold pada skala Min-Max [0, 1]
    2) Correlation-Based Redundancy Pruning iteratif (|r| >= corr_thresh)
    3) Unsupervised Relevance Ranking (PCA loading energy + internal K-Means permutation drop pada Xtr)
    '''
    def __init__(self, var_thresh=VAR_THRESH_MINMAX, corr_thresh=0.55, top_k=7, k_internal=2, seed=SEED):
        self.var_thresh = var_thresh
        self.corr_thresh = corr_thresh
        self.top_k = top_k
        self.k_internal = k_internal
        self.seed = seed

    def fit(self, X_df):
        cols = list(X_df.columns)

        # Tahap 1: Variance Threshold pada skala Min-Max [0, 1]
        X_mm = MinMaxScaler().fit_transform(X_df.values)
        vt   = VarianceThreshold(threshold=self.var_thresh).fit(X_mm)
        cols_vt = [c for c, keep in zip(cols, vt.get_support()) if keep]
        self.dropped_var_ = [c for c in cols if c not in cols_vt]

        # Tahap 2: Correlation-Based Redundancy Pruning iteratif
        cols_cur = list(cols_vt)
        dropped_corr = []
        while len(cols_cur) > 2:
            cmat = X_df[cols_cur].corr().abs()
            np.fill_diagonal(cmat.values, 0.0)
            max_r = cmat.values.max()
            if max_r < self.corr_thresh:
                break
            i_max, j_max = np.unravel_index(np.argmax(cmat.values), cmat.shape)
            f1, f2 = cols_cur[i_max], cols_cur[j_max]
            buang = f1 if cmat.loc[f1].mean() >= cmat.loc[f2].mean() else f2
            dropped_corr.append((buang, f1, f2, round(float(max_r), 3)))
            cols_cur.remove(buang)
        self.dropped_corr_ = dropped_corr

        # Tahap 3: Unsupervised Relevance Ranking (murni pada Xtr)
        X_sub = X_df[cols_cur]
        pca_s_obj = PCA(n_components=min(len(cols_cur), X_sub.shape[0]), random_state=self.seed).fit(X_sub)
        n_pc = int(np.searchsorted(np.cumsum(pca_s_obj.explained_variance_ratio_), 0.70) + 1)
        n_pc = min(max(n_pc, 2), len(cols_cur))
        pca_e = pd.Series((pca_s_obj.components_[:n_pc].T ** 2) @ pca_s_obj.explained_variance_ratio_[:n_pc], index=cols_cur)

        rng = np.random.default_rng(self.seed)
        km  = KMeans(n_clusters=self.k_internal, n_init=N_INIT, random_state=self.seed).fit(X_sub.values)
        sil0 = silhouette_score(X_sub.values, km.labels_)
        arr  = X_sub.values
        perm_d = {}
        for idx_c, col in enumerate(cols_cur):
            diffs = []
            for _ in range(N_REPEATS_INT_SEL):
                Xp = arr.copy()
                Xp[:, idx_c] = rng.permutation(Xp[:, idx_c])
                lp = km.predict(Xp)
                if len(np.unique(lp)) >= 2:
                    diffs.append(sil0 - silhouette_score(Xp, lp))
            perm_d[col] = float(np.mean(diffs)) if diffs else 0.0
        perm_s = pd.Series(perm_d)

        def norm01(s):
            r = s.max() - s.min()
            return (s - s.min()) / r if r > 1e-12 else s * 0 + 0.5

        skor_gab = 0.5 * norm01(pca_e) + 0.5 * norm01(perm_s)
        self.skor_relevansi_ = pd.DataFrame({
            "PCA_energy": pca_e,
            "Internal_ΔSil": perm_s,
            "Skor_relevansi": skor_gab,
        }).sort_values("Skor_relevansi", ascending=False)

        if self.top_k is not None and len(cols_cur) > self.top_k:
            terpilih = list(self.skor_relevansi_.index[:self.top_k])
            self.dropped_rank_ = [c for c in cols_cur if c not in terpilih]
        else:
            terpilih = list(self.skor_relevansi_.index)
            self.dropped_rank_ = []

        self.selected_features_ = [c for c in cols if c in terpilih]
        return self

    def transform(self, X_df):
        return X_df[self.selected_features_]