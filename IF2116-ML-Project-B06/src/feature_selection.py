"""Modul feature selection unsupervised anti-leakage (Milestone 3 dari ML_final_M2_M3_M4_M5_rev_run.ipynb).

Dipindahkan dari Bagian 16 tanpa mengubah logika seleksi fitur. Dapat dipanggil ulang
oleh Milestone 3, Milestone 4, maupun eksperimen lainnya.
"""

from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler

try:
    from .data_preprocessing import SEED
    from .feature_engineering import FITUR_ENG_ALL, FITUR_ORIG_M3, hitung_vif
    from .models import N_INIT
except ImportError:
    from data_preprocessing import SEED
    from feature_engineering import FITUR_ENG_ALL, FITUR_ORIG_M3, hitung_vif
    from models import N_INIT

# Parameter Feature Selection Unsupervised (fit hanya pada 4 fold latih)
VAR_THRESH_MINMAX = 0.01     # ambang varians minimum pada skala Min-Max [0, 1]
CORR_THRESH_C     = 0.55     # ambang korelasi redundansi Exp C (dari 11 fitur original)
CORR_THRESH_D     = 0.60     # ambang korelasi redundansi Exp D (dari 15 fitur engineered)
TOP_K_C           = 7        # batas fitur ringkas Exp C (pengurangan ~36% dari 11 fitur)
TOP_K_D           = 8        # batas fitur ringkas Exp D (pengurangan ~47% dari 15 fitur)
N_REPEATS_INT_SEL = 10       # pengulangan internal permutation di dalam fold latih untuk ranking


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


def jalankan_feature_selection_m3(
    X_train_s: pd.DataFrame,
    X_tr_eng_s: pd.DataFrame,
    vif_orig: pd.Series,
    vif_eng: pd.Series,
    corr_thresh_c: float = CORR_THRESH_C,
    top_k_c: int = TOP_K_C,
    corr_thresh_d: float = CORR_THRESH_D,
    top_k_d: int = TOP_K_D,
    save_dir: Optional[Union[str, Path]] = None,
):
    """Bagian 16 (EXP-22): jalankan diagnostik seleksi fitur Exp C dan Exp D pada data latih penuh."""
    # Diagnostik seleksi pada data latih penuh (untuk dokumentasi fitur dipertahankan vs dihilangkan)
    sel_C_tr = SelektorFiturUnsupervised(corr_thresh=corr_thresh_c, top_k=top_k_c).fit(X_train_s)
    sel_D_tr = SelektorFiturUnsupervised(corr_thresh=corr_thresh_d, top_k=top_k_d).fit(X_tr_eng_s)

    vif_C = hitung_vif(X_train_s[sel_C_tr.selected_features_])
    vif_D = hitung_vif(X_tr_eng_s[sel_D_tr.selected_features_])

    print("=== Experiment C: Seleksi Unsupervised dari 11 Fitur Original (Data Latih) ===")
    print("  Dibuang Variance Threshold   :", sel_C_tr.dropped_var_)
    print("  Dibuang Korelasi (|r|>=0,55) :", sel_C_tr.dropped_corr_)
    print("  Dibuang Ranking Relevansi    :", sel_C_tr.dropped_rank_)
    print(f"  Fitur DIPERTAHANKAN ({len(sel_C_tr.selected_features_)}/{len(FITUR_ORIG_M3)}):", sel_C_tr.selected_features_)
    print(f"  VIF maks sebelum -> sesudah  : {vif_orig.max():.2f} -> {vif_C.max():.2f}")

    print("\n=== Experiment D: Seleksi Unsupervised dari 15 Fitur Engineered (Data Latih) ===")
    print("  Dibuang Variance Threshold   :", sel_D_tr.dropped_var_)
    print("  Dibuang Korelasi (|r|>=0,60) :", sel_D_tr.dropped_corr_)
    print("  Dibuang Ranking Relevansi    :", sel_D_tr.dropped_rank_)
    print(f"  Fitur DIPERTAHANKAN ({len(sel_D_tr.selected_features_)}/{len(FITUR_ENG_ALL)}):", sel_D_tr.selected_features_)
    print(f"  VIF maks sebelum -> sesudah  : {vif_eng.max():.2f} -> {vif_D.max():.2f}")

    # Dokumentasi fitur sebelum & sesudah perubahan
    dok_fitur = pd.DataFrame({
        "Fitur": FITUR_ENG_ALL,
        "Asal": ["Original" if c in FITUR_ORIG_M3 else "Engineered (M3)" for c in FITUR_ENG_ALL],
        "Exp A (Original)":   ["Ya" if c in FITUR_ORIG_M3 else "-" for c in FITUR_ENG_ALL],
        "Exp B (Engineered)": ["Ya" for _ in FITUR_ENG_ALL],
        "Exp C (Selected)":   ["Ya" if c in sel_C_tr.selected_features_ else ("Dihilangkan" if c in FITUR_ORIG_M3 else "-") for c in FITUR_ENG_ALL],
        "Exp D (Eng+Sel)":    ["Ya" if c in sel_D_tr.selected_features_ else "Dihilangkan" for c in FITUR_ENG_ALL],
    }).set_index("Fitur")

    # Perbandingan kompleksitas parameter model lintas kondisi fitur
    komp_rows = []
    for nama_k, n_d, vif_m in [
        ("Exp A: Original", len(FITUR_ORIG_M3), vif_orig.max()),
        ("Exp B: Engineered", len(FITUR_ENG_ALL), vif_eng.max()),
        ("Exp C: Selected", len(sel_C_tr.selected_features_), vif_C.max()),
        ("Exp D: Eng + Selected", len(sel_D_tr.selected_features_), vif_D.max()),
    ]:
        komp_rows.append({
            "Kondisi Fitur": nama_k,
            "Dimensi (d)": n_d,
            "VIF maks (train)": round(float(vif_m), 2),
            "Param K-Means (k=3)": 3 * n_d,
            "Param K-Means (k=2)": 2 * n_d,
            "Param GMM diag (k=2)": 2 * (2 * n_d) + 1,
        })
    tabel_komp = pd.DataFrame(komp_rows).set_index("Kondisi Fitur")

    if save_dir is not None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        dok_fitur.to_csv(out_dir / "m3_dokumentasi_fitur_sebelum_sesudah.csv")
        sel_C_tr.skor_relevansi_.assign(eksperimen="Exp C").to_csv(out_dir / "m3_seleksi_skor_relevansi_C.csv")
        sel_D_tr.skor_relevansi_.assign(eksperimen="Exp D").to_csv(out_dir / "m3_seleksi_skor_relevansi_D.csv")
        tabel_komp.to_csv(out_dir / "m3_kompleksitas_fitur.csv")

    print("\n=== Perbandingan Kompleksitas Model & VIF Lintas Kondisi Fitur ===")
    print(tabel_komp.to_string())
    return sel_C_tr, sel_D_tr, vif_C, vif_D, dok_fitur, tabel_komp
