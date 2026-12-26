"""Modul feature engineering (Bagian 4 dari ML_final_UTS.ipynb).

Menyediakan definisi fitur, pembuatan fitur turunan (Tahap C), penanda
imputasi, fungsi transformasi fitur (log1p dan winsorizing), serta penyusunan
tabel profil klaster. Semua fungsi menerima DataFrame dari pemanggil dan
mengembalikan salinan tanpa mengubah DataFrame asli.
"""

from typing import Iterable, Sequence, Tuple

import numpy as np
import pandas as pd

# Definisi kolom fitur, kolom log-transform, kolom profil, dan kolom tidak dipakai
FITUR = [
    "tc",
    "cres",
    "csor",
    "msw_pc",
    "sor",
    "organic",
    "paper",
    "glass",
    "plastic",
    "metal",
    "other",
]
KOL_LOG = ["tc", "cres", "csor", "msw_pc", "metal"]  # lima fitur ber-ekor panjang
PROFIL = [
    "name",
    "region",
    "province",
    "region_impute",
    "d_fee",
    "urb_rev",
    "geo",
    "isle",
    "sea",
    "size_class",
    "gap_flag",
    "flag_imputasi",
    "pop",
    "area",
    "gdp",
    "wage",
    "proads",
    "roads",
    "s_wteregio",
    "s_landfill",
]
TIDAK_DIPAKAI = [
    "wood",
    "texile",
    "raee",
    "finance",
    "wden",
    "msw",
    "msw_so",
    "msw_un",
    "fee",
    "sample",
]


def buat_fitur_turunan(dfp: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
    """Tahap C: fitur turunan dari data asli (aturan per baris, sebelum split).

    Membuat:
    - C1: ``msw_pc`` (kg per jiwa)
    - C2: ``gap_flag`` (1 jika msw - msw_so - msw_un > 1 kg)
    - C3: ``size_class`` ([0, 5.000), [5.000, 20.000), [20.000, inf))

    Parameters
    ----------
    dfp : pd.DataFrame
        Dataset setelah Tahap A dan B.
    verbose : bool, default=False
        Jika True, cetak ringkasan fitur turunan seperti di notebook.

    Returns
    -------
    pd.DataFrame
        Salinan ``dfp`` dengan tambahan kolom ``msw_pc``, ``gap_flag``, dan ``size_class``.
    """
    hasil = dfp.copy()

    # Tahap C1. Sampah per kapita (kg per jiwa)
    hasil["msw_pc"] = hasil["msw"] / hasil["pop"]

    # C2. Penanda selisih pelaporan: 1 jika msw - msw_so - msw_un > 1 kg
    hasil["gap_flag"] = ((hasil["msw"] - hasil["msw_so"] - hasil["msw_un"]) > 1).astype(int)

    # C3. Kategori ukuran kota: [0, 5.000), [5.000, 20.000), [20.000, inf)
    hasil["size_class"] = pd.cut(
        hasil["pop"],
        bins=[0, 5000, 20000, np.inf],
        labels=["kecil", "sedang", "besar"],
        right=False,
    )

    assert hasil["msw_pc"].notna().all() and np.isfinite(hasil["msw_pc"]).all()

    if verbose:
        print("msw_pc (kg/jiwa):")
        print(hasil["msw_pc"].describe().round(1).to_string())
        print(f"\ngap_flag = 1: {hasil['gap_flag'].sum():,} baris ({hasil['gap_flag'].mean():.1%})")
        print("\nsize_class:")
        print(hasil["size_class"].value_counts().to_string())

    return hasil


def tambah_flag_imputasi(dfp: pd.DataFrame) -> pd.DataFrame:
    """Tambahkan penanda ``flag_imputasi`` untuk baris yang ``organic``-nya kosong.

    Dihitung per baris sebelum split sehingga aman dari kebocoran data.
    """
    hasil = dfp.copy()
    hasil["flag_imputasi"] = hasil["organic"].isna().astype(int)
    return hasil


def siapkan_fitur_dan_meta(
    dfp: pd.DataFrame,
    fitur: Sequence[str] = FITUR,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Pisahkan matriks fitur sebelum imputasi (``X_pre``) dan kolom pengelompokan (``meta``)."""
    X_pre = dfp[list(fitur)].copy()
    meta = dfp[["province", "region_impute"]].copy()
    return X_pre, meta


def transformasi_log1p(
    X: pd.DataFrame,
    kol_log: Sequence[str] = KOL_LOG,
) -> pd.DataFrame:
    """Terapkan ``np.log1p`` pada kolom fitur ber-ekor panjang."""
    hasil = X.copy()
    kol = list(kol_log)
    hasil[kol] = np.log1p(hasil[kol])
    return hasil


def hitung_batas_winsor(
    X_log: pd.DataFrame,
    q: Iterable[float] = (0.01, 0.99),
) -> pd.DataFrame:
    """Hitung batas bawah dan batas atas winsorizing (P1 dan P99) dari data train."""
    batas = X_log.quantile(list(q)).T
    batas.columns = ["P1", "P99"]
    return batas


def terapkan_winsor(X_log: pd.DataFrame, batas: pd.DataFrame) -> pd.DataFrame:
    """Potong nilai di luar rentang ``[P1, P99]`` sesuai tabel ``batas``."""
    return X_log.clip(lower=batas["P1"], upper=batas["P99"], axis=1)


def bangun_profil(
    dfp: pd.DataFrame,
    X_train_imp: pd.DataFrame,
    X_test_imp: pd.DataFrame,
    fitur: Sequence[str] = FITUR,
    kolom_profil: Sequence[str] = PROFIL,
    tidak_dipakai: Sequence[str] = TIDAK_DIPAKAI,
) -> pd.DataFrame:
    """Susun tabel kolom penjelas (profiling) dan tambahkan ``csor_share``."""
    assert not set(fitur) & set(kolom_profil) and not set(fitur) & set(tidak_dipakai)
    profil = dfp[list(kolom_profil)].copy()
    imp_semua = pd.concat([X_train_imp, X_test_imp])
    profil["csor_share"] = (
        imp_semua["csor"] / (imp_semua["cres"] + imp_semua["csor"])
    ).reindex(profil.index)
    return profil



# ---------------------------------------------------------------------------
# Milestone 3 & 4: Feature Engineering (PraprosesSampahM3) dan Representasi (RepresentasiM4)
# (dipindahkan dari ML_final_M2_M3_M4_M5_rev_run.ipynb tanpa mengubah inti kode)
# ---------------------------------------------------------------------------

from pathlib import Path
from typing import Optional, Union

from sklearn.decomposition import NMF, PCA
from sklearn.preprocessing import MinMaxScaler, Normalizer, StandardScaler

# Konstanta Milestone 3
KOMP6_M3       = ["organic", "metal", "other", "paper", "glass", "plastic"]
KOL_IMPUTASI_M3 = KOMP6_M3 + ["cres", "csor", "tc", "sor"]
FITUR_ORIG_M3  = list(FITUR)   # 11 fitur original M1 & M2
FITUR_ENG_BARU = ["csor_share", "cost_per_kg", "overhead_ratio", "dry_recyclable_share"]
FITUR_ENG_ALL  = FITUR_ORIG_M3 + FITUR_ENG_BARU
KOL_LOG_ENG    = list(KOL_LOG) + ["cost_per_kg"]   # cost_per_kg rasio biaya/volume ber-ekor kanan

# Konstanta Milestone 4
FITUR_M3_TERPILIH = ["tc", "msw_pc", "sor", "organic", "paper", "glass", "other"]  # 7 fitur Exp C (5/5 fold identik di M3)
PCA_VAR_TARGET_M4 = 0.80           # ambang varians kumulatif representasi PCA Ortogonal
NMF_N_KOMPONEN_M4 = 4              # jumlah faktor laten aditif NMF (Biaya, Volume, Pemilahan/Organik, Daur Ulang)
REPRESENTASI_M4 = {
    "Rep A: Selected 7D (M3)":        "orig_7d",
    "Rep B1: PCA Ortogonal (>=80%)":  "pca_80",
    "Rep B2: L2-Normalized (Cosine)": "l2_norm",
    "Rep B3: NMF Factors (4D)":       "nmf_4d",
}


class PraprosesSampahM3:
    '''Ekstensi PraprosesSampah (Bagian 0.5) untuk Milestone 3:
    - mode_fe=False: identik 100% dengan PraprosesSampah (11 fitur original)
    - mode_fe=True : imputasi median bertingkat (fit train) -> 4 fitur domain -> log1p -> winsor P1-P99 -> z-score
    '''
    def __init__(self, mode_fe=False, min_prov=5, q=(0.01, 0.99)):
        self.mode_fe = mode_fe
        self.fitur_dasar = list(FITUR_ORIG_M3)
        self.fitur = list(FITUR_ENG_ALL if mode_fe else FITUR_ORIG_M3)
        self.kol_imputasi = list(KOL_IMPUTASI_M3)
        self.kol_log = list(KOL_LOG_ENG if mode_fe else KOL_LOG)
        self.min_prov, self.q = min_prov, q

    def _tambah_fitur_domain(self, X_imp):
        X = X_imp.copy()
        denom_biaya = (X["cres"] + X["csor"]).replace(0, np.nan)
        X["csor_share"] = (X["csor"] / denom_biaya).fillna(0.5)
        X["cost_per_kg"] = X["tc"] / X["msw_pc"].clip(lower=1e-6)
        X["overhead_ratio"] = ((X["tc"] - (X["cres"] + X["csor"])) / X["tc"].clip(lower=1e-6)).clip(lower=0.0, upper=1.0)
        X["dry_recyclable_share"] = X["paper"] + X["glass"] + X["plastic"] + X["metal"]
        return X[self.fitur]

    def fit(self, X, meta_df):
        m = meta_df.loc[X.index]
        self.med_prov_, self.med_reg_, self.med_nas_ = {}, {}, {}
        for k in self.kol_imputasi:
            st = X[k].groupby(m["province"]).agg(["median", "count"])
            self.med_prov_[k] = st.loc[st["count"] >= self.min_prov, "median"]
            self.med_reg_[k]  = X[k].groupby(m["region_impute"]).median()
            self.med_nas_[k]  = X[k].median()
        X_fe  = self.impute_dan_fe(X, meta_df)
        X_log = self._log(X_fe)
        self.batas_ = X_log.quantile(list(self.q)).T
        self.batas_.columns = ["P1", "P99"]
        self.scaler_ = StandardScaler().fit(self._winsor(X_log))
        return self

    def impute_dan_fe(self, X, meta_df):
        X = X[self.fitur_dasar].copy()
        m = meta_df.loc[X.index]
        for k in self.kol_imputasi:
            kosong = X[k].isna()
            if kosong.any():
                isi = m["province"].map(self.med_prov_[k])
                isi = isi.fillna(m["region_impute"].map(self.med_reg_[k])).fillna(self.med_nas_[k])
                X.loc[kosong, k] = isi[kosong]
        if self.mode_fe:
            return self._tambah_fitur_domain(X)
        return X[self.fitur]

    def _log(self, X):
        X = X.copy()
        X[self.kol_log] = np.log1p(X[self.kol_log].clip(lower=0.0))
        return X

    def _winsor(self, X):
        return X.clip(lower=self.batas_["P1"], upper=self.batas_["P99"], axis=1)

    def transform(self, X, meta_df):
        Xw = self._winsor(self._log(self.impute_dan_fe(X, meta_df)))
        return pd.DataFrame(self.scaler_.transform(Xw), index=X.index, columns=self.fitur)


def hitung_vif(df_num: pd.DataFrame) -> pd.Series:
    '''Menghitung Variance Inflation Factor (VIF) dari invers matriks korelasi.'''
    corr = df_num.corr().values
    inv_corr = np.linalg.pinv(corr)
    return pd.Series(np.diag(inv_corr), index=df_num.columns, name="VIF")


def jalankan_feature_engineering_m3(
    X_tr_raw_m3: pd.DataFrame,
    meta: pd.DataFrame,
    save_dir: Optional[Union[str, Path]] = None,
):
    """Bagian 15 (EXP-21): jalankan feature engineering 4 fitur domain M3, hitung dokumentasi & korelasi 15 fitur."""
    pp_eng_tr  = PraprosesSampahM3(mode_fe=True).fit(X_tr_raw_m3, meta)
    X_tr_eng_i = pp_eng_tr.impute_dan_fe(X_tr_raw_m3, meta)
    X_tr_eng_s = pp_eng_tr.transform(X_tr_raw_m3, meta)
    vif_eng    = hitung_vif(X_tr_eng_s)

    doc_fe = pd.DataFrame({
        "Rumus": [
            "csor / (cres + csor)",
            "tc / msw_pc",
            "clip((tc - (cres + csor)) / tc, 0, 1)",
            "paper + glass + plastic + metal",
        ],
        "log1p?": ["Tidak", "Ya", "Tidak", "Tidak"],
        "Min (asli)": X_tr_eng_i[FITUR_ENG_BARU].min().round(3).values,
        "Median (asli)": X_tr_eng_i[FITUR_ENG_BARU].median().round(3).values,
        "Max (asli)": X_tr_eng_i[FITUR_ENG_BARU].max().round(3).values,
        "Skew (sebelum PP)": X_tr_eng_i[FITUR_ENG_BARU].skew().round(2).values,
        "Skew (sesudah PP)": X_tr_eng_s[FITUR_ENG_BARU].skew().round(2).values,
        "VIF (dalam 15 fitur)": vif_eng[FITUR_ENG_BARU].round(2).values,
    }, index=FITUR_ENG_BARU).rename_axis("Fitur Baru")

    corr_15 = X_tr_eng_s.corr()
    if save_dir is not None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        doc_fe.to_csv(out_dir / "m3_feature_engineering_dokumentasi.csv")
        corr_15.to_csv(out_dir / "m3_korelasi_15_fitur.csv")

    print("=== Dokumentasi 4 Fitur Baru (Data Latih N = 3.450) ===")
    print(doc_fe.to_string())
    return pp_eng_tr, X_tr_eng_i, X_tr_eng_s, vif_eng, doc_fe, corr_15


class RepresentasiM4:
    '''Transformator representasi fitur anti-leakage untuk Milestone 4 (di-fit HANYA pada Xtr):
    - 'orig_7d': 7 fitur terpilih M3 (z-score, acuan Experiment A)
    - 'pca_80' : PCA Ortogonal dengan varians kumulatif >= 80% (padat, VIF=1.00)
    - 'l2_norm': Normalisasi L2 per kotamadya (geometri Cosine / profil arah relatif)
    - 'nmf_4d' : Non-Negative Matrix Factorization (4 faktor aditif pada skala Min-Max [0, 1])
    '''
    def __init__(self, mode="orig_7d", pca_var=PCA_VAR_TARGET_M4, nmf_k=NMF_N_KOMPONEN_M4, seed=42):
        self.mode = mode
        self.pca_var = pca_var
        self.nmf_k = nmf_k
        self.seed = seed

    def fit(self, X_df):
        self.cols_in_ = list(X_df.columns)
        X = np.asarray(X_df, dtype=float)
        if self.mode == "orig_7d":
            self.cols_out_ = list(self.cols_in_)
        elif self.mode == "pca_80":
            self.pca_ = PCA(n_components=self.pca_var, svd_solver="full", random_state=self.seed).fit(X)
            self.cols_out_ = [f"PC{i+1}" for i in range(self.pca_.n_components_)]
        elif self.mode == "l2_norm":
            self.norm_ = Normalizer(norm="l2").fit(X)
            self.cols_out_ = [f"{c}_l2" for c in self.cols_in_]
        elif self.mode == "nmf_4d":
            self.mm_ = MinMaxScaler().fit(X)
            X_nn = np.clip(self.mm_.transform(X), 0.0, None)
            self.nmf_ = NMF(
                n_components=self.nmf_k, init="nndsvda", max_iter=1000, random_state=self.seed
            ).fit(X_nn)
            self.cols_out_ = [f"NMF_{i+1}" for i in range(self.nmf_k)]
        else:
            raise ValueError(f"Mode representasi tidak dikenal: {self.mode}")
        return self

    def transform(self, X_df):
        X = np.asarray(X_df[self.cols_in_], dtype=float)
        if self.mode == "orig_7d":
            Z = X.copy()
        elif self.mode == "pca_80":
            Z = self.pca_.transform(X)
        elif self.mode == "l2_norm":
            Z = self.norm_.transform(X)
        elif self.mode == "nmf_4d":
            X_nn = np.clip(self.mm_.transform(X), 0.0, None)
            Z = self.nmf_.transform(X_nn)
        else:
            raise ValueError(self.mode)
        return pd.DataFrame(Z, index=X_df.index, columns=self.cols_out_)
