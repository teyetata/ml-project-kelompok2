"""Modul data preprocessing (Bagian 4 dari ML_final_UTS.ipynb).

Menyediakan seluruh tahapan preprocessing dari notebook:
- Tahap A: persiapan dan perbaikan data (``tahap_a_perbaikan_data``)
- Tahap B: pembuangan baris tidak valid (``tahap_b_buang_tidak_valid``)
- Split train/test dan fold CV stratified (``split_data``)
- Tahap D & E: imputasi median bertingkat, log1p, winsorizing, z-score
  melalui kelas ``PraprosesSampah`` dan fungsi ``buat_praproses``
- Diagnostik kebocoran & pemeriksaan hasil preprocessing
- Orkestrator end-to-end (``jalankan_preprocessing``)

Tidak ada dataset atau path file yang di-hardcode di modul ini; seluruh fungsi
menerima DataFrame dari pemanggil dan tidak mengubah DataFrame asli.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

try:
    from .feature_engineering import (
        FITUR,
        KOL_LOG,
        PROFIL,
        TIDAK_DIPAKAI,
        bangun_profil,
        buat_fitur_turunan,
        hitung_batas_winsor,
        siapkan_fitur_dan_meta,
        tambah_flag_imputasi,
        terapkan_winsor,
        transformasi_log1p,
    )
except ImportError:
    from feature_engineering import (
        FITUR,
        KOL_LOG,
        PROFIL,
        TIDAK_DIPAKAI,
        bangun_profil,
        buat_fitur_turunan,
        hitung_batas_winsor,
        siapkan_fitur_dan_meta,
        tambah_flag_imputasi,
        terapkan_winsor,
        transformasi_log1p,
    )

# Konstanta preprocessing sesuai Bagian 4 ML_final_UTS.ipynb
KOMP6 = ["organic", "metal", "other", "paper", "glass", "plastic"]
KOL_IMPUTASI = KOMP6 + ["cres", "csor", "tc", "sor"]  # tc dan sor ikut dicek; bila tidak kosong, tidak ada yang diisi
SEED = 42  # dipakai untuk split dan model; dicatat agar hasil bisa diulang
TEST_SIZE = 0.20
N_FOLD = 5


def tahap_a_perbaikan_data(
    df: pd.DataFrame,
    verbose: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Tahap A: persiapan dan perbaikan data pada salinan ``df``.

    Meliputi langkah A1 sampai A7 persis seperti pada Bagian 4.1 notebook.
    Catatan: langkah A4 (``urb_rev = 4 - urb``) tetap dipertahankan di sini
    agar urutan dan struktur keluaran Tahap A identik dengan notebook.
    """
    dfp = df.copy()
    catatan_pp: Dict[str, Any] = {}  # ringkasan angka penting tiap langkah

    # A1. istat sebagai ID/index (name tetap sebagai kolom label)
    assert dfp["istat"].is_unique, "istat harus unik"
    dfp = dfp.set_index("istat")

    # Kolom bilangan bulat yang punya nilai kosong -> Int64 (menerima NaN tanpa berubah jadi float)
    for k in ["isle", "sea", "urb"]:
        dfp[k] = dfp[k].astype("Int64")

    # A2. Seragamkan penulisan "piemonte" -> "Piemonte" (114 baris)
    m = dfp["region"] == "piemonte"
    catatan_pp["A2 baris 'piemonte' diseragamkan"] = int(m.sum())
    dfp.loc[m, "region"] = "Piemonte"

    # A3. region_impute: salinan region, Valle d'Aosta (1 baris) digabung ke Piemonte. Kolom region tidak diubah.
    assert (dfp["region"] == "Valle_d'Aosta").sum() == 1
    dfp["region_impute"] = dfp["region"].where(dfp["region"] != "Valle_d'Aosta", "Piemonte")
    catatan_pp["A3 jumlah region / region_impute"] = (
        f'{dfp["region"].nunique()} / {dfp["region_impute"].nunique()}'
    )

    # A4. urb_rev = 4 - urb (3 = paling urban). Kolom urb asli tetap disimpan.
    dfp["urb_rev"] = 4 - dfp["urb"]

    # A5. geo = 1,5 bukan kode sah -> 2 (3 baris di Marche dan Toscana)
    m = dfp["geo"] == 1.5
    assert m.sum() == 3
    catatan_pp["A5 geo 1,5 -> 2"] = dfp.loc[m, "region"].value_counts().to_dict()
    dfp.loc[m, "geo"] = 2

    # A6. Satuan msw_so San Pietro in Amantea (tercatat dalam ton) -> kg (x 1.000).
    # Micigliano tidak dikoreksi (barisnya dibuang di Tahap B).
    m = dfp["name"] == "San Pietro in Amantea"
    assert m.sum() == 1
    msw_so_lama = float(dfp.loc[m, "msw_so"].iloc[0])
    dfp.loc[m, "msw_so"] = dfp.loc[m, "msw_so"] * 1000
    cek_sor = 100 * float(dfp.loc[m, "msw_so"].iloc[0]) / float(dfp.loc[m, "msw"].iloc[0])
    catatan_pp["A6 msw_so San Pietro in Amantea"] = (
        f'{msw_so_lama} -> {msw_so_lama*1000:,.0f} kg; '
        f'100*msw_so/msw = {cek_sor:.3f}% vs sor = {float(dfp.loc[m, "sor"].iloc[0])}%'
    )

    # A7. roads dan proads Montenero Val Cocchiara (14.970 km untuk 558 jiwa) -> NaN; baris dipertahankan
    m = dfp["name"] == "Montenero Val Cocchiara"
    assert m.sum() == 1
    dfp.loc[m, ["roads", "proads"]] = np.nan

    if verbose:
        print("Tahap A selesai. Bentuk data:", dfp.shape)
        for k, v in catatan_pp.items():
            print(f"  {k}: {v}")

    return dfp, catatan_pp


def tahap_b_buang_tidak_valid(
    dfp: pd.DataFrame,
    komp6: Sequence[str] = KOMP6,
    verbose: bool = False,
) -> pd.DataFrame:
    """Tahap B: pembuangan baris tidak valid sebelum imputasi.

    - B1: baris dengan ``tc - (cres + csor) < -1`` (Portofino dan Rivisondoli).
    - B2: baris dengan ``>= 3`` dari 6 kolom komposisi kosong (26 baris, termasuk Micigliano).
    """
    hasil = dfp.copy()

    # Tahap B1. tc lebih kecil dari cres + csor (selisih negatif besar: Portofino -823, Rivisondoli -651)
    selisih_biaya = hasil["tc"] - (hasil["cres"] + hasil["csor"])
    m_biaya = selisih_biaya < -1  # selisih sekitar -0,01 dianggap pembulatan dan dibiarkan
    if verbose:
        print(
            hasil.loc[m_biaya, ["name", "province", "tc", "cres", "csor"]].assign(
                selisih=selisih_biaya[m_biaya].round(2)
            )
        )
    assert m_biaya.sum() == 2 and set(hasil.loc[m_biaya, "name"]) == {"Portofino", "Rivisondoli"}
    n_awal = len(hasil)
    hasil = hasil.loc[~m_biaya].copy()

    # Tahap B2. >= 3 dari 6 kolom komposisi kosong (26 baris, termasuk Micigliano)
    m_komp = hasil[list(komp6)].isna().sum(axis=1) >= 3
    assert m_komp.sum() == 26 and "Micigliano" in set(hasil.loc[m_komp, "name"])
    hasil = hasil.loc[~m_komp].copy()

    if verbose:
        print(
            f"\nBaris awal {n_awal:,} -> dibuang {int(m_biaya.sum())} (biaya tidak valid) "
            f"+ {int(m_komp.sum())} (komposisi kosong) -> sisa {len(hasil):,} baris"
        )
    assert len(hasil) == 4313

    return hasil


def evaluasi_keseimbangan_split(
    dfp: pd.DataFrame,
    idx_train: pd.Index,
    idx_test: pd.Index,
) -> Tuple[pd.DataFrame, float]:
    """Hitung tabel perbandingan keseimbangan train/test dan selisih proporsi region terbesar."""

    def ringkas_split(i: pd.Index) -> list:
        return [
            dfp.loc[i, "d_fee"].mean(),
            dfp.loc[i, "sea"].mean(),
            dfp.loc[i, "isle"].mean(),
            dfp.loc[i, "pop"].median(),
            dfp.loc[i, "tc"].median(),
            dfp.loc[i, "sor"].median(),
        ]

    cek = pd.DataFrame(
        {"train": ringkas_split(idx_train), "test": ringkas_split(idx_test)},
        index=[
            "proporsi PAYT (d_fee)",
            "proporsi pantai (sea)",
            "proporsi pulau (isle)",
            "median pop",
            "median tc",
            "median sor",
        ],
    )
    selisih_region = float(
        (
            dfp.loc[idx_train, "region_impute"].value_counts(normalize=True)
            - dfp.loc[idx_test, "region_impute"].value_counts(normalize=True)
        )
        .abs()
        .max()
    )
    return cek, selisih_region


def split_data(
    dfp: pd.DataFrame,
    test_size: float = TEST_SIZE,
    n_fold: int = N_FOLD,
    seed: int = SEED,
    output_dir: Optional[Union[str, Path]] = None,
    verbose: bool = False,
) -> Tuple[pd.Index, pd.Index, pd.Series]:
    """Split hold-out train/test dan fold k-fold di dalam train, stratified menurut ``region_impute``.

    File ``baseline_split_istat.csv`` dan ``baseline_folds_istat.csv`` hanya
    disimpan jika ``output_dir`` diberikan secara eksplisit.
    """
    semua = np.array(dfp.index)
    idx_train, idx_test = train_test_split(
        semua,
        test_size=test_size,
        random_state=seed,
        shuffle=True,
        stratify=dfp["region_impute"],
    )
    idx_train = pd.Index(np.sort(idx_train), name="istat")
    idx_test = pd.Index(np.sort(idx_test), name="istat")

    assert len(idx_train.intersection(idx_test)) == 0  # tidak ada baris yang muncul di keduanya
    assert len(idx_train) + len(idx_test) == len(dfp)  # tidak ada baris yang hilang

    # Fold k-fold di DALAM train (stratified menurut region_impute), dibekukan
    skf = StratifiedKFold(n_splits=n_fold, shuffle=True, random_state=seed)
    fold_id = pd.Series(-1, index=idx_train, name="fold")
    for f, (_, i_va) in enumerate(
        skf.split(np.zeros(len(idx_train)), dfp.loc[idx_train, "region_impute"])
    ):
        fold_id.iloc[i_va] = f
    assert (fold_id >= 0).all() and fold_id.nunique() == n_fold

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        pd.concat(
            [pd.Series("train", index=idx_train), pd.Series("test", index=idx_test)]
        ).rename("subset").to_csv(out / "baseline_split_istat.csv", header=True)
        fold_id.to_csv(out / "baseline_folds_istat.csv", header=True)

    if verbose:
        print(f"Train: {len(idx_train):,} baris | Test: {len(idx_test):,} baris | seed split = {seed}")
        print(f"Fold di dalam train ({n_fold}-fold): ukuran per fold = {fold_id.value_counts().sort_index().tolist()}")
        cek, selisih_region = evaluasi_keseimbangan_split(dfp, idx_train, idx_test)
        print()
        print(cek.round(3).to_string())
        print(f"\nSelisih proporsi region terbesar antara train dan test: {selisih_region:.4f}")

    return idx_train, idx_test, fold_id


class PraprosesSampah:
    """Imputasi bertingkat -> log1p -> winsorizing -> z-score.

    Semua parameter dihitung dari data yang diberikan ke ``fit()``, lalu dipakai
    ulang oleh ``transform()``.
    """

    def __init__(
        self,
        fitur: Sequence[str],
        kol_imputasi: Sequence[str],
        kol_log: Sequence[str],
        min_prov: int = 5,
        q: Tuple[float, float] = (0.01, 0.99),
    ):
        self.fitur = list(fitur)
        self.kol_imputasi = list(kol_imputasi)
        self.kol_log = list(kol_log)
        self.min_prov = min_prov
        self.q = q

    def fit(self, X: pd.DataFrame, meta: pd.DataFrame) -> "PraprosesSampah":
        m = meta.loc[X.index]
        self.med_prov_, self.med_reg_, self.med_nas_ = {}, {}, {}
        for k in self.kol_imputasi:
            st = X[k].groupby(m["province"]).agg(["median", "count"])
            self.med_prov_[k] = st.loc[st["count"] >= self.min_prov, "median"]  # provinsi dengan minimal 5 nilai terisi
            self.med_reg_[k] = X[k].groupby(m["region_impute"]).median()
            self.med_nas_[k] = X[k].median()
        X_log = self._log(self.impute(X, meta))
        self.batas_ = hitung_batas_winsor(X_log, self.q)
        self.scaler_ = StandardScaler().fit(self._winsor(X_log))
        return self

    def impute(self, X: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
        X_out, m = X.copy(), meta.loc[X.index]
        for k in self.kol_imputasi:
            kosong = X_out[k].isna()
            if kosong.any():
                isi = m["province"].map(self.med_prov_[k])
                isi = isi.fillna(m["region_impute"].map(self.med_reg_[k])).fillna(self.med_nas_[k])
                X_out.loc[kosong, k] = isi[kosong]
        return X_out

    def sumber_imputasi(self, X: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
        m, hasil = meta.loc[X.index], {}
        for k in self.kol_imputasi:
            kosong = X[k].isna()
            dari_prov = kosong & m["province"].map(self.med_prov_[k]).notna()
            dari_reg = kosong & ~dari_prov & m["region_impute"].map(self.med_reg_[k]).notna()
            hasil[k] = {
                "diimputasi": int(kosong.sum()),
                "dari provinsi": int(dari_prov.sum()),
                "dari region_impute": int(dari_reg.sum()),
                "dari nasional": int((kosong & ~dari_prov & ~dari_reg).sum()),
            }
        return pd.DataFrame(hasil).T

    def _log(self, X: pd.DataFrame) -> pd.DataFrame:
        return transformasi_log1p(X, self.kol_log)

    def _winsor(self, X: pd.DataFrame) -> pd.DataFrame:
        return terapkan_winsor(X, self.batas_)

    def transform(self, X: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
        Xw = self._winsor(self._log(self.impute(X, meta)))
        return pd.DataFrame(self.scaler_.transform(Xw), index=X.index, columns=self.fitur)


def buat_praproses(
    fitur: Sequence[str] = FITUR,
    kol_imputasi: Sequence[str] = KOL_IMPUTASI,
    kol_log: Sequence[str] = KOL_LOG,
    min_prov: int = 5,
    q: Tuple[float, float] = (0.01, 0.99),
) -> PraprosesSampah:
    """Bangun objek ``PraprosesSampah`` dengan konfigurasi default sesuai Bagian 4 notebook."""
    return PraprosesSampah(fitur, kol_imputasi, kol_log, min_prov=min_prov, q=q)


def bandingkan_fit_train_vs_semua(
    pp: PraprosesSampah,
    X_pre: pd.DataFrame,
    meta: pd.DataFrame,
    X_train_s: pd.DataFrame,
    X_test_s: pd.DataFrame,
    fitur: Sequence[str] = FITUR,
    kol_imputasi: Sequence[str] = KOL_IMPUTASI,
    kol_log: Sequence[str] = KOL_LOG,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Diagnostik Bagian 4.5: bandingkan parameter fit-train vs fit-seluruh-data (hanya diagnostik)."""
    fitur_list = list(fitur)
    pp_semua = buat_praproses(fitur_list, kol_imputasi, kol_log).fit(X_pre, meta)
    sd = pd.Series(pp_semua.scaler_.scale_, index=fitur_list)
    beda = pd.DataFrame(
        {
            "selisih mean": (
                pd.Series(pp.scaler_.mean_, index=fitur_list)
                - pd.Series(pp_semua.scaler_.mean_, index=fitur_list)
            )
            / sd,
            "rasio std": pd.Series(pp.scaler_.scale_, index=fitur_list) / sd,
            "selisih P1": (pp.batas_["P1"] - pp_semua.batas_["P1"]) / sd,
            "selisih P99": (pp.batas_["P99"] - pp_semua.batas_["P99"]) / sd,
        }
    )
    rentang = pd.DataFrame(
        {
            "train_min": X_train_s.min(),
            "train_max": X_train_s.max(),
            "test_min": X_test_s.min(),
            "test_max": X_test_s.max(),
        }
    )
    return beda, rentang


def periksa_hasil_preprocessing(
    X_train_s: pd.DataFrame,
    X_test_s: pd.DataFrame,
    X_train_imp: pd.DataFrame,
    profil: pd.DataFrame,
    dfp: pd.DataFrame,
    idx_train: pd.Index,
    idx_test: pd.Index,
    pp: PraprosesSampah,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Bagian 4.6: validasi akhir dan ringkasan skewness, korelasi, serta statistik z-score."""
    assert X_train_s.shape == (len(idx_train), 11) and X_test_s.shape == (len(idx_test), 11)
    assert X_train_s.isna().sum().sum() == 0 and X_test_s.isna().sum().sum() == 0
    assert X_train_s.index.is_unique and X_test_s.index.is_unique
    # Standardisasi dihitung dari train, jadi mean 0 dan std 1 hanya berlaku pada TRAIN
    assert np.allclose(X_train_s.mean(), 0, atol=1e-9) and np.allclose(
        X_train_s.std(ddof=0), 1, atol=1e-9
    )

    skew_tabel = pd.DataFrame(
        {
            "sebelum (train)": X_train_imp.skew(),
            "setelah log1p": pp._log(X_train_imp).skew(),
            "setelah winsorizing": pp._winsor(pp._log(X_train_imp)).skew(),
        }
    ).round(2)

    kor = X_train_s.corr().where(np.triu(np.ones((11, 11), dtype=bool), k=1)).stack()
    kor = kor[kor.abs() >= 0.6].sort_values(key=abs, ascending=False).round(2)

    ringkasan_zscore = X_train_s.describe().loc[["mean", "std", "min", "max"]].round(2)

    if verbose:
        print(f"X_train_s : {X_train_s.shape[0]:,} baris x {X_train_s.shape[1]} fitur, tanpa nilai kosong")
        print(f"X_test_s  : {X_test_s.shape[0]:,} baris x {X_test_s.shape[1]} fitur, tanpa nilai kosong")
        print(f"profil    : {profil.shape[0]:,} baris x {profil.shape[1]} kolom")
        print(f"dfp       : {dfp.shape[0]:,} baris x {dfp.shape[1]} kolom (belum diimputasi)\n")
        print("Skewness per fitur (data train):")
        print(skew_tabel.to_string())
        print("\nKorelasi antarfitur terbesar (|r| >= 0.6), setelah transformasi (train):")
        print(kor.to_string() if len(kor) else "  tidak ada pasangan fitur dengan |r| >= 0.6")
        print("\nRingkasan z-score train (mean harus 0, std harus 1):")
        print(ringkasan_zscore.to_string())

    return {
        "skew_tabel": skew_tabel,
        "korelasi_tinggi": kor,
        "ringkasan_zscore": ringkasan_zscore,
    }


def jalankan_preprocessing(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    n_fold: int = N_FOLD,
    seed: int = SEED,
    output_dir: Optional[Union[str, Path]] = None,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Jalankan seluruh Bagian 4 (Tahap A sampai 4.6) dari DataFrame mentah ``df``.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset mentah (``public_data_waste_fee.csv``) yang dimuat oleh pemanggil.
    test_size : float, default=0.20
        Proporsi data test.
    n_fold : int, default=5
        Jumlah fold stratified cross-validation di dalam train.
    seed : int, default=42
        Random seed untuk split dan k-fold.
    output_dir : str or Path, optional
        Jika diisi, simpan ``baseline_split_istat.csv`` dan ``baseline_folds_istat.csv``
        ke direktori tersebut.
    verbose : bool, default=False
        Jika True, cetak ringkasan setiap tahap seperti di notebook.

    Returns
    -------
    dict
        Kumpulan seluruh keluaran Bagian 4: ``dfp``, ``catatan_pp``, ``X_pre``,
        ``meta``, ``idx_train``, ``idx_test``, ``fold_id``, ``pp``,
        ``X_train_imp``, ``X_test_imp``, ``X_train_s``, ``X_test_s``, dan ``profil``.
    """
    # 4.1 Tahap A: persiapan dan perbaikan data
    dfp, catatan_pp = tahap_a_perbaikan_data(df, verbose=verbose)

    # 4.2 Tahap B: pembuangan baris tidak valid
    dfp = tahap_b_buang_tidak_valid(dfp, KOMP6, verbose=verbose)

    # 4.3 Tahap C: fitur turunan dari data asli
    dfp = buat_fitur_turunan(dfp, verbose=verbose)

    # 4.4 Siapkan fitur & meta, flag imputasi, lalu split train/test & k-fold
    X_pre, meta = siapkan_fitur_dan_meta(dfp, FITUR)
    dfp = tambah_flag_imputasi(dfp)
    idx_train, idx_test, fold_id = split_data(
        dfp,
        test_size=test_size,
        n_fold=n_fold,
        seed=seed,
        output_dir=output_dir,
        verbose=verbose,
    )

    # 4.5 Tahap D dan E: fit HANYA pada train, lalu transform train dan test
    pp = buat_praproses(FITUR, KOL_IMPUTASI, KOL_LOG).fit(X_pre.loc[idx_train], meta)
    X_train_imp = pp.impute(X_pre.loc[idx_train], meta)
    X_test_imp = pp.impute(X_pre.loc[idx_test], meta)
    X_train_s = pp.transform(X_pre.loc[idx_train], meta)
    X_test_s = pp.transform(X_pre.loc[idx_test], meta)

    assert X_train_imp[FITUR].isna().sum().sum() == 0 and X_test_imp[FITUR].isna().sum().sum() == 0
    assert (X_train_imp >= 0).all().all() and (X_test_imp >= 0).all().all()

    if verbose:
        print("\nJumlah nilai yang diimputasi per kolom (median dari data TRAIN):")
        print("\nTrain:")
        print(pp.sumber_imputasi(X_pre.loc[idx_train], meta).to_string())
        print("\nTest:")
        print(pp.sumber_imputasi(X_pre.loc[idx_test], meta).to_string())
        print()

    # Tabel kolom penjelas (profiling), tidak masuk perhitungan jarak
    profil = bangun_profil(
        dfp,
        X_train_imp,
        X_test_imp,
        fitur=FITUR,
        kolom_profil=PROFIL,
        tidak_dipakai=TIDAK_DIPAKAI,
    )

    # 4.6 Pemeriksaan hasil preprocessing
    periksa_hasil_preprocessing(
        X_train_s,
        X_test_s,
        X_train_imp,
        profil,
        dfp,
        idx_train,
        idx_test,
        pp,
        verbose=verbose,
    )

    return {
        "dfp": dfp,
        "catatan_pp": catatan_pp,
        "X_pre": X_pre,
        "meta": meta,
        "idx_train": idx_train,
        "idx_test": idx_test,
        "fold_id": fold_id,
        "pp": pp,
        "X_train_imp": X_train_imp,
        "X_test_imp": X_test_imp,
        "X_train_s": X_train_s,
        "X_test_s": X_test_s,
        "profil": profil,
    }
