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
