"""Modul evaluasi model clustering baseline (Bagian 5 dari ML_final_UTS.ipynb).

Berisi logika evaluasi asli dari notebook yang dibungkus menjadi fungsi agar
dapat dipanggil dari notebook maupun skrip lain, sekaligus mendukung penyimpanan
otomatis tabel hasil evaluasi ke ``results/tables/baseline/``.
"""

from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
)

try:
    from .data_preprocessing import N_FOLD, SEED, buat_praproses
except ImportError:
    from data_preprocessing import N_FOLD, SEED, buat_praproses

PathLike = Union[str, Path]


def _simpan_tabel(
    df: Union[pd.DataFrame, pd.Series],
    save_dir: Optional[PathLike],
    filename: str,
) -> Optional[Path]:
    """Simpan DataFrame/Series ke ``save_dir/filename`` bila ``save_dir`` diberikan."""
    if save_dir is None:
        return None
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename
    df.to_csv(out_path)
    return out_path


def metrik_internal(X: pd.DataFrame, lab: Sequence[int]) -> Dict[str, float]:
    """Hitung metrik internal clustering (persis seperti Bagian 5.3 notebook)."""
    s = silhouette_samples(X, lab)
    return {
        "silhouette": s.mean(),
        "% sampel silhouette < 0": 100 * (s < 0).mean(),
        "davies_bouldin": davies_bouldin_score(X, lab),
        "calinski_harabasz": calinski_harabasz_score(X, lab),
    }


def evaluasi_metrik_internal(
    X_train_s: pd.DataFrame,
    lab_train: pd.Series,
    inertia: float,
    k: int,
    save_dir: Optional[PathLike] = None,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """Bagian 5.3 (sel 1): metrik internal model pada data train."""
    m_train = metrik_internal(X_train_s, lab_train)
    m_train["SSE per sampel"] = inertia / len(X_train_s)

    # CH bergantung pada n; rasio sebaran antar/dalam cluster (B/W) = CH * (k-1) / (n-k) tidak bergantung pada n
    m_train["rasio antar/dalam (B/W)"] = (
        m_train["calinski_harabasz"] * (k - 1) / (len(X_train_s) - k)
    )

    tabel_metrik = pd.DataFrame({"train (dalam-sampel)": m_train})
    tabel_metrik["arah"] = [
        "tinggi lebih baik",
        "rendah lebih baik",
        "rendah lebih baik",
        "tinggi lebih baik",
        "rendah lebih baik",
        "tinggi lebih baik",
    ]
    print(tabel_metrik.round(3).to_string())

    _simpan_tabel(tabel_metrik, save_dir, "metrik_internal_train.csv")
    return m_train, tabel_metrik


def evaluasi_per_cluster(
    X_train_s: pd.DataFrame,
    lab_train: pd.Series,
    pusat: pd.DataFrame,
    save_dir: Optional[PathLike] = None,
) -> Tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Bagian 5.3 (sel 2): rincian ukuran/silhouette per cluster dan jarak antar centroid."""
    # Rincian per cluster pada train: ukuran dan kualitas pemisahan tiap cluster
    s_train = silhouette_samples(X_train_s, lab_train)
    per_cluster = pd.DataFrame({
        "n_train": lab_train.value_counts().sort_index(),
        "silhouette_rata2": pd.Series(s_train, index=lab_train.index).groupby(lab_train).mean(),
        "% silhouette < 0": pd.Series(s_train < 0, index=lab_train.index).groupby(lab_train).mean() * 100,
    })
    print(per_cluster.round(3).to_string())

    # Jarak antar centroid (skala z-score): seberapa berjauhan cluster satu sama lain
    jarak_pusat = pd.DataFrame(squareform(pdist(pusat.values)), index=pusat.index, columns=pusat.index)
    print("\nJarak antar centroid:")
    print(jarak_pusat.round(2).to_string())

    _simpan_tabel(per_cluster, save_dir, "per_cluster_train.csv")
    _simpan_tabel(jarak_pusat, save_dir, "jarak_antar_centroid.csv")
    return s_train, per_cluster, jarak_pusat


def cv_internal(
    buat_model: Callable[[], Any],
    X_pre: pd.DataFrame,
    meta: pd.DataFrame,
    fold_id: pd.Series,
    n_fold: int = N_FOLD,
    k: Optional[int] = None,
) -> pd.DataFrame:
    """CV di dalam train. Preprocessing di-fit ulang pada tiap fold pelatihan.

    buat_model: fungsi tanpa argumen yang mengembalikan estimator dengan fit() dan predict().
    """
    baris = []
    for f in range(n_fold):
        i_va = fold_id.index[fold_id == f]
        i_tr = fold_id.index[fold_id != f]
        pp_f = buat_praproses().fit(X_pre.loc[i_tr], meta)
        Xtr, Xva = pp_f.transform(X_pre.loc[i_tr], meta), pp_f.transform(X_pre.loc[i_va], meta)
        model = buat_model().fit(Xtr)
        lab_tr, lab_va = model.predict(Xtr), model.predict(Xva)
        kk = len(np.unique(lab_va)) if k is None else k
        m = metrik_internal(Xva, lab_va)
        m["rasio antar/dalam (B/W)"] = m["calinski_harabasz"] * (kk - 1) / (len(Xva) - kk)
        m["silhouette (fold latih)"] = silhouette_samples(Xtr, lab_tr).mean()
        baris.append({"fold": f, "n_latih": len(Xtr), "n_validasi": len(Xva), **m})
    return pd.DataFrame(baris).set_index("fold")


def evaluasi_cv_internal(
    buat_model: Callable[[], Any],
    X_pre: pd.DataFrame,
    meta: pd.DataFrame,
    fold_id: pd.Series,
    m_train: Dict[str, float],
    n_fold: int = N_FOLD,
    k: Optional[int] = None,
    save_dir: Optional[PathLike] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Bagian 5.4: jalankan dan cetak hasil cross-validation di dalam train."""
    cv_hasil = cv_internal(buat_model, X_pre, meta, fold_id, n_fold=n_fold, k=k)
    kolom_cv = [
        "silhouette",
        "% sampel silhouette < 0",
        "davies_bouldin",
        "rasio antar/dalam (B/W)",
        "silhouette (fold latih)",
    ]

    print("Metrik pada fold validasi:")
    print(cv_hasil[["n_latih", "n_validasi"] + kolom_cv].round(3).to_string())

    ringkas_cv = pd.DataFrame({
        "rata-rata": cv_hasil[kolom_cv].mean(),
        "std antar-fold": cv_hasil[kolom_cv].std(ddof=1),
        "min": cv_hasil[kolom_cv].min(),
        "max": cv_hasil[kolom_cv].max(),
    })
    print("\nRingkasan 5-fold CV (rata-rata dan sebaran antar-fold):")
    print(ringkas_cv.round(3).to_string())
    print(f"\nPembanding: silhouette train penuh (dalam-sampel) = {m_train['silhouette']:.3f}")

    _simpan_tabel(cv_hasil, save_dir, "cv_per_fold.csv")
    _simpan_tabel(ringkas_cv, save_dir, "cv_ringkasan.csv")
    return cv_hasil, ringkas_cv


def evaluasi_stabilitas(
    buat_model: Callable[..., Any],
    X_train_s: pd.DataFrame,
    lab_train: pd.Series,
    m_train: Dict[str, float],
    seed: int = SEED,
    save_dir: Optional[PathLike] = None,
) -> Tuple[list, list, list, pd.DataFrame]:
    """Bagian 5.5: stabilitas terhadap seed inisialisasi dan subsampel 80% data train."""
    # (1) Stabilitas terhadap seed inisialisasi
    ari_seed, sil_seed = [], []
    for s in range(1000, 1020):
        lab_s = buat_model(random_state=s).fit_predict(X_train_s)
        ari_seed.append(adjusted_rand_score(lab_train, lab_s))
        sil_seed.append(silhouette_samples(X_train_s, lab_s).mean())

    # (2) Stabilitas terhadap subsampel 80% data train
    rng = np.random.default_rng(seed)
    ari_sub = []
    for _ in range(20):
        pilih = rng.choice(len(X_train_s), size=int(0.8 * len(X_train_s)), replace=False)
        km = buat_model().fit(X_train_s.iloc[pilih])
        ari_sub.append(adjusted_rand_score(lab_train, km.predict(X_train_s)))

    stab = pd.DataFrame({
        "ARI vs baseline: seed berbeda": pd.Series(ari_seed).describe()[["mean", "min", "max"]],
        "ARI vs baseline: subsampel 80%": pd.Series(ari_sub).describe()[["mean", "min", "max"]],
    })
    print(stab.round(3).to_string())
    print(
        f"\nSilhouette train lintas 20 seed: min {min(sil_seed):.3f} | "
        f"max {max(sil_seed):.3f} | baseline {m_train['silhouette']:.3f}"
    )

    _simpan_tabel(stab, save_dir, "stabilitas_ari.csv")
    return ari_seed, sil_seed, ari_sub, stab


def evaluasi_karakteristik_cluster(
    pusat: pd.DataFrame,
    X_train_imp: pd.DataFrame,
    lab_train: pd.Series,
    dfp: pd.DataFrame,
    idx_train: pd.Index,
    save_dir: Optional[PathLike] = None,
) -> pd.DataFrame:
    """Bagian 5.6 (tabel): centroid z-score dan median fitur satuan asli per cluster."""
    print("Centroid (skala z-score; positif = di atas rata-rata train):")
    print(pusat.round(2).to_string())

    print("\nMedian tiap fitur menurut cluster (satuan asli, setelah imputasi, data train):")
    med_asli = X_train_imp.groupby(lab_train).median()
    med_asli["csor_share"] = (
        X_train_imp["csor"] / (X_train_imp["cres"] + X_train_imp["csor"])
    ).groupby(lab_train).median()
    med_asli["pop"] = dfp.loc[idx_train, "pop"].groupby(lab_train).median()
    print(med_asli.round(2).to_string())

    _simpan_tabel(pusat, save_dir, "centroid_zscore.csv")
    _simpan_tabel(med_asli, save_dir, "median_fitur_per_cluster.csv")
    return med_asli


def evaluasi_variabel_penjelas(
    profil: pd.DataFrame,
    idx_train: pd.Index,
    lab_train: pd.Series,
    save_dir: Optional[PathLike] = None,
) -> Tuple[pd.DataFrame, Dict[str, float], Dict[str, pd.DataFrame]]:
    """Bagian 5.7 (tabel): AMI dan komposisi cluster menurut variabel penjelas."""
    profil_tr = profil.loc[idx_train]

    kandidat = [
        "geo",
        "region_impute",
        "d_fee",
        "urb_rev",
        "size_class",
        "sea",
        "isle",
        "gap_flag",
        "flag_imputasi",
    ]
    ami: Dict[str, float] = {}
    for v in kandidat:
        ada = profil_tr[v].notna()
        ami[v] = adjusted_mutual_info_score(profil_tr.loc[ada, v].astype(str), lab_train[ada])
    ami_series = pd.Series(ami).sort_values(ascending=False)
    print("AMI antara cluster baseline (train) dan variabel penjelas:")
    print(ami_series.round(3).to_string())
    _simpan_tabel(ami_series.rename("AMI"), save_dir, "ami_variabel_penjelas.csv")

    komposisi: Dict[str, pd.DataFrame] = {}
    for v in ["geo", "d_fee", "urb_rev", "size_class"]:
        print(f"\nKomposisi tiap cluster menurut {v} (% baris dalam cluster):")
        tab = pd.crosstab(lab_train, profil_tr[v], normalize="index") * 100
        komposisi[v] = tab
        print(tab.round(1).to_string())
        _simpan_tabel(tab, save_dir, f"komposisi_cluster_{v}.csv")

    return profil_tr, ami, komposisi


def buat_ringkasan_baseline(
    k: int,
    n_init: int,
    seed: int,
    X_train_s: pd.DataFrame,
    m_train: Dict[str, float],
    cv_hasil: pd.DataFrame,
    ari_seed: Sequence[float],
    ari_sub: Sequence[float],
    save_dir: Optional[PathLike] = None,
) -> pd.DataFrame:
    """Bagian 5.9: susun (dan opsional simpan) tabel ringkasan baseline dibekukan."""
    baseline_ref = pd.DataFrame([{
        "model": "K-Means (baseline)",
        "k": k,
        "n_init": n_init,
        "seed": seed,
        "n_train": len(X_train_s),
        "silhouette_train": m_train["silhouette"],
        "davies_bouldin_train": m_train["davies_bouldin"],
        "rasio_BW_train": m_train["rasio antar/dalam (B/W)"],
        "silhouette_cv_rata2": cv_hasil["silhouette"].mean(),
        "silhouette_cv_std": cv_hasil["silhouette"].std(ddof=1),
        "davies_bouldin_cv_rata2": cv_hasil["davies_bouldin"].mean(),
        "davies_bouldin_cv_std": cv_hasil["davies_bouldin"].std(ddof=1),
        "rasio_BW_cv_rata2": cv_hasil["rasio antar/dalam (B/W)"].mean(),
        "rasio_BW_cv_std": cv_hasil["rasio antar/dalam (B/W)"].std(ddof=1),
        "ARI_seed_rata2": np.mean(ari_seed),
        "ARI_subsampel_rata2": np.mean(ari_sub),
    }]).set_index("model")

    _simpan_tabel(baseline_ref, save_dir, "baseline_ref.csv")
    return baseline_ref
