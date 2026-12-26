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


# ===========================================================================
# Bagian 6 dan 7 ML_final_UTS.ipynb: evaluasi kandidat model dan sapuan
# ---------------------------------------------------------------------------
# Isi fungsi di bawah dipindahkan dari sel notebook tanpa mengubah logikanya.
# Perubahan hanya: (1) variabel global notebook dijadikan argumen fungsi,
# (2) nilai yang dipakai sel berikutnya dikembalikan lewat ``return``,
# (3) tabel disimpan ke ``save_dir`` (results/tables/candidate_models/).
# ===========================================================================

import contextlib
import io

import seaborn as sns
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

try:
    from .models import (
        D_FITUR,
        K_BASELINE,
        K_KANDIDAT,
        K_RENTANG,
        KANDIDAT,
        EPS_PERSENTIL,
        MIN_SAMPLES_DBSCAN,
        MIN_SAMPLES_GRID,
        MODEL_K,
        SEED_MODEL,
        SYARAT_NOISE_MAKS,
        SYARAT_UKURAN_MIN,
        DBSCANKandidat,
        KMeansKontrol,
        buat_model_baseline,
    )
except ImportError:
    from models import (
        D_FITUR,
        K_BASELINE,
        K_KANDIDAT,
        K_RENTANG,
        KANDIDAT,
        EPS_PERSENTIL,
        MIN_SAMPLES_DBSCAN,
        MIN_SAMPLES_GRID,
        MODEL_K,
        SEED_MODEL,
        SYARAT_NOISE_MAKS,
        SYARAT_UKURAN_MIN,
        DBSCANKandidat,
        KMeansKontrol,
        buat_model_baseline,
    )

# Daftar variabel penjelas yang sama dengan 5.7 (dipakai AMI di bagian 6 dan 7)
VARIABEL_PENJELAS = ["geo", "region_impute", "d_fee", "urb_rev", "size_class", "sea", "isle", "gap_flag", "flag_imputasi"]

BASELINE_NAMA = "Baseline: K-Means (k=3)"


def _simpan_csv(
    df: Union[pd.DataFrame, pd.Series],
    save_dir: Optional[PathLike],
    filename: str,
    index: bool = True,
) -> Optional[Path]:
    """Simpan DataFrame/Series ke ``save_dir/filename`` (CSV) bila ``save_dir`` diberikan."""
    if save_dir is None:
        return None
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename
    df.to_csv(out_path, index=index)
    return out_path


def _slug(teks: str) -> str:
    """Ubah nama model menjadi potongan nama file yang aman."""
    bersih = "".join(c if c.isalnum() else "_" for c in teks.lower())
    while "__" in bersih:
        bersih = bersih.replace("__", "_")
    return bersih.strip("_")


# ---------------------------------------------------------------------------
# Prasyarat: objek baseline (Bagian 5) yang dibutuhkan bagian 6 dan 7
# ---------------------------------------------------------------------------

def siapkan_prasyarat_baseline(
    X_train_s: pd.DataFrame,
    X_pre: pd.DataFrame,
    meta: pd.DataFrame,
    fold_id: pd.Series,
    profil: pd.DataFrame,
    idx_train: pd.Index,
    n_fold: int = N_FOLD,
    seed: int = SEED,
) -> Dict[str, Any]:
    """Jalankan ulang (tanpa cetak, tanpa simpan) langkah baseline Bagian 5 yang dibutuhkan Bagian 6 dan 7.

    Memakai fungsi yang sama dengan ``04_baseline_model.ipynb``. Mengembalikan ``lab_train``,
    ``m_train``, ``cv_hasil``, ``ari_seed``, ``ari_sub``, ``baseline_ref``, ``profil_tr``,
    ``P_train``, ``ve``, ``pal``.
    """
    with contextlib.redirect_stdout(io.StringIO()):
        # 5.2 model baseline dan nomor ulang menurut ukuran cluster
        baseline = buat_model_baseline()
        baseline.fit(X_train_s)
        urutan = pd.Series(baseline.labels_).value_counts().index.to_numpy()
        peta = {lama: baru for baru, lama in enumerate(urutan)}
        lab_train = pd.Series(baseline.labels_, index=X_train_s.index, name="cluster").map(peta)

        # 5.3 metrik internal, 5.4 CV, 5.5 stabilitas, 5.7 variabel penjelas, 5.9 ringkasan
        m_train, _ = evaluasi_metrik_internal(X_train_s, lab_train, baseline.inertia_, K_BASELINE)
        cv_hasil, _ = evaluasi_cv_internal(
            lambda: buat_model_baseline(), X_pre, meta, fold_id, m_train, n_fold=n_fold, k=K_BASELINE
        )
        ari_seed, _, ari_sub, _ = evaluasi_stabilitas(
            buat_model_baseline, X_train_s, lab_train, m_train, seed=seed
        )
        profil_tr, _, _ = evaluasi_variabel_penjelas(profil, idx_train, lab_train)
        baseline_ref = buat_ringkasan_baseline(
            K_BASELINE, baseline.get_params()["n_init"], seed, X_train_s, m_train, cv_hasil, ari_seed, ari_sub
        )

    # 5.8 proyeksi PCA (hanya dihitung; gambarnya sudah ada di notebook baseline)
    pca = PCA(n_components=2, random_state=seed).fit(X_train_s)
    P_train = pd.DataFrame(pca.transform(X_train_s), index=X_train_s.index, columns=["PC1", "PC2"])
    ve = pca.explained_variance_ratio_
    pal = sns.color_palette("tab10", K_BASELINE)

    return {
        "lab_train": lab_train,
        "m_train": m_train,
        "cv_hasil": cv_hasil,
        "ari_seed": ari_seed,
        "ari_sub": ari_sub,
        "baseline_ref": baseline_ref,
        "profil_tr": profil_tr,
        "P_train": P_train,
        "ve": ve,
        "pal": pal,
    }


# ---------------------------------------------------------------------------
# 6.2 Pemeriksaan DBSCAN bawaan
# ---------------------------------------------------------------------------

def periksa_dbscan_bawaan(X_train_s: pd.DataFrame, save_dir: Optional[PathLike] = None) -> None:
    """Bagian 6.2 (sel 2): satu pemeriksaan (bukan sapuan) mengapa eps DBSCAN tidak memakai nilai bawaan."""
    # Satu pemeriksaan (bukan sapuan) untuk membenarkan mengapa eps DBSCAN tidak memakai nilai bawaan sklearn:
    # eps=0.5 dan min_samples=5 dirancang untuk data dengan skala jarak kecil, sedangkan 11 fitur z-score membuat
    # jarak antar-tetangga jauh lebih besar.
    db_bawaan = DBSCAN().fit(X_train_s.values)
    print(f"DBSCAN bawaan sklearn (eps=0.5, min_samples=5): {len(set(db_bawaan.labels_)) - 1} cluster, "
          f"{100 * (db_bawaan.labels_ == -1).mean():.1f}% titik train menjadi noise")

    # Skala jarak yang sebenarnya: jarak ke tetangga ke-22 (k-distance), ringkasan persentil
    d22, _ = NearestNeighbors(n_neighbors=MIN_SAMPLES_DBSCAN).fit(X_train_s.values).kneighbors(X_train_s.values)
    print("Jarak ke tetangga ke-22 (train), persentil 10 / 50 / 90:",
          np.percentile(d22[:, -1], [10, 50, 90]).round(2).tolist())

    ringkas = pd.DataFrame({
        "nilai": {
            "n_cluster (eps=0.5, min_samples=5)": len(set(db_bawaan.labels_)) - 1,
            "% noise (eps=0.5, min_samples=5)": 100 * (db_bawaan.labels_ == -1).mean(),
            "k-distance ke-22 persentil 10": np.percentile(d22[:, -1], 10),
            "k-distance ke-22 persentil 50": np.percentile(d22[:, -1], 50),
            "k-distance ke-22 persentil 90": np.percentile(d22[:, -1], 90),
        }
    })
    _simpan_csv(ringkas, save_dir, "dbscan_bawaan_pemeriksaan.csv")


# ---------------------------------------------------------------------------
# 6.3 Fungsi evaluasi dan pemeriksaan konsistensi
# ---------------------------------------------------------------------------

def metrik_kandidat(X, lab, X_latih, lab_latih):
    """Metrik yang SAMA dengan baseline (metrik_internal + SSE per sampel + rasio B/W).
    Titik noise (-1) dikeluarkan dari perhitungan dan dilaporkan sebagai '% noise'.
    Bila kurang dari 2 cluster, metrik tidak terdefinisi (NaN). Tanpa noise, hasilnya identik dengan bagian 5.
    '% cluster terkecil' = porsi cluster terkecil dari titik non-noise (dipakai sebagai syarat ukuran minimum di bagian 7)."""
    X, lab = np.asarray(X), np.asarray(lab)
    ada = lab != -1
    kosong = {"silhouette": np.nan, "% sampel silhouette < 0": np.nan, "davies_bouldin": np.nan,
              "calinski_harabasz": np.nan, "SSE per sampel": np.nan, "rasio antar/dalam (B/W)": np.nan,
              "% cluster terkecil": np.nan}
    hasil = {"% noise": 100 * (~ada).mean(), "n_cluster": len(np.unique(lab[ada]))}
    if ada.any():
        _, cnt = np.unique(lab[ada], return_counts=True)
        hasil["% cluster terkecil"] = 100 * cnt.min() / ada.sum()
    kk = hasil["n_cluster"]
    if kk < 2 or ada.sum() <= kk:
        return {**kosong, **hasil}
    Xa, la = X[ada], lab[ada]
    hasil.update(metrik_internal(Xa, la))                      # fungsi baseline: silhouette, % < 0, DB, CH
    # SSE per sampel: jarak kuadrat ke pusat cluster hasil data LATIH (sama dengan inertia/score KMeans pada baseline)
    Xl, ll = np.asarray(X_latih), np.asarray(lab_latih)
    nama = np.unique(ll[ll != -1])
    pusat_l = np.vstack([Xl[ll == c].mean(axis=0) for c in nama])
    hasil["SSE per sampel"] = ((Xa - pusat_l[np.searchsorted(nama, la)]) ** 2).sum(axis=1).mean()
    hasil["rasio antar/dalam (B/W)"] = hasil["calinski_harabasz"] * (kk - 1) / (len(Xa) - kk)
    return {**kosong, **hasil}


def evaluasi_kandidat(buat_model, X_train_s):
    """Latih pada train penuh, lalu nilai pada train (dalam-sampel). Data test tidak dipakai."""
    model = buat_model().fit(X_train_s)
    lab_tr = np.asarray(model.labels_)
    m_tr = metrik_kandidat(X_train_s, lab_tr, X_train_s, lab_tr)
    return model, pd.Series(lab_tr, index=X_train_s.index), m_tr


def cv_kandidat(buat_model, X_pre, meta, fold_id, n_fold=N_FOLD):
    """Cross-validation 5-fold di dalam train, persis prosedur 5.4: fold dibekukan (fold_id), preprocessing
    di-fit ulang pada 4 fold latih, model dilatih di sana, fold sisanya diberi label lewat predict().
    Fold validasi ini berperan sebagai validation set. Data test tidak disentuh."""
    baris, eps_fold = [], []
    for f in range(n_fold):
        i_va = fold_id.index[fold_id == f]
        i_tr = fold_id.index[fold_id != f]
        pp_f = buat_praproses().fit(X_pre.loc[i_tr], meta)
        Xtr, Xva = pp_f.transform(X_pre.loc[i_tr], meta), pp_f.transform(X_pre.loc[i_va], meta)
        model = buat_model().fit(Xtr)
        lab_tr, lab_va = np.asarray(model.labels_), np.asarray(model.predict(Xva))
        m = metrik_kandidat(Xva, lab_va, Xtr, lab_tr)
        m["silhouette (fold latih)"] = metrik_kandidat(Xtr, lab_tr, Xtr, lab_tr)["silhouette"]
        if hasattr(model, "ekstra"):                       # pembanding khusus model (BIC GMM, silhouette DBSCAN dengan noise)
            m.update(model.ekstra(Xtr, Xva))
        baris.append({"fold": f, "n_latih": len(Xtr), "n_validasi": len(Xva), **m})
        eps_fold.append(getattr(model, "eps_", np.nan))
    hasil = pd.DataFrame(baris).set_index("fold")
    hasil["eps"] = eps_fold
    return hasil


def periksa_konsistensi_baseline(X_train_s, X_pre, meta, fold_id, m_train, cv_hasil):
    """Bagian 6.3 (sel 2): baseline dijalankan lewat fungsi bagian 6 harus sama dengan angka bagian 5 (tanpa noise)."""
    model_k, lab_k_tr, mk_tr = evaluasi_kandidat(KMeansKontrol, X_train_s)
    cv_k = cv_kandidat(KMeansKontrol, X_pre, meta, fold_id)

    assert np.isclose(mk_tr["silhouette"], m_train["silhouette"])
    assert np.isclose(mk_tr["davies_bouldin"], m_train["davies_bouldin"])
    assert np.isclose(mk_tr["SSE per sampel"], m_train["SSE per sampel"], rtol=1e-3)   # selisih ~1e-6: pusat dari rata-rata label vs pusat akhir KMeans
    assert np.isclose(mk_tr["rasio antar/dalam (B/W)"], m_train["rasio antar/dalam (B/W)"])
    # CV: cocok per fold, bukan hanya rata-ratanya
    assert np.allclose(cv_k["silhouette"].values, cv_hasil["silhouette"].values)
    assert np.allclose(cv_k["davies_bouldin"].values, cv_hasil["davies_bouldin"].values)
    assert np.allclose(cv_k["rasio antar/dalam (B/W)"].values, cv_hasil["rasio antar/dalam (B/W)"].values)
    assert np.allclose(cv_k["% sampel silhouette < 0"].values, cv_hasil["% sampel silhouette < 0"].values)
    print("OK: fungsi evaluasi bagian 6 mereproduksi angka baseline bagian 5 (train dan tiap fold CV).")
    print(f"   silhouette train {mk_tr['silhouette']:.3f} | CV {cv_k['silhouette'].mean():.3f}")
    return model_k, lab_k_tr, mk_tr, cv_k


# ---------------------------------------------------------------------------
# 6.4 Menjalankan kandidat
# ---------------------------------------------------------------------------

def urut_ukuran(lab_tr):
    """Nomor cluster diurutkan menurut ukuran pada train (0 = terbesar), seperti 5.2. Noise tetap -1."""
    besar = lab_tr[lab_tr != -1].value_counts().index.to_numpy()
    peta = {lama: baru for baru, lama in enumerate(besar)} | {-1: -1}
    return lab_tr.map(peta)


def jalankan_kandidat(X_train_s, X_pre, meta, fold_id, save_dir: Optional[PathLike] = None):
    """Bagian 6.4: latih tiap kandidat pada train penuh dan jalankan di 5-fold CV."""
    hasil_kand = {}
    for nama, kelas in KANDIDAT.items():
        model, lab_tr, m_tr = evaluasi_kandidat(kelas, X_train_s)
        lab_tr = urut_ukuran(lab_tr)
        hasil_kand[nama] = {"model": model, "lab_train": lab_tr, "m_train": m_tr,
                            "cv": cv_kandidat(kelas, X_pre, meta, fold_id)}

    # Parameter akhir tiap kandidat (semua dasar; satu-satunya yang dihitung dari data adalah eps DBSCAN, lewat aturan tetap)
    print("Parameter model:")
    print("  GMM          :", {k: v for k, v in hasil_kand["Kandidat 1: GMM"]["model"].model.get_params().items()
                              if k in ("n_components", "covariance_type", "n_init", "max_iter", "tol", "reg_covar", "init_params", "random_state")})
    print("  Agglomerative:", {"n_clusters": K_KANDIDAT, "linkage": "ward", "metric": "euclidean"}, "(semua default; k sama dengan baseline)")
    db = hasil_kand["Kandidat 3: DBSCAN"]
    print(f"  DBSCAN       : min_samples={MIN_SAMPLES_DBSCAN}, eps (train penuh) = {db['model'].eps_:.3f}, "
          f"eps per fold = {db['cv']['eps'].round(3).tolist()}")

    # Konvergensi GMM (n_init = 10 restart)
    print(f"\nGMM konvergen: {hasil_kand['Kandidat 1: GMM']['model'].model.converged_} "
          f"({hasil_kand['Kandidat 1: GMM']['model'].model.n_iter_} iterasi pada restart terbaik)")

    print("\nUkuran cluster pada train dan jumlah cluster:")
    ukuran_tabel = {}
    for nama, h in hasil_kand.items():
        ut = h["lab_train"].value_counts().sort_index()
        print(f"  {nama}: train {ut.to_dict()}")
        ukuran_tabel[nama] = ut
        _simpan_csv(h["cv"], save_dir, f"cv_per_fold_{_slug(nama)}.csv")
    _simpan_csv(pd.DataFrame(ukuran_tabel).rename_axis("cluster"), save_dir, "ukuran_cluster_kandidat_train.csv")
    return hasil_kand


# ---------------------------------------------------------------------------
# 6.5 Tabel perbandingan
# ---------------------------------------------------------------------------

METRIK_TABEL = [("Silhouette ↑", "silhouette"),
                ("% silhouette < 0 ↓", "% sampel silhouette < 0"),
                ("Davies-Bouldin ↓", "davies_bouldin"),
                ("Rasio B/W ↑", "rasio antar/dalam (B/W)"),
                ("SSE per sampel ↓ (*)", "SSE per sampel")]


def mean_sd(s):
    # rata-rata ± simpangan baku antar-fold; "tidak terdefinisi" bila ada fold yang NaN (bukan rata-rata parsial)
    return "tidak terdefinisi" if s.isna().any() else f"{s.mean():.3f} ± {s.std(ddof=1):.3f}"


def rentang_int(s):
    return str(int(s.min())) if s.min() == s.max() else f"{int(s.min())}–{int(s.max())}"


def tabel_cv(daftar):
    """daftar: {nama model: DataFrame hasil cv_kandidat}. Satu baris per model."""
    baris = {}
    for nama, cv in daftar.items():
        r = {lab: mean_sd(cv[kol]) for lab, kol in METRIK_TABEL}
        r["Jumlah cluster"] = rentang_int(cv["n_cluster"])
        r["% noise"] = f"{cv['% noise'].mean():.1f}"
        baris[nama] = r
    return pd.DataFrame(baris).T.rename_axis("Model")


def tabel_angka(daftar):
    baris = {}
    for nama, cv in daftar.items():
        r = {}
        for lab, kol in METRIK_TABEL:
            r[f"{kol}_rata2"] = cv[kol].mean(skipna=False)
            r[f"{kol}_std"] = cv[kol].std(ddof=1, skipna=False)
        baris[nama] = r
    return pd.DataFrame(baris).T.rename_axis("Model")


def tabel_per_fold(daftar, kol, n_fold=N_FOLD):
    """Format tabel materi: satu baris per model; kolom Fold 1 sampai 5, Rata-rata, dan Standar deviasi."""
    kol_fold = [f"Fold {i + 1}" for i in range(n_fold)]
    d = pd.DataFrame({nama: cv[kol].values for nama, cv in daftar.items()}, index=kol_fold).T
    d["Rata-rata"] = d[kol_fold].mean(axis=1, skipna=False)
    d["Standar deviasi"] = d[kol_fold].std(axis=1, ddof=1, skipna=False)
    d.index.name = "Model"
    return d.apply(lambda c: c.map(lambda x: "tidak terdefinisi" if pd.isna(x) else f"{x:.3f}"))


def selisih_berpasangan(daftar, kol, acuan="Baseline: K-Means (k=3)", n_fold=N_FOLD):
    """Selisih per fold terhadap baseline. Fold-nya sama, jadi selisih bisa dihitung berpasangan.
    Format sama dengan tabel_per_fold (baris = model, kolom = Fold 1 sampai 5, Rata-rata, Standar deviasi)."""
    kol_fold = [f"Fold {i + 1}" for i in range(n_fold)]
    d = pd.DataFrame({nama: cv[kol].values - daftar[acuan][kol].values for nama, cv in daftar.items() if nama != acuan},
                     index=kol_fold).T
    d["Rata-rata"] = d[kol_fold].mean(axis=1, skipna=False)
    d["Standar deviasi"] = d[kol_fold].std(axis=1, ddof=1, skipna=False)
    d.index.name = "Model"
    return d.apply(lambda c: c.map(lambda x: "tidak terdefinisi" if pd.isna(x) else f"{x:+.3f}"))


def cetak_per_fold(daftar, simpan=None, save_dir: Optional[PathLike] = None):
    """Satu tabel per metrik (kelima metrik di METRIK_TABEL), format tabel per fold. Opsional disimpan ke CSV
    (nama file ``simpan`` di dalam ``save_dir``)."""
    semua = []
    for lab, kol in METRIK_TABEL:
        t = tabel_per_fold(daftar, kol)
        print(f"\n=== {lab}: skor per fold ===")
        print(t.to_string())
        semua.append(t.reset_index().assign(Metrik=lab))
    if simpan:
        _simpan_csv(pd.concat(semua), save_dir, simpan, index=False)


def bandingkan_kandidat(cv_k, hasil_kand, baseline_ref, save_dir: Optional[PathLike] = None):
    """Bagian 6.5: tabel perbandingan baseline dan semua kandidat (k = 3)."""
    # Baris baseline dari cv_k (fungsi yang sama dengan kandidat); cocokkan dengan baseline_ref yang dibekukan (5.9)
    b = baseline_ref.iloc[0]
    assert np.isclose(cv_k["silhouette"].mean(), b["silhouette_cv_rata2"]) and np.isclose(cv_k["silhouette"].std(ddof=1), b["silhouette_cv_std"])
    assert np.isclose(cv_k["davies_bouldin"].mean(), b["davies_bouldin_cv_rata2"]) and np.isclose(cv_k["davies_bouldin"].std(ddof=1), b["davies_bouldin_cv_std"])
    assert np.isclose(cv_k["rasio antar/dalam (B/W)"].mean(), b["rasio_BW_cv_rata2"]) and np.isclose(cv_k["rasio antar/dalam (B/W)"].std(ddof=1), b["rasio_BW_cv_std"])

    CV_K3 = {"Baseline: K-Means (k=3)": cv_k, **{nama: h["cv"] for nama, h in hasil_kand.items()}}
    tabel_banding = tabel_cv(CV_K3)
    _simpan_csv(tabel_banding, save_dir, "kandidat_perbandingan.csv")
    _simpan_csv(tabel_angka(CV_K3), save_dir, "kandidat_perbandingan_angka.csv")

    print("Arah metrik: ↑ tinggi = baik | ↓ rendah = baik. Sel = rata-rata ± simpangan baku 5-fold CV (validation set). Test tidak dipakai.\n")
    print(tabel_banding.T.to_string())
    return CV_K3, tabel_banding


def evaluasi_per_fold(daftar, nama_simpan, istilah, save_dir: Optional[PathLike] = None):
    """Tabel per fold untuk kelima metrik dan selisih berpasangan (Silhouette, Davies-Bouldin) terhadap baseline.

    ``istilah`` = teks pada judul selisih, mis. ``"kandidat"`` atau ``"konfigurasi"``.
    """
    cetak_per_fold(daftar, simpan=nama_simpan, save_dir=save_dir)

    for lab, kol in [("Silhouette ↑", "silhouette"), ("Davies-Bouldin ↓", "davies_bouldin")]:
        print(f"\n=== Selisih {lab} per fold terhadap baseline ({istilah} - baseline) ===")
        sel = selisih_berpasangan(daftar, kol)
        print(sel.to_string())
        _simpan_csv(sel, save_dir, f"{nama_simpan.replace('_perfold.csv', '')}_selisih_{kol}.csv")


# ---------------------------------------------------------------------------
# 6.6 Rincian tambahan
# ---------------------------------------------------------------------------

def evaluasi_rincian_kandidat(m_train, lab_train, hasil_kand, profil_tr, kandidat=VARIABEL_PENJELAS,
                              save_dir: Optional[PathLike] = None):
    """Bagian 6.6: metrik lengkap (train), ARI antar-partisi, dan AMI dengan variabel penjelas."""
    kolom_eval = ["silhouette", "% sampel silhouette < 0", "davies_bouldin", "SSE per sampel", "rasio antar/dalam (B/W)"]

    # Rincian tambahan: metrik lain dari 5.3 pada train (dalam-sampel), supaya semua metrik baseline punya pasangan di kandidat
    rinci = {"Baseline: K-Means (k=3)": pd.Series(m_train).reindex(kolom_eval)}
    for nama, h in hasil_kand.items():
        rinci[nama] = pd.Series(h["m_train"])[kolom_eval]
    print("Metrik lengkap 5.3 (train, dalam-sampel):")
    print(pd.DataFrame(rinci).T.round(3).to_string())

    # Kesesuaian partisi dengan baseline dan dengan variabel penjelas (seperti 5.7). Noise dihitung sebagai kelompok tersendiri.
    peta_lab = {"Baseline: K-Means (k=3)": lab_train, **{n: h["lab_train"] for n, h in hasil_kand.items()}}
    ada_cl = {n: l[l != -1].nunique() >= 2 for n, l in peta_lab.items()}

    print("\nARI antar-partisi (train):")
    nama_ = list(peta_lab)
    ari = pd.DataFrame([[adjusted_rand_score(peta_lab[a], peta_lab[c]) if ada_cl[a] and ada_cl[c] else np.nan
                         for c in nama_] for a in nama_], index=nama_, columns=nama_)
    print(ari.round(3).to_string())

    print("\nAMI antara cluster dan variabel penjelas (train; hanya model dengan >= 2 cluster):")
    ami_semua = {}
    for n, l in peta_lab.items():
        if not ada_cl[n]:
            continue
        r = {}
        for v in kandidat:                       # daftar variabel penjelas yang sama dengan 5.7
            ada = profil_tr[v].notna()
            r[v] = adjusted_mutual_info_score(profil_tr.loc[ada, v].astype(str), l[ada])
        ami_semua[n] = r
    print(pd.DataFrame(ami_semua).round(3).to_string())

    _simpan_csv(pd.DataFrame(rinci).T.rename_axis("Model"), save_dir, "kandidat_metrik_lengkap_train.csv")
    _simpan_csv(ari, save_dir, "kandidat_ari_antar_partisi.csv")
    _simpan_csv(pd.DataFrame(ami_semua), save_dir, "kandidat_ami_variabel_penjelas.csv")
    return rinci, ari, ami_semua


# ---------------------------------------------------------------------------
# 7.2 Sapuan k (K-Means, GMM, Agglomerative)
# ---------------------------------------------------------------------------

def ringkas_sapuan(nama, cv_sapuan, k_rentang=K_RENTANG):
    baris = {}
    for k in k_rentang:
        cv = cv_sapuan[(nama, k)]
        r = {"sil_rata2": cv["silhouette"].mean(), "sil_std": cv["silhouette"].std(ddof=1),
             "db_rata2": cv["davies_bouldin"].mean(), "db_std": cv["davies_bouldin"].std(ddof=1),
             "bw_rata2": cv["rasio antar/dalam (B/W)"].mean(), "bw_std": cv["rasio antar/dalam (B/W)"].std(ddof=1),
             "neg_rata2": cv["% sampel silhouette < 0"].mean(), "sse_rata2": cv["SSE per sampel"].mean(),
             "pct_terkecil": cv["% cluster terkecil"].mean()}
        if "BIC (latih, per sampel)" in cv:
            r["bic"] = cv["BIC (latih, per sampel)"].mean()
            r["ll_val"] = cv["log-likelihood validasi (per sampel)"].mean()
        baris[k] = r
    return pd.DataFrame(baris).T.rename_axis("k")


def tampil_sapuan(nama, sapuan):
    t = sapuan[nama]
    d = pd.DataFrame({
        "Silhouette ↑": [f"{a:.3f} ± {s:.3f}" for a, s in zip(t["sil_rata2"], t["sil_std"])],
        "% silhouette < 0 ↓": t["neg_rata2"].round(1).values,
        "Davies-Bouldin ↓": [f"{a:.3f} ± {s:.3f}" for a, s in zip(t["db_rata2"], t["db_std"])],
        "Rasio B/W ↑": [f"{a:.3f} ± {s:.3f}" for a, s in zip(t["bw_rata2"], t["bw_std"])],
        "% cluster terkecil": t["pct_terkecil"].round(1).values,
    }, index=t.index)
    if "bic" in t:
        d["BIC latih /n ↓"] = t["bic"].round(3).values
        d["log-lik. validasi /n ↑"] = t["ll_val"].round(3).values
    return d


def jalankan_sapuan_k(X_pre, meta, fold_id, cv_k, hasil_kand, save_dir: Optional[PathLike] = None):
    """Bagian 7.2: sapuan k untuk K-Means, GMM, Agglomerative lewat ``cv_kandidat``."""
    cv_sapuan = {}
    for nama, kelas in MODEL_K.items():
        for k in K_RENTANG:
            cv_sapuan[(nama, k)] = cv_kandidat(lambda kelas=kelas, k=k: kelas(k=k), X_pre, meta, fold_id)

    # Konsistensi: k = 3 pada sapuan harus identik dengan bagian 6
    assert np.allclose(cv_sapuan[("K-Means", 3)]["silhouette"].values, cv_k["silhouette"].values)
    assert np.allclose(cv_sapuan[("GMM", 3)]["silhouette"].values, hasil_kand["Kandidat 1: GMM"]["cv"]["silhouette"].values)
    assert np.allclose(cv_sapuan[("Agglomerative (Ward)", 3)]["silhouette"].values,
                       hasil_kand["Kandidat 2: Agglomerative (Ward)"]["cv"]["silhouette"].values)
    print("OK: hasil sapuan pada k = 3 sama dengan bagian 6.\n")

    sapuan = {nama: ringkas_sapuan(nama, cv_sapuan) for nama in MODEL_K}

    for nama in MODEL_K:
        print(f"=== {nama}: sapuan k (rata-rata ± simpangan baku 5-fold CV; validation set) ===")
        tampil = tampil_sapuan(nama, sapuan)
        print(tampil.to_string())
        print()
        _simpan_csv(tampil, save_dir, f"sapuan_k_{_slug(nama)}.csv")
        _simpan_csv(sapuan[nama], save_dir, f"sapuan_k_{_slug(nama)}_angka.csv")
    return cv_sapuan, sapuan


# ---------------------------------------------------------------------------
# 7.4 Tabel ukuran cluster menurut k
# ---------------------------------------------------------------------------

def tabel_ukuran_cluster(X_train_s, save_dir: Optional[PathLike] = None):
    """Bagian 7.4: ukuran cluster pada train penuh untuk tiap (model, k)."""
    baris = []
    for nama, kelas in MODEL_K.items():
        for k in K_RENTANG:
            _, lab, _ = evaluasi_kandidat(lambda kelas=kelas, k=k: kelas(k=k), X_train_s)
            ukuran = lab.value_counts().sort_values(ascending=False)
            baris.append({"Model": nama, "k": k,
                          "Ukuran cluster (train, besar ke kecil)": ", ".join(str(int(v)) for v in ukuran.values),
                          "% cluster terkecil (train)": round(100 * ukuran.min() / ukuran.sum(), 1)})
    tabel_ukuran = pd.DataFrame(baris).set_index(["Model", "k"])
    print(tabel_ukuran.to_string())
    _simpan_csv(tabel_ukuran, save_dir, "sapuan_ukuran_cluster.csv")
    return tabel_ukuran


# ---------------------------------------------------------------------------
# 7.5 Grid kecil DBSCAN
# ---------------------------------------------------------------------------

def layak_dbscan(cv):
    return bool(cv["n_cluster"].min() >= 2 and cv["% cluster terkecil"].mean() >= SYARAT_UKURAN_MIN
                and cv["% noise"].mean() <= SYARAT_NOISE_MAKS)


def alasan_tidak_layak(cv):
    a = []
    if cv["n_cluster"].min() < 2:
        a.append("< 2 cluster di sebagian fold")
    if not cv["% cluster terkecil"].mean() >= SYARAT_UKURAN_MIN:
        a.append("cluster terkecil < 5%")
    if cv["% noise"].mean() > SYARAT_NOISE_MAKS:
        a.append("noise > 20%")
    return "; ".join(a) if a else "-"


def jalankan_grid_dbscan(X_pre, meta, fold_id, save_dir: Optional[PathLike] = None):
    """Bagian 7.5: grid 4 x 4 DBSCAN di 5-fold CV."""
    cv_db = {}
    for ms in MIN_SAMPLES_GRID:
        for q in EPS_PERSENTIL:
            cv_db[(ms, q)] = cv_kandidat(lambda ms=ms, q=q: DBSCANKandidat(eps_pct=q, min_samples=ms),
                                         X_pre, meta, fold_id)

    baris = []
    for (ms, q), cv in cv_db.items():
        baris.append({"min_samples": ms, "eps = persentil ke-": q, "eps rata-rata": round(cv["eps"].mean(), 2),
                      "jumlah cluster": rentang_int(cv["n_cluster"]), "% noise": round(cv["% noise"].mean(), 1),
                      "% titik tercakup": round(100 - cv["% noise"].mean(), 1),
                      "% cluster terkecil": round(cv["% cluster terkecil"].mean(), 1),
                      "Silhouette (tanpa noise)": mean_sd(cv["silhouette"]),
                      "Silhouette (noise = kelompok)": mean_sd(cv["silhouette (noise = kelompok sendiri)"]),
                      "memenuhi syarat": "ya" if layak_dbscan(cv) else "tidak",
                      "alasan tidak memenuhi syarat": alasan_tidak_layak(cv)})
    tabel_db = pd.DataFrame(baris).set_index(["min_samples", "eps = persentil ke-"])
    print("Grid DBSCAN (5-fold CV, validation set):")
    print(tabel_db.to_string())
    n_layak = int((tabel_db["memenuhi syarat"] == "ya").sum())
    n_multi = sum(int(cv["n_cluster"].min() >= 2) for cv in cv_db.values())
    print(f"\nKonfigurasi yang memenuhi semua syarat : {n_layak} dari {len(cv_db)}")
    print(f"Konfigurasi dengan >= 2 cluster di setiap fold : {n_multi} dari {len(cv_db)}")
    _simpan_csv(tabel_db, save_dir, "sapuan_grid_dbscan.csv")
    return cv_db, tabel_db


# ---------------------------------------------------------------------------
# 7.6 Memilih konfigurasi per model
# ---------------------------------------------------------------------------

def kekuatan_siku(k, sse):
    """Kekuatan siku tiap k: jarak kurva SSE (sumbu k dan SSE dinormalkan 0-1) ke garis lurus ujung ke ujung.
    Makin besar = tikungan makin tajam. Nilainya 0 di kedua ujung rentang."""
    k, sse = np.asarray(k, float), np.asarray(sse, float)
    x = (k - k[0]) / (k[-1] - k[0])
    y = (sse - sse[-1]) / (sse[0] - sse[-1])
    return pd.Series((1 - x) - y, index=k.astype(int))


def minmax(s):
    r = s.max() - s.min()
    return (s - s.min()) / r if r > 0 else s * 0 + 0.5


def tabel_gabungan(nama, sapuan):
    """Komponen skor gabungan per k (hanya k yang lolos filter ukuran >= 5%), semuanya 0-1 dengan 1 = terbaik."""
    t = sapuan[nama]
    ks = t.index.astype(int)
    siku = kekuatan_siku(ks, t["sse_rata2"].values)            # dihitung pada seluruh rentang k
    ok = t["pct_terkecil"].values >= SYARAT_UKURAN_MIN
    ks_ok = ks[ok]
    d = pd.DataFrame(index=ks_ok)
    d.index.name = "k"
    d["silhouette ↑"] = minmax(pd.Series(t["sil_rata2"].values[ok], index=ks_ok))
    d["Davies-Bouldin ↓"] = minmax(-pd.Series(t["db_rata2"].values[ok], index=ks_ok))
    if "bic" in t:                                              # GMM: kriteria internal = BIC
        d["BIC ↓"] = minmax(-pd.Series(t["bic"].values[ok], index=ks_ok))
    else:                                                       # K-Means dan Ward: kriteria internal = siku SSE
        d["siku SSE ↑"] = minmax(siku.loc[ks_ok])
    d["skor gabungan"] = d.mean(axis=1)
    return d


def pilih_k(nama, sapuan):
    t = sapuan[nama]
    d = tabel_gabungan(nama, sapuan)
    if d.empty:
        return None
    layak = t[t["pct_terkecil"] >= SYARAT_UKURAN_MIN]
    # aturan utama (ditetapkan sebelum menjalankan): silhouette tertinggi, lalu k terkecil dalam 1 simpangan baku
    k_terbaik = int(layak["sil_rata2"].idxmax())
    batas = layak.loc[k_terbaik, "sil_rata2"] - layak.loc[k_terbaik, "sil_std"]
    k_lama = int(layak.index[layak["sil_rata2"] >= batas].min())
    kol_int = "BIC ↓" if "BIC ↓" in d else "siku SSE ↑"
    dua = d[["silhouette ↑", "Davies-Bouldin ↓"]].mean(axis=1)      # sensitivitas: tanpa komponen internal
    return {"k terpilih (aturan utama)": k_lama,
            "k eksploratif (skor gabungan)": int(d["skor gabungan"].idxmax()),     # seri -> k terkecil
            "k tanpa komponen internal (silhouette + DB)": int(dua.idxmax()),
            "k silhouette tertinggi": k_terbaik,
            "k Davies-Bouldin terendah": int(layak["db_rata2"].idxmin()),
            "k kriteria internal (siku atau BIC)": int(d[kol_int].idxmax()),
            "k layak (cluster terkecil >= 5%)": ",".join(str(int(x)) for x in d.index)}


def pilih_konfigurasi(sapuan, cv_sapuan, cv_db, cv_k, save_dir: Optional[PathLike] = None):
    """Bagian 7.6: terapkan aturan pemilihan lewat kode. Mengembalikan ``pilihan``, ``KONFIG``, ``CV_TERPILIH``."""
    for nama in MODEL_K:
        print(f"=== {nama}: skor gabungan per k (EKSPLORATIF; 0 sampai 1, 1 = terbaik di antara k yang layak) ===")
        gab = tabel_gabungan(nama, sapuan)
        print(gab.round(3).to_string())
        print()
        _simpan_csv(gab.round(3), save_dir, f"sapuan_skor_gabungan_{_slug(nama)}.csv")

    pilihan = {nama: pilih_k(nama, sapuan) for nama in MODEL_K}
    print("Ringkasan pemilihan k (kolom pertama = hasil aturan yang dipakai):")
    print(pd.DataFrame(pilihan).T.to_string())
    _simpan_csv(pd.DataFrame(pilihan).T, save_dir, "sapuan_ringkasan_pemilihan_k.csv")

    KONFIG = {"Baseline: K-Means (k=3)": (KMeansKontrol, {"k": K_BASELINE})}
    CV_TERPILIH = {"Baseline: K-Means (k=3)": cv_k}
    for nama, kelas in MODEL_K.items():
        if pilihan[nama] is None:
            print(f"\n{nama}: tidak ada k yang memenuhi syarat ukuran minimum.")
            continue
        k = pilihan[nama]["k terpilih (aturan utama)"]
        if nama == "K-Means" and k == K_BASELINE:
            print("\nK-Means: k terpilih sama dengan baseline (k = 3), jadi tidak ditambahkan baris baru.")
            continue
        KONFIG[f"{nama} (k={k})"] = (kelas, {"k": k})
        CV_TERPILIH[f"{nama} (k={k})"] = cv_sapuan[(nama, k)]

    layak_db = {key: cv for key, cv in cv_db.items() if layak_dbscan(cv)}
    if layak_db:
        key_db = max(layak_db, key=lambda key: layak_db[key]["silhouette"].mean())
        nama_db = f"DBSCAN (min_samples={key_db[0]}, eps=P{key_db[1]})"
        KONFIG[nama_db] = (DBSCANKandidat, {"eps_pct": key_db[1], "min_samples": key_db[0]})
        CV_TERPILIH[nama_db] = cv_db[key_db]
        print(f"\nDBSCAN terpilih: {nama_db}")
    else:
        print(f"\nDBSCAN: tidak ada konfigurasi pada grid 4 x 4 yang memenuhi syarat (>= 2 cluster di tiap fold, cluster terkecil >= 5%, noise <= 20%).")
        print("        DBSCAN dilaporkan tanpa konfigurasi terpilih dan tidak ikut 7.7 sampai 7.10.")

    print("\nKonfigurasi yang dibandingkan:", list(KONFIG))
    _simpan_csv(pd.Series(list(KONFIG), name="konfigurasi_terpilih"), save_dir, "sapuan_konfigurasi_terpilih.csv", index=False)
    return pilihan, KONFIG, CV_TERPILIH


# ---------------------------------------------------------------------------
# 7.7 Perbandingan konfigurasi terpilih
# ---------------------------------------------------------------------------

def evaluasi_terpilih(CV_TERPILIH, save_dir: Optional[PathLike] = None):
    """Bagian 7.7: tabel perbandingan konfigurasi terpilih, per fold, dan selisih berpasangan."""
    tabel_terpilih = tabel_cv(CV_TERPILIH)
    _simpan_csv(tabel_terpilih, save_dir, "sapuan_perbandingan.csv")
    _simpan_csv(tabel_angka(CV_TERPILIH), save_dir, "sapuan_perbandingan_angka.csv")
    print("Konfigurasi terpilih vs baseline (5-fold CV; (*) SSE hanya ditampilkan, tidak dipakai menilai):\n")
    print(tabel_terpilih.T.to_string())

    evaluasi_per_fold(CV_TERPILIH, "sapuan_perfold.csv", "konfigurasi", save_dir=save_dir)
    return tabel_terpilih


# ---------------------------------------------------------------------------
# 7.8 Aturan penugasan titik baru
# ---------------------------------------------------------------------------

def cv_1nn(kelas, kw, X_pre, meta, fold_id, n_fold=N_FOLD):
    """Silhouette fold validasi bila label fold validasi diberi lewat 1-NN ke titik latih (aturan sama untuk semua model)."""
    nilai = []
    for f in range(n_fold):
        i_va = fold_id.index[fold_id == f]
        i_tr = fold_id.index[fold_id != f]
        pp_f = buat_praproses().fit(X_pre.loc[i_tr], meta)
        Xtr, Xva = pp_f.transform(X_pre.loc[i_tr], meta).values, pp_f.transform(X_pre.loc[i_va], meta).values
        m = kelas(**kw).fit(Xtr)
        lab_tr = np.asarray(m.labels_)
        lab_va = lab_tr[NearestNeighbors(n_neighbors=1).fit(Xtr).kneighbors(Xva)[1][:, 0]]
        nilai.append(metrik_kandidat(Xva, lab_va, Xtr, lab_tr)["silhouette"])
    return pd.Series(nilai, index=range(n_fold))


def evaluasi_aturan_penugasan(KONFIG, CV_TERPILIH, X_pre, meta, fold_id, save_dir: Optional[PathLike] = None):
    """Bagian 7.8: apakah aturan penugasan titik baru memengaruhi hasil?"""
    cv_nn = {nama: cv_1nn(kelas, kw, X_pre, meta, fold_id) for nama, (kelas, kw) in KONFIG.items()}
    acuan = "Baseline: K-Means (k=3)"
    baris = {}
    for nama in KONFIG:
        asli = CV_TERPILIH[nama]["silhouette"]
        baris[nama] = {"Silhouette CV (aturan bawaan)": mean_sd(asli),
                       "Silhouette CV (1-NN untuk semua)": mean_sd(cv_nn[nama]),
                       "Δ vs baseline (bawaan)": "-" if nama == acuan else f"{asli.mean() - CV_TERPILIH[acuan]['silhouette'].mean():+.3f}",
                       "Δ vs baseline (1-NN)": "-" if nama == acuan else f"{cv_nn[nama].mean() - cv_nn[acuan].mean():+.3f}"}
    tabel = pd.DataFrame(baris).T
    print(tabel.to_string())
    _simpan_csv(tabel.rename_axis("Model"), save_dir, "sapuan_aturan_penugasan_1nn.csv")
    return cv_nn, tabel


# ---------------------------------------------------------------------------
# 7.9 Kestabilan hasil clustering
# ---------------------------------------------------------------------------

def stabilitas_model(kelas, kw, X_train_s, seed=SEED):
    ref = kelas(**kw).fit(X_train_s)
    lab_ref = np.asarray(ref.labels_)
    ari_seed_ = []
    if kelas in SEED_MODEL:
        for s in range(1000, 1020):
            m = kelas(**kw, seed=s).fit(X_train_s)
            ari_seed_.append(adjusted_rand_score(lab_ref, np.asarray(m.labels_)))
    rng_ = np.random.default_rng(seed)
    ari_sub_, kecil_sub_ = [], []
    for _ in range(20):
        pilih = rng_.choice(len(X_train_s), size=int(0.8 * len(X_train_s)), replace=False)
        m = kelas(**kw).fit(X_train_s.iloc[pilih])
        ari_sub_.append(adjusted_rand_score(lab_ref, np.asarray(m.predict(X_train_s))))
        lab_sub = np.asarray(m.labels_)
        lab_sub = lab_sub[lab_sub != -1]
        kecil_sub_.append(100 * np.unique(lab_sub, return_counts=True)[1].min() / len(lab_sub))   # % cluster terkecil pada subsampel
    return ref, ari_seed_, ari_sub_, kecil_sub_


def evaluasi_kestabilan_terpilih(KONFIG, X_train_s, ari_seed, ari_sub, seed=SEED, save_dir: Optional[PathLike] = None):
    """Bagian 7.9: ARI terhadap seed dan subsampel 80% untuk semua konfigurasi terpilih."""
    model_terpilih, baris = {}, {}
    for nama, (kelas, kw) in KONFIG.items():
        ref, a_seed, a_sub, a_kecil = stabilitas_model(kelas, kw, X_train_s, seed=seed)
        model_terpilih[nama] = ref
        baris[nama] = {"ARI seed: rata-rata": f"{np.mean(a_seed):.3f}" if a_seed else "tidak relevan (deterministik)",
                       "ARI seed: minimum": f"{np.min(a_seed):.3f}" if a_seed else "-",
                       "ARI subsampel 80%: rata-rata": f"{np.mean(a_sub):.3f}",
                       "ARI subsampel 80%: minimum": f"{np.min(a_sub):.3f}",
                       "% cluster terkecil pada subsampel (min–maks)": f"{np.min(a_kecil):.1f} – {np.max(a_kecil):.1f}"}
        if nama == "Baseline: K-Means (k=3)":      # harus sama dengan 5.5
            assert np.isclose(np.mean(a_seed), np.mean(ari_seed), atol=1e-6) and np.isclose(np.mean(a_sub), np.mean(ari_sub), atol=1e-6)
    tabel = pd.DataFrame(baris).T
    print(tabel.to_string())
    _simpan_csv(tabel.rename_axis("Model"), save_dir, "sapuan_kestabilan_ari.csv")
    return model_terpilih, tabel


# ---------------------------------------------------------------------------
# 7.10 Ukuran dan profil cluster konfigurasi terpilih
# ---------------------------------------------------------------------------

def profil_konfigurasi_terpilih(model_terpilih, X_train_s, X_train_imp, dfp, profil_tr, kandidat=VARIABEL_PENJELAS,
                                save_dir: Optional[PathLike] = None):
    """Bagian 7.10 (tabel): ukuran, centroid, median fitur, dan AMI konfigurasi terpilih."""
    lab_pilih = {nama: urut_ukuran(pd.Series(np.asarray(m.labels_), index=X_train_s.index)) for nama, m in model_terpilih.items()}

    for nama, lab in lab_pilih.items():
        ada = lab != -1
        ukuran = lab.value_counts().sort_index()
        print(f"\n==================== {nama} ====================")
        print("Ukuran cluster (train):")
        tab_ukuran = pd.DataFrame({"n": ukuran, "persen": (100 * ukuran / ukuran.sum()).round(1)})
        print(tab_ukuran.to_string())
        print("\nCentroid (rata-rata z-score) per cluster:")
        cen = X_train_s[ada].groupby(lab[ada]).mean().round(2)
        print(cen.to_string())
        med = X_train_imp[ada].groupby(lab[ada]).median()
        med["csor_share"] = (X_train_imp["csor"] / (X_train_imp["cres"] + X_train_imp["csor"]))[ada].groupby(lab[ada]).median()
        med["pop"] = dfp.loc[lab[ada].index, "pop"].astype(float).groupby(lab[ada]).median()
        print("\nMedian fitur per cluster (satuan asli, setelah imputasi):")
        print(med.round(2).to_string())
        _simpan_csv(tab_ukuran, save_dir, f"profil_{_slug(nama)}_ukuran.csv")
        _simpan_csv(cen, save_dir, f"profil_{_slug(nama)}_centroid_zscore.csv")
        _simpan_csv(med.round(2), save_dir, f"profil_{_slug(nama)}_median_fitur.csv")

    # AMI dengan variabel penjelas (daftar variabel `kandidat` dari 5.7)
    ami_pilih = {}
    for nama, lab in lab_pilih.items():
        if lab[lab != -1].nunique() < 2:
            continue
        r = {}
        for v in kandidat:
            ada = profil_tr[v].notna()
            r[v] = adjusted_mutual_info_score(profil_tr.loc[ada, v].astype(str), lab[ada])
        ami_pilih[nama] = r
    print("\nAMI antara cluster dan variabel penjelas (train; bukan ground truth):")
    print(pd.DataFrame(ami_pilih).round(3).to_string())
    _simpan_csv(pd.DataFrame(ami_pilih).round(3), save_dir, "profil_terpilih_ami_variabel_penjelas.csv")
    return lab_pilih, ami_pilih


# ===========================================================================
# Milestone 2-5 (notebooks/06_advanced_experiments.ipynb)
# ---------------------------------------------------------------------------
# Isi dipindahkan dari sel notebook tanpa mengubah logikanya.
# Fungsi di bawah membaca/menulis variabel notebook pemanggil (lewat ``global``),
# jadi HARUS dipanggil lewat ``pakai_konteks(fungsi, globals())``.
# Peringatan "undefined name" dari editor untuk fungsi-fungsi ini wajar.
# ===========================================================================

import types


def pakai_konteks(fungsi, ruang_nama):
    """Salinan ``fungsi`` yang memakai ``ruang_nama`` (globals() pemanggil) sebagai variabel globalnya.

    Kode fungsi tidak berubah; hasil yang di-``global``-kan muncul di notebook pemanggil.
    """
    baru = types.FunctionType(fungsi.__code__, ruang_nama, fungsi.__name__, fungsi.__defaults__, fungsi.__closure__)
    baru.__kwdefaults__ = fungsi.__kwdefaults__
    baru.__doc__ = fungsi.__doc__
    return baru


def stabilitas_model_penjagaan_noise(kelas, kw):
    ref = kelas(**kw).fit(X_train_s)
    lab_ref = np.asarray(ref.labels_)
    ari_seed_ = []
    if kelas in SEED_MODEL:
        for s in range(1000, 1020):
            m = kelas(**kw, seed=s).fit(X_train_s)
            ari_seed_.append(adjusted_rand_score(lab_ref, np.asarray(m.labels_)))
    rng_ = np.random.default_rng(SEED)
    ari_sub_, kecil_sub_ = [], []
    for _ in range(20):
        pilih = rng_.choice(len(X_train_s), size=int(0.8 * len(X_train_s)), replace=False)
        m = kelas(**kw).fit(X_train_s.iloc[pilih])
        ari_sub_.append(adjusted_rand_score(lab_ref, np.asarray(m.predict(X_train_s))))
        lab_sub = np.asarray(m.labels_)
        lab_sub = lab_sub[lab_sub != -1]
        kecil_sub_.append(100 * np.unique(lab_sub, return_counts=True)[1].min() / len(lab_sub) if len(lab_sub) else np.nan)
    return ref, ari_seed_, ari_sub_, kecil_sub_


def bandingkan(kelompok, nama, baru, ref, tol_bulat=0.0005):
    baru, ref = float(baru), float(ref)
    if np.isclose(baru, ref, rtol=1e-6, atol=1e-9):
        status = "IDENTIK"
    elif abs(baru - ref) <= tol_bulat + 1e-12:
        status = "SAMA PADA PEMBULATAN LAPORAN"
    else:
        status = "BEDA"
    TABEL_REPRO.append({"kelompok": kelompok, "pemeriksaan": nama, "notebook ini": baru, "run UTS": ref,
                        "selisih": baru - ref, "status": status})


def bandingkan_cv(kelompok, cv, ref_row):
    """Rata-rata dan simpangan baku 5-fold CV untuk kelima metrik, terhadap kolom *_rata2 dan *_std dari run UTS."""
    for kol in KOL_ANGKA:
        bandingkan(kelompok, f"{kol} (rata-rata CV)", cv[kol].mean(), ref_row[f"{kol}_rata2"])
        bandingkan(kelompok, f"{kol} (std antar-fold)", cv[kol].std(ddof=1), ref_row[f"{kol}_std"])


def bandingkan_perfold(kelompok, cv, pf, nama_model):
    """Nilai per fold untuk kelima metrik (run UTS menyimpannya dengan 3 desimal)."""
    for kol, lab in LABEL_PF.items():
        r = pf[(pf["Model"] == nama_model) & (pf["Metrik"] == lab)]
        assert len(r) == 1, f"Baris '{nama_model}' / '{lab}' tidak ditemukan pada berkas per fold"
        ref = pd.to_numeric(r[[f"Fold {i + 1}" for i in range(N_FOLD)]].iloc[0], errors="coerce").to_numpy(float)
        baru = cv[kol].to_numpy(float)
        for i in range(N_FOLD):
            bandingkan(kelompok, f"{kol} (fold {i + 1})", baru[i], ref[i])


def periksa_reproduksi_baseline():
    """EXP-10: bandingkan baseline K-Means k=3 dengan angka run UTS."""
    global kel
    kel = "Baseline K-Means k=3"
    bandingkan(kel, "silhouette train (dalam-sampel)", mk_tr["silhouette"], ref_base["silhouette_train"])
    bandingkan(kel, "Davies-Bouldin train", mk_tr["davies_bouldin"], ref_base["davies_bouldin_train"])
    bandingkan(kel, "rasio B/W train", mk_tr["rasio antar/dalam (B/W)"], ref_base["rasio_BW_train"])
    bandingkan(kel, "silhouette CV rata-rata (baseline_ref)", cv_k["silhouette"].mean(), ref_base["silhouette_cv_rata2"])
    bandingkan(kel, "silhouette CV std (baseline_ref)", cv_k["silhouette"].std(ddof=1), ref_base["silhouette_cv_std"])
    bandingkan(kel, "Davies-Bouldin CV rata-rata (baseline_ref)", cv_k["davies_bouldin"].mean(), ref_base["davies_bouldin_cv_rata2"])
    bandingkan(kel, "rasio B/W CV rata-rata (baseline_ref)", cv_k["rasio antar/dalam (B/W)"].mean(), ref_base["rasio_BW_cv_rata2"])
    bandingkan_cv(kel, cv_k, ref_kand.loc["Baseline: K-Means (k=3)"])
    bandingkan_perfold(kel, cv_k, ref_kand_pf, "Baseline: K-Means (k=3)")


def periksa_reproduksi_kandidat():
    """EXP-10: bandingkan kandidat Milestone 1 (k=3 dan k=2) dengan angka run UTS."""
    global kel, cv, nama
    # Kandidat 1 dan 2 pada k = 3
    for kel, cv, nama in [("Kandidat 1 GMM full k=3", cv_g3, "Kandidat 1: GMM"),
                          ("Kandidat 2 Ward k=3", cv_w3, "Kandidat 2: Agglomerative (Ward)")]:
        bandingkan_cv(kel, cv, ref_kand.loc[nama])
        bandingkan_perfold(kel, cv, ref_kand_pf, nama)

    # Kandidat 3: DBSCAN awal (metrik tidak terdefinisi; yang diperiksa jumlah cluster dan % noise)
    bandingkan("Kandidat 3 DBSCAN awal", "jumlah cluster (rata-rata fold)", cv_d0["n_cluster"].mean(), 1.0)
    bandingkan("Kandidat 3 DBSCAN awal", "% noise (rata-rata fold)", round(cv_d0["% noise"].mean(), 1),
               float(ref_kand_tampil.loc["Kandidat 3: DBSCAN", "% noise"]), tol_bulat=0.05)

    # Pembanding pada k = 2 (K-Means, GMM full, Ward): run UTS menyimpannya di sapuan_*.csv
    for kel, cv, nama in [("K-Means k=2", cv_k2, "K-Means (k=2)"),
                          ("GMM full k=2", cv_g2, "GMM (k=2)"),
                          ("Ward k=2", cv_w2, "Agglomerative (Ward) (k=2)")]:
        bandingkan_cv(kel, cv, ref_sap.loc[nama])
        bandingkan_perfold(kel, cv, ref_sap_pf, nama)
    print("Selesai.")


def konvergensi_per_fold(buat_model):
    baris = []
    for f in range(N_FOLD):
        i_tr = fold_id.index[fold_id != f]
        pp_f = buat_praproses().fit(X_pre.loc[i_tr], meta)
        Xtr = pp_f.transform(X_pre.loc[i_tr], meta)
        m = buat_model().fit(Xtr).model
        baris.append({"fold": f + 1, "converged_": bool(m.converged_), "n_iter_": int(m.n_iter_), "max_iter": int(m.max_iter),
                      "mencapai batas max_iter": bool(m.n_iter_ >= m.max_iter)})
    return pd.DataFrame(baris).set_index("fold")


def evaluasi_gerbang_reproduksi():
    """EXP-10: ringkasan status reproduksi dan gerbang assert."""
    global tabel_repro, ringkas_repro, s, n_tot, n_id, n_bl, n_bd
    # ---------------- Gerbang reproduksi ----------------
    tabel_repro = pd.DataFrame(TABEL_REPRO)
    ringkas_repro = (tabel_repro.assign(n=1).pivot_table(index="kelompok", columns="status", values="n", aggfunc="sum", fill_value=0))
    for s in ["IDENTIK", "SAMA PADA PEMBULATAN LAPORAN", "BEDA"]:
        if s not in ringkas_repro.columns:
            ringkas_repro[s] = 0
    ringkas_repro = ringkas_repro[["IDENTIK", "SAMA PADA PEMBULATAN LAPORAN", "BEDA"]]
    ringkas_repro["total"] = ringkas_repro.sum(axis=1)
    print("\nRingkasan pemeriksaan reproduksi (jumlah pemeriksaan per kelompok):")
    print(ringkas_repro.astype(int).to_string())
    ringkas_repro.to_csv(OUT_DIR / "m2_reproduksi_ringkasan.csv")

    n_tot = len(tabel_repro)
    n_id = int((tabel_repro["status"] == "IDENTIK").sum())
    n_bl = int((tabel_repro["status"] == "SAMA PADA PEMBULATAN LAPORAN").sum())
    n_bd = int((tabel_repro["status"] == "BEDA").sum())

    if n_bl:
        print(f"\nCatatan: {n_bl} pemeriksaan tidak identik tetapi sama pada pembulatan laporan. Contoh selisih terbesar:")
        print(tabel_repro[tabel_repro["status"] == "SAMA PADA PEMBULATAN LAPORAN"].assign(abs_selisih=lambda d: d["selisih"].abs())
              .sort_values("abs_selisih", ascending=False).head(5)[["kelompok", "pemeriksaan", "notebook ini", "run UTS", "selisih"]].to_string())

    tabel_repro.to_csv(OUT_DIR / "m2_reproduksi_pemeriksaan.csv", index=False)

    if n_bd:
        print("\nPemeriksaan yang BEDA:")
        print(tabel_repro[tabel_repro["status"] == "BEDA"].to_string())
    assert n_bd == 0, (f"{n_bd} dari {n_tot} pemeriksaan reproduksi BEDA dari run UTS. Selidiki lingkungan (versi pustaka, berkas data) "
                       "sebelum mempercayai hasil Milestone 2.")
    print(f"\nOK: {n_tot} pemeriksaan reproduksi lulus ({n_id} identik, {n_bl} sama pada pembulatan laporan, 0 beda). "
          "Milestone 2 berpijak pada hasil Milestone 1 yang sama.")


def uji_antarmuka(buat_model, nama):
    f = 0
    i_va, i_tr = fold_id.index[fold_id == f], fold_id.index[fold_id != f]
    pp_f = buat_praproses().fit(X_pre.loc[i_tr], meta)
    Xtr, Xva = pp_f.transform(X_pre.loc[i_tr], meta), pp_f.transform(X_pre.loc[i_va], meta)
    m = buat_model().fit(Xtr)
    lab_tr, lab_va = np.asarray(m.labels_), np.asarray(m.predict(Xva))
    assert lab_tr.shape == (len(Xtr),) and lab_va.shape == (len(Xva),)
    ekstra = m.ekstra(Xtr, Xva)
    ada_proba = hasattr(m, "predict_proba")
    if ada_proba:
        P = m.predict_proba(Xva)
        assert P.shape == (len(Xva), m.k) and np.allclose(P.sum(axis=1), 1.0)
    mm = metrik_kandidat(Xva, lab_va, Xtr, lab_tr)
    return {"model": nama, "n_latih": len(Xtr), "n_validasi": len(Xva), "jumlah cluster (validasi)": mm["n_cluster"],
            "% noise": round(mm["% noise"], 2), "silhouette (fold 1)": mm["silhouette"],
            "predict_proba OK": "ya" if ada_proba else "-", "kunci ekstra": ", ".join(ekstra)}


def tabel_perbandingan_k3():
    """EXP-12: tabel perbandingan Kandidat 4 pada k = 3."""
    global tabel_k3_gmm, lab, kol
    tabel_k3_gmm = tabel_cv(CV_K3)
    print("\nKandidat 4 vs baseline dan kandidat Milestone 1 pada k = 3 (5-fold CV, validation set; (*) SSE hanya ditampilkan):\n")
    print(tabel_k3_gmm.T.to_string())

    cetak_per_fold(CV_K3, simpan=OUT_DIR / "m2_k3_perfold.csv")
    for lab, kol in [("Silhouette ↑", "silhouette"), ("Davies-Bouldin ↓", "davies_bouldin"), ("% silhouette < 0 ↓", "% sampel silhouette < 0")]:
        print(f"\n=== Selisih {lab} per fold terhadap baseline (kandidat - baseline) ===")
        print(selisih_berpasangan({k: v for k, v in CV_K3.items() if k != NAMA_D3}, kol).to_string())
        selisih_berpasangan({k: v for k, v in CV_K3.items() if k != NAMA_D3}, kol).to_csv(
            OUT_DIR / f"m2_k3_selisih_{kol.replace(' ', '_').replace('%', 'pct').replace('<', 'lt')}.csv")
    tabel_k3_gmm.to_csv(OUT_DIR / "m2_k3_perbandingan.csv")


def tabel_ekstra_gmm(daftar):
    baris = {}
    for nama, cv in daftar.items():
        baris[nama] = {"BIC latih/n ↓": cv["BIC (latih, per sampel)"].mean(),
                       "log-lik. validasi/n ↑": mean_sd(cv["log-likelihood validasi (per sampel)"]),
                       "posterior maks (median)": cv["posterior maks (median)"].mean(),
                       "posterior maks (P10)": cv["posterior maks (P10)"].mean(),
                       "% cluster terkecil": cv["% cluster terkecil"].mean(),
                       "EM konvergen (fold)": f"{int((cv['konvergen (EM)'] >= 1).sum())}/{N_FOLD}",
                       "iterasi EM maks": int(cv["iterasi EM"].max())}
    return pd.DataFrame(baris).T.rename_axis("Model")


# ---------------- Uji H1 (Tabel 2.4): % sampel silhouette < 0 lebih rendah daripada GMM full pada k yang sama, searah di 5 dari 5 fold ----------------
def uji_H1(cv_var, cv_full):
    d = cv_var["% sampel silhouette < 0"].values - cv_full["% sampel silhouette < 0"].values
    return {"% sil < 0 varian": cv_var["% sampel silhouette < 0"].mean(), "% sil < 0 GMM full": cv_full["% sampel silhouette < 0"].mean(),
            "selisih rata-rata": d.mean(), "fold dengan nilai lebih rendah": f"{int((d < 0).sum())}/{N_FOLD}",
            "H1 pada k ini": "dikuatkan" if (d < 0).all() else "tidak dikuatkan"}


def evaluasi_H1_k3():
    """EXP-12: ukuran khusus GMM dan uji H1 pada k = 3."""
    global gmm_k3, uji_H1, H1_K3, n_h1, H1_VERDIK, HIPOTESIS
    gmm_k3 = {NAMA_G1 + " (full, k=3)": CV_K3[NAMA_G1], **{f"{NAMA_4[t]} (k=3)": CV_K3_TIPE[t] for t in TIPE_KOV}}
    print("Ukuran khusus GMM pada k = 3 (fold validasi, rata-rata antar-fold):\n")
    print(tabel_ekstra_gmm(gmm_k3).to_string())
    tabel_ekstra_gmm(gmm_k3).to_csv(OUT_DIR / "m2_k3_ukuran_khusus_gmm.csv")

    uji_H1 = pakai_konteks(ev.uji_H1, globals())   # src/evaluation.py

    H1_K3 = pd.DataFrame({t: uji_H1(CV_K3_TIPE[t], CV_K3[NAMA_G1]) for t in TIPE_KOV}).T
    print("\nUji H1 pada k = 3 (acuan: GMM full, % sampel silhouette < 0 = "
          f"{CV_K3[NAMA_G1]['% sampel silhouette < 0'].mean():.1f} ± {CV_K3[NAMA_G1]['% sampel silhouette < 0'].std(ddof=1):.1f}):")
    print(H1_K3.to_string())
    H1_K3.to_csv(OUT_DIR / "m2_H1_k3.csv")

    n_h1 = int((H1_K3["H1 pada k ini"] == "dikuatkan").sum())
    H1_VERDIK = "dikuatkan" if n_h1 == len(TIPE_KOV) else ("dikuatkan sebagian" if n_h1 > 0 else "ditolak")
    print(f"\nVerdik H1 (k = 3): {H1_VERDIK} ({n_h1} dari {len(TIPE_KOV)} varian terkendala memenuhi aturan).")

    HIPOTESIS = {"H1": {"verdik": H1_VERDIK, "bukti": "pada k=3: " + "; ".join(
        f"{t} {H1_K3.loc[t, '% sil < 0 varian']:.1f}% vs full {H1_K3.loc[t, '% sil < 0 GMM full']:.1f}% ({H1_K3.loc[t, 'fold dengan nilai lebih rendah']} fold lebih rendah)" for t in TIPE_KOV)}}


# Status konvergensi EM
def tidak_konv(cv, max_iter=100):
    return (cv["konvergen (EM)"] < 1) | (cv["iterasi EM"] >= max_iter)


def tabel_konvergensi_em():
    """EXP-13: jumlah fold dengan EM tidak konvergen."""
    global baris, tipe, k, cv, tabel_konv
    baris = []
    for (tipe, k), cv in CV_SAP.items():
        baris.append({"tipe": tipe, "k": k, "fold tidak konvergen": int(tidak_konv(cv).sum()), "iterasi EM maks": int(cv["iterasi EM"].max())})
    tabel_konv = pd.DataFrame(baris).pivot(index="k", columns="tipe", values="fold tidak konvergen")[TIPE_KOV]
    print("Jumlah fold (dari 5) dengan EM tidak konvergen pada max_iter = 100 (konvergen_ = False atau iterasi mencapai batas):")
    print(tabel_konv.to_string())
    tabel_konv.to_csv(OUT_DIR / "m2_gmm_konvergensi_fold.csv")


def ringkas_sapuan_gmm(tipe):
    baris = {}
    for k in K_RENTANG:
        cv = CV_SAP[(tipe, k)]
        baris[k] = {"sil_rata2": cv["silhouette"].mean(), "sil_std": cv["silhouette"].std(ddof=1),
                    "db_rata2": cv["davies_bouldin"].mean(), "db_std": cv["davies_bouldin"].std(ddof=1),
                    "bw_rata2": cv["rasio antar/dalam (B/W)"].mean(), "bw_std": cv["rasio antar/dalam (B/W)"].std(ddof=1),
                    "neg_rata2": cv["% sampel silhouette < 0"].mean(), "neg_std": cv["% sampel silhouette < 0"].std(ddof=1),
                    "pct_terkecil": cv["% cluster terkecil"].mean(),
                    "bic": cv["BIC (latih, per sampel)"].mean(), "ll_val": cv["log-likelihood validasi (per sampel)"].mean(),
                    "post_med": cv["posterior maks (median)"].mean(), "post_p10": cv["posterior maks (P10)"].mean(),
                    "tidak_konv": int(tidak_konv(cv).sum()), "iter_maks": int(cv["iterasi EM"].max())}
    t = pd.DataFrame(baris).T
    t.index = t.index.astype(int)
    t.index.name = "k"
    return t


def tampil_sapuan_gmm(tipe):
    t = SAPUAN[tipe]
    return pd.DataFrame({
        "Silhouette ↑": [f"{a:.3f} ± {s:.3f}" for a, s in zip(t["sil_rata2"], t["sil_std"])],
        "% silhouette < 0 ↓": [f"{a:.1f} ± {s:.1f}" for a, s in zip(t["neg_rata2"], t["neg_std"])],
        "Davies-Bouldin ↓": [f"{a:.3f} ± {s:.3f}" for a, s in zip(t["db_rata2"], t["db_std"])],
        "Rasio B/W ↑": [f"{a:.3f} ± {s:.3f}" for a, s in zip(t["bw_rata2"], t["bw_std"])],
        "% cluster terkecil": t["pct_terkecil"].round(1).values,
        "BIC latih/n ↓": t["bic"].round(3).values,
        "log-lik. validasi/n ↑": t["ll_val"].round(3).values,
        "posterior maks median": t["post_med"].round(3).values,
        "fold tidak konvergen": t["tidak_konv"].values}, index=t.index)


def tabel_sapuan_gmm():
    """EXP-13: tabel sapuan k per tipe kovarians."""
    global semua_sapuan, tipe
    semua_sapuan = []
    for tipe in TIPE_KOV:
        print(f"=== GMM {tipe}: sapuan k (rata-rata ± simpangan baku 5-fold CV; validation set) ===")
        print(tampil_sapuan(tipe).to_string())
        print()
        semua_sapuan.append(tampil_sapuan(tipe).reset_index().assign(tipe=tipe))
    pd.concat(semua_sapuan).to_csv(OUT_DIR / "m2_gmm_terkendala_sapuan.csv", index=False)
    pd.concat([SAPUAN[t].assign(tipe=t) for t in TIPE_KOV]).to_csv(OUT_DIR / "m2_gmm_terkendala_sapuan_angka.csv")


def tabel_ukuran_gmm_train():
    """Tabel ukuran klaster GMM terkendala pada train."""
    global tabel_ukuran_gmm
    tabel_ukuran_gmm = pd.DataFrame(baris).set_index(["Tipe", "k"])
    print(tabel_ukuran_gmm.to_string())
    tabel_ukuran_gmm.to_csv(OUT_DIR / "m2_gmm_terkendala_ukuran_klaster_train.csv")


def uji_H2_pada_k(k):
    if ("GMM full", k) not in CACHE:
        return None
    ll = {t: CV_SAP[(t, k)]["log-likelihood validasi (per sampel)"].mean() for t in TIPE_KOV}
    ll["full"] = CACHE[("GMM full", k)]["log-likelihood validasi (per sampel)"].mean()
    if min(ll["tied"], ll["full"]) > max(ll["diag"], ll["spherical"]):
        v = "dikuatkan"
    elif max(ll["diag"], ll["spherical"]) >= max(ll["tied"], ll["full"]):
        v = "ditolak"
    else:
        v = "sebagian"
    return {"k": k, **{f"log-lik. {t}": ll[t] for t in ["full", "tied", "diag", "spherical"]}, "H2 pada k ini": v}


def tabel_H2():
    return pd.DataFrame([r for r in (uji_H2_pada_k(k) for k in K_RENTANG) if r]).set_index("k")


def evaluasi_H2():
    """Uji H2 dari log-likelihood validasi."""
    global tabel_h2, H2_VERDIK
    tabel_h2 = tabel_H2()
    print("Log-likelihood validasi per sampel (fold validasi) menurut tipe kovarians, pada k yang tersedia:")
    print(tabel_h2.to_string())
    tabel_h2.to_csv(OUT_DIR / "m2_H2_uji_awal.csv")
    H2_VERDIK = tabel_h2.loc[3, "H2 pada k ini"]
    print(f"\nVerdik H2 (k = 3): {H2_VERDIK}. Pada k lain yang tersedia: " +
          ", ".join(f"k={k}: {v}" for k, v in tabel_h2["H2 pada k ini"].items() if k != 3))
    HIPOTESIS["H2"] = {"verdik": H2_VERDIK, "bukti": "log-likelihood validasi/n pada k=3: " + ", ".join(
        f"{t} {tabel_h2.loc[3, f'log-lik. {t}']:.3f}" for t in ["full", "tied", "diag", "spherical"])}


def tampil_hdbscan_acuan():
    """EXP-14: hasil HDBSCAN konfigurasi acuan."""
    global ut
    print("Konfigurasi acuan:", HDB_ACUAN)
    print("\nPer fold validasi:")
    print(cv_hdb_ref[["n_latih", "n_validasi", "n_cluster", "% noise", "% cluster terkecil", "silhouette",
                      "silhouette (noise = kelompok sendiri)"]].round(3).to_string())
    ut = pd.Series(lab_hdb_ref).value_counts().sort_index()
    print("\nData latih penuh (N = 3.450): ukuran klaster (label -1 = noise):")
    print(ut.to_string())
    cv_hdb_ref.to_csv(OUT_DIR / "m2_hdbscan_acuan_per_fold.csv")
    ut.rename("n").to_csv(OUT_DIR / "m2_hdbscan_acuan_ukuran_train.csv")


def tabel_grid_hdbscan():
    """EXP-14: tabel grid HDBSCAN dan syarat kelayakan."""
    global kunci_ref, kol, baris, mcs, ms, metode, cv, tabel_hdb, LAYAK_HDB, n_multi_hdb
    kunci_ref = (HDB_ACUAN["min_cluster_size"], HDB_ACUAN["min_samples"], HDB_ACUAN["metode"])
    for kol in ["silhouette", "% noise", "n_cluster", "silhouette (noise = kelompok sendiri)"]:
        assert np.allclose(CV_HDB[kunci_ref][kol].values.astype(float), cv_hdb_ref[kol].values.astype(float), equal_nan=True), \
            f"Konfigurasi acuan pada grid berbeda dari sel T1 pada '{kol}'"
    print("OK: konfigurasi acuan pada grid identik dengan hasil T1.\n")

    baris = []
    for (mcs, ms, metode), cv in CV_HDB.items():
        baris.append({"min_cluster_size": mcs, "min_samples": ms, "metode": metode,
                      "jumlah cluster (fold)": rentang_int(cv["n_cluster"]),
                      "% noise": round(cv["% noise"].mean(), 1), "% titik tercakup": round(100 - cv["% noise"].mean(), 1),
                      "% cluster terkecil": round(cv["% cluster terkecil"].mean(), 1),
                      "Silhouette (tanpa noise)": mean_sd(cv["silhouette"]),
                      "Silhouette (noise = kelompok)": mean_sd(cv["silhouette (noise = kelompok sendiri)"]),
                      "cluster train penuh | noise": UKURAN_HDB[(mcs, ms, metode)],
                      "memenuhi syarat": "ya" if layak_dbscan(cv) else "tidak",
                      "alasan tidak memenuhi syarat": alasan_tidak_layak(cv)})
    tabel_hdb = pd.DataFrame(baris).set_index(["min_cluster_size", "min_samples", "metode"])
    print("Grid HDBSCAN (5-fold CV, validation set):")
    print(tabel_hdb.to_string())
    tabel_hdb.to_csv(OUT_DIR / "m2_hdbscan_grid.csv")

    LAYAK_HDB = {key: cv for key, cv in CV_HDB.items() if layak_dbscan(cv)}
    n_multi_hdb = sum(int(cv["n_cluster"].min() >= 2) for cv in CV_HDB.values())
    print(f"\nKonfigurasi yang memenuhi semua syarat        : {len(LAYAK_HDB)} dari {len(CV_HDB)}")
    print(f"Konfigurasi dengan >= 2 cluster di setiap fold : {n_multi_hdb} dari {len(CV_HDB)}")


def tabel_grid_dbscan():
    """EXP-14: grid DBSCAN Milestone 1 diulang dan DBSCAN lawan HDBSCAN."""
    global baris, ms, q, cv, tabel_db, n_layak_db, n_multi_db, cocok_m1, sbs
    baris = []
    for (ms, q), cv in CV_DB.items():
        baris.append({"min_samples": ms, "eps = persentil ke-": q, "eps rata-rata": round(cv["eps"].mean(), 2),
                      "jumlah cluster": rentang_int(cv["n_cluster"]), "% noise": round(cv["% noise"].mean(), 1),
                      "% cluster terkecil": round(cv["% cluster terkecil"].mean(), 1),
                      "Silhouette (tanpa noise)": mean_sd(cv["silhouette"]),
                      "Silhouette (noise = kelompok)": mean_sd(cv["silhouette (noise = kelompok sendiri)"]),
                      "memenuhi syarat": "ya" if layak_dbscan(cv) else "tidak", "alasan tidak memenuhi syarat": alasan_tidak_layak(cv)})
    tabel_db = pd.DataFrame(baris).set_index(["min_samples", "eps = persentil ke-"])
    print(tabel_db.to_string())
    tabel_db.to_csv(OUT_DIR / "m2_dbscan_grid_m1_diulang.csv")

    n_layak_db = int(sum(layak_dbscan(cv) for cv in CV_DB.values()))
    n_multi_db = int(sum(cv["n_cluster"].min() >= 2 for cv in CV_DB.values()))
    cocok_m1 = (n_layak_db == 0) and (n_multi_db == 4)
    print(f"\nDBSCAN: memenuhi syarat {n_layak_db}/16 (UTS: 0/16); >= 2 cluster di tiap fold {n_multi_db}/16 (UTS: 4/16) -> "
          f"{'sesuai laporan UTS' if cocok_m1 else 'BERBEDA dari laporan UTS'}")
    if not cocok_m1:
        warnings.warn("Grid DBSCAN yang dijalankan ulang berbeda dari pernyataan laporan UTS (0/16 layak; 4/16 dengan >= 2 cluster per fold). Periksa lingkungan.")

    sbs = pd.DataFrame({
        "DBSCAN (Milestone 1)": {"jumlah konfigurasi": len(CV_DB), "dengan >= 2 cluster di tiap fold": n_multi_db, "memenuhi semua syarat": n_layak_db,
                                 "% noise terendah": min(cv["% noise"].mean() for cv in CV_DB.values()),
                                 "% noise tertinggi": max(cv["% noise"].mean() for cv in CV_DB.values())},
        "HDBSCAN (Milestone 2)": {"jumlah konfigurasi": len(CV_HDB), "dengan >= 2 cluster di tiap fold": n_multi_hdb, "memenuhi semua syarat": len(LAYAK_HDB),
                                  "% noise terendah": min(cv["% noise"].mean() for cv in CV_HDB.values()),
                                  "% noise tertinggi": max(cv["% noise"].mean() for cv in CV_HDB.values())}})
    print("\nDBSCAN vs HDBSCAN pada kriteria kelayakan yang sama:")
    print(sbs.to_string())
    sbs.to_csv(OUT_DIR / "m2_dbscan_vs_hdbscan.csv")


def pilih_k_aturan(t):
    """Aturan Tabel 3.4 butir 1: filter ukuran >= 5%, silhouette tertinggi, lalu k terkecil dalam satu simpangan baku."""
    layak = t[t["pct_terkecil"] >= SYARAT_UKURAN_MIN]
    if layak.empty:
        return None
    k_terbaik = int(layak["sil_rata2"].idxmax())
    batas = layak.loc[k_terbaik, "sil_rata2"] - layak.loc[k_terbaik, "sil_std"]
    return int(layak.index[layak["sil_rata2"] >= batas].min())


def ringkas_pilihan(t):
    layak = t[t["pct_terkecil"] >= SYARAT_UKURAN_MIN]
    if layak.empty:
        return None
    k_apl = pilih_k_aturan(t)
    pemeriksa = {"k silhouette tertinggi": int(layak["sil_rata2"].idxmax()),
                 "k Davies-Bouldin terendah": int(layak["db_rata2"].idxmin()),
                 "k BIC terendah": int(layak["bic"].idxmin()),
                 "k log-lik. validasi tertinggi": int(layak["ll_val"].idxmax())}
    tdk_sepakat = [n.replace("k ", "") for n, v in pemeriksa.items() if v != k_apl]
    return {"k terpilih (aturan utama)": k_apl, **pemeriksa,
            "k layak (cluster terkecil >= 5%)": ",".join(str(int(x)) for x in layak.index),
            "pemeriksa tidak sepakat dengan k terpilih": ", ".join(tdk_sepakat) if tdk_sepakat else "-"}


def tabel_perbandingan_terpilih():
    """EXP-16: Tabel A (k=3), Tabel B (terpilih), dan selisih per fold."""
    global CV_TABEL_A, tabel_A, tabel_B, SEL, lab, kol
    # ---------- Tabel A: k = 3 ----------
    CV_TABEL_A = {**CV_K3, "Kandidat 5: HDBSCAN (acuan T1)": cv_hdb_ref}
    tabel_A = tabel_cv(CV_TABEL_A)
    print("TABEL A. Pengaturan dasar (k = 3; HDBSCAN dan DBSCAN tidak punya k). 5-fold CV, validation set. (*) SSE hanya ditampilkan:\n")
    print(tabel_A.T.to_string())
    print("\nSilhouette HDBSCAN acuan dengan noise sebagai kelompok sendiri:", mean_sd(cv_hdb_ref["silhouette (noise = kelompok sendiri)"]))
    tabel_A.to_csv(OUT_DIR / "m2_perbandingan_k3.csv")
    tabel_angka(CV_TABEL_A).to_csv(OUT_DIR / "m2_perbandingan_k3_angka.csv")

    # ---------- Tabel B: konfigurasi terpilih ----------
    tabel_B = tabel_cv(CV_ALL)
    print("\n\nTABEL B. Konfigurasi terpilih (5-fold CV, validation set):\n")
    print(tabel_B.T.to_string())
    tabel_B.to_csv(OUT_DIR / "m2_perbandingan_terpilih.csv")
    tabel_angka(CV_ALL).to_csv(OUT_DIR / "m2_perbandingan_terpilih_angka.csv")
    cetak_per_fold(CV_ALL, simpan=OUT_DIR / "m2_perbandingan_terpilih_perfold.csv")

    SEL = {}
    for lab, kol in [("Silhouette ↑", "silhouette"), ("Davies-Bouldin ↓", "davies_bouldin"), ("% silhouette < 0 ↓", "% sampel silhouette < 0")]:
        SEL[kol] = selisih_berpasangan(CV_ALL, kol, acuan=NAMA_BASE)
        print(f"\n=== Selisih {lab} per fold terhadap baseline k = 3 (konfigurasi - baseline) ===")
        print(SEL[kol].to_string())
        SEL[kol].to_csv(OUT_DIR / f"m2_selisih_vs_baseline_{kol.replace(' ', '_').replace('%', 'pct').replace('<', 'lt')}.csv")


def evaluasi_ketahanan_1nn():
    """EXP-16: uji ketahanan aturan 1-NN."""
    global sil_bawaan, baris, nama, asli, nn, tabel_1nn, kelas, kw
    def sil_bawaan(nama):
        cv = CV_ALL[nama]
        return cv["silhouette"]

    baris = {}
    for nama in ALL_KONFIG:
        asli, nn = sil_bawaan(nama), CV_NN[nama]
        baris[nama] = {"Silhouette CV (aturan bawaan)": mean_sd(asli), "Silhouette CV (1-NN untuk semua)": mean_sd(nn),
                       "Δ vs baseline (bawaan)": "-" if nama == NAMA_BASE else f"{asli.mean() - sil_bawaan(NAMA_BASE).mean():+.3f}",
                       "Δ vs baseline (1-NN)": "-" if nama == NAMA_BASE else f"{nn.mean() - CV_NN[NAMA_BASE].mean():+.3f}"}
    tabel_1nn = pd.DataFrame(baris).T
    print(tabel_1nn.to_string())
    tabel_1nn.to_csv(OUT_DIR / "m2_ketahanan_1nn.csv")

    # Pemeriksaan: untuk HDBSCAN, aturan bawaan = 1-NN, jadi silhouette (tanpa noise) harus sama
    for nama, (kelas, kw) in ALL_KONFIG.items():
        if kelas is HDBSCANKandidat:
            assert np.allclose(CV_ALL[nama]["silhouette"].to_numpy(float), CV_NN[nama].to_numpy(float), equal_nan=True), "HDBSCAN: bawaan dan 1-NN harus sama"
            print(f"OK: {nama}: aturan bawaan identik dengan 1-NN, seperti dirancang.")


def evaluasi_ari_antarmodel():
    """EXP-16: ARI antar-partisi pada train."""
    global ada_cl, nama_, ari_tab
    ada_cl = {n: l[l != -1].nunique() >= 2 for n, l in lab_semua.items()}
    nama_ = list(lab_semua)
    ari_tab = pd.DataFrame([[adjusted_rand_score(lab_semua[a], lab_semua[c]) if ada_cl[a] and ada_cl[c] else np.nan
                             for c in nama_] for a in nama_], index=nama_, columns=nama_)
    print("ARI antar-partisi (train penuh; noise = kelompok sendiri; NaN = < 2 cluster):")
    print(ari_tab.round(3).to_string())
    ari_tab.to_csv(OUT_DIR / "m2_ari_antarmodel.csv")


def tabel_stabilitas():
    """EXP-17: tabel stabilitas ARI."""
    global baris, nama, a_seed, a_sub, a_kecil, tabel_stab
    baris = {}
    for nama, (a_seed, a_sub, a_kecil) in STAB.items():
        baris[nama] = {"ARI seed: rata-rata": f"{np.mean(a_seed):.3f}" if a_seed else "tidak relevan (deterministik)",
                       "ARI seed: minimum": f"{np.min(a_seed):.3f}" if a_seed else "-",
                       "ARI subsampel 80%: rata-rata": f"{np.mean(a_sub):.3f}",
                       "ARI subsampel 80%: minimum": f"{np.min(a_sub):.3f}",
                       "% cluster terkecil pada subsampel (min–maks)": (f"{np.nanmin(a_kecil):.1f} – {np.nanmax(a_kecil):.1f}" if not np.all(np.isnan(a_kecil)) else "tidak ada cluster")}
    tabel_stab = pd.DataFrame(baris).T
    print(tabel_stab.to_string())
    tabel_stab.to_csv(OUT_DIR / "m2_stabilitas.csv")


def evaluasi_ami():
    """EXP-17: AMI dengan variabel penjelas."""
    global ami_semua, nama, lab, r, v, ada, tabel_ami
    ami_semua = {}
    for nama, lab in lab_semua.items():
        if not ada_cl[nama]:
            continue
        r = {}
        for v in VAR_PENJELAS:
            ada = profil_tr[v].notna()
            r[v] = adjusted_mutual_info_score(profil_tr.loc[ada, v].astype(str), lab[ada])
        ami_semua[nama] = r
    tabel_ami = pd.DataFrame(ami_semua)
    print("AMI antara klaster dan variabel penjelas (train; bukan ground truth):")
    print(tabel_ami.round(3).to_string())
    tabel_ami.to_csv(OUT_DIR / "m2_ami.csv")


def evaluasi_klaim(nama):
    if nama in KONFIG_ANALISIS:   # HDBSCAN yang tidak memenuhi kelayakan: analisis saja, tanpa klaim (Tabel 3.4 butir 3 dan 5)
        return {"konfigurasi": nama, "acuan": "-", "klaim": "tidak dinilai (analisis saja; tidak memenuhi kelayakan)"}
    kelas, kw = ALL_KONFIG[nama]
    cv = CV_ALL[nama]
    if kelas is HDBSCANKandidat:
        kol_sil = "silhouette (noise = kelompok sendiri)"
        kk = int(cv["n_cluster"].min()) if cv["n_cluster"].min() == cv["n_cluster"].max() else None
        sil_nn = cv[kol_sil]                      # aturan bawaan HDBSCAN sudah 1-NN
    else:
        kol_sil = "silhouette"
        kk = kw["k"] if "k" in kw else K_BASELINE
        sil_nn = CV_NN[nama]
    if kk is None or kk not in K_RENTANG:
        return {"konfigurasi": nama, "acuan": "tidak ada K-Means pada k yang sama", "klaim": "tidak dinilai (butir 6)"}
    acuan = cv_ref("K-Means", kk)
    acuan_nn = nn_ref("K-Means", kk)
    d_sil = cv[kol_sil].to_numpy(float) - acuan["silhouette"].to_numpy(float)
    a = bool(np.nanmean(d_sil) > AMBANG_SELISIH_SIL and np.all(d_sil > 0))
    b_db = bool(cv["davies_bouldin"].mean() <= acuan["davies_bouldin"].mean())
    b_neg = bool(cv["% sampel silhouette < 0"].mean() <= acuan["% sampel silhouette < 0"].mean())
    b = b_db and b_neg
    d_nn = float(np.nanmean(sil_nn.to_numpy(float)) - acuan_nn.mean())
    c = bool(d_nn > 0)
    kecil = float(cv["% cluster terkecil"].mean())
    ari_sub = float(np.mean(STAB[nama][1]))
    d = bool(kecil >= SYARAT_UKURAN_MIN and ari_sub >= AMBANG_ARI_SUBSAMPEL)
    nama_acuan = "baseline K-Means (k=3)" if kk == K_BASELINE else f"K-Means (k={kk})"
    if a and b and c and d:
        klaim = f"LEBIH BAIK dari {nama_acuan} (a-d terpenuhi)"
    else:
        gagal = [n for n, ok in zip("abcd", [a, b, c, d]) if not ok]
        klaim = "TIDAK lebih baik" if not any([a, b, c, d]) else f"KOMPROMI (syarat tidak terpenuhi: {', '.join(gagal)})"
        klaim += f" terhadap {nama_acuan}"
    return {"konfigurasi": nama, "acuan": nama_acuan, "k": kk,
            "(a) Δ silhouette rata-rata": float(np.nanmean(d_sil)), "(a) fold positif": f"{int((d_sil > 0).sum())}/{N_FOLD}", "(a)": "ya" if a else "tidak",
            "(b) Δ Davies-Bouldin": float(cv['davies_bouldin'].mean() - acuan['davies_bouldin'].mean()),
            "(b) Δ % sil<0": float(cv['% sampel silhouette < 0'].mean() - acuan['% sampel silhouette < 0'].mean()), "(b)": "ya" if b else "tidak",
            "(c) Δ silhouette 1-NN": d_nn, "(c)": "ya" if c else "tidak",
            "(d) % cluster terkecil": kecil, "(d) ARI subsampel": ari_sub, "(d)": "ya" if d else "tidak",
            "klaim": klaim}


def tabel_evaluasi_klaim():
    """EXP-16: tabel evaluasi klaim (Tabel 3.4 butir 5)."""
    global NAMA_M2_ANALISIS, hasil_klaim, n, r, kol_s, tabel_klaim
    NAMA_M2_ANALISIS = list(KONFIG_M2) + list(KONFIG_ANALISIS)
    hasil_klaim = []
    for n in NAMA_M2_ANALISIS:
        r = evaluasi_klaim(n)
        # deskriptif butir 6: selisih terhadap baseline k = 3 (tanpa klaim bila k berbeda)
        kol_s = "silhouette (noise = kelompok sendiri)" if ALL_KONFIG[n][0] is HDBSCANKandidat else "silhouette"
        r["Δ silhouette vs baseline k=3 (deskriptif; tanpa klaim bila k berbeda)"] = float(CV_ALL[n][kol_s].mean() - cv_k["silhouette"].mean())
        hasil_klaim.append(r)
    tabel_klaim = pd.DataFrame(hasil_klaim).set_index("konfigurasi")
    print("Evaluasi klaim (Tabel 3.4 butir 5), pada k yang sama dengan K-Means:")
    print(tabel_klaim.T.to_string())
    tabel_klaim.to_csv(OUT_DIR / "m2_evaluasi_klaim.csv")


def evaluasi_H1_H2_k_terpilih():
    """H1 pada k terpilih dan pembaruan H2."""
    global baris, tipe, k, H1_KSEL, tabel_h2
    # H1 pada k terpilih (pemeriksaan ketahanan): varian vs GMM full pada k yang sama
    baris = {}
    for tipe in TIPE_KOV:
        if PILIHAN[tipe] is None:
            continue
        k = PILIHAN[tipe]["k terpilih (aturan utama)"]
        baris[f"{tipe} (k={k})"] = uji_H1(CV_SAP[(tipe, k)], cv_ref("GMM full", k))
    if baris:
        H1_KSEL = pd.DataFrame(baris).T
        print("H1 pada k terpilih tiap tipe (pembanding: GMM full pada k yang sama):")
        print(H1_KSEL.to_string())
        H1_KSEL.to_csv(OUT_DIR / "m2_H1_pada_k_terpilih.csv")
        HIPOTESIS["H1"]["bukti"] += " | pada k terpilih: " + "; ".join(f"{i} {r['H1 pada k ini']}" for i, r in H1_KSEL.iterrows())

    # Perbarui uji H2 di k terpilih (GMM full kini tersedia pada k terpilih)
    tabel_h2 = tabel_H2()
    print("\nH2 pada semua k yang tersedia (setelah pembanding full pada k terpilih dilatih):")
    print(tabel_h2.to_string())
    tabel_h2.to_csv(OUT_DIR / "m2_H2_per_k.csv")
    HIPOTESIS["H2"]["bukti"] += " | per k: " + ", ".join(f"k={k}: {v}" for k, v in tabel_h2["H2 pada k ini"].items())


def cv_desk(nama, k):
    if nama in ("K-Means", "Ward", "GMM full"):
        return cv_ref(nama, k)                       # cache; dilatih dan dicatat bila belum ada
    return CV_SAP[(nama.split()[1], k)]              # varian terkendala: dari sapuan 9.2


def stab_desk(kelas, kw):
    if kelas is KMeansKontrol and kw == {"k": K_BASELINE}:
        return STAB[NAMA_BASE]
    for n, (kl, kwn) in ALL_KONFIG.items():
        if kl is kelas and kwn == kw and n in STAB:
            return STAB[n]
    kunci = (kelas.__name__, tuple(sorted(kw.items())))
    if kunci not in STAB_DESK:
        _, a_seed, a_sub, a_kecil = stabilitas_model(kelas, kw)
        STAB_DESK[kunci] = (a_seed, a_sub, a_kecil)
    return STAB_DESK[kunci]


def ami_geo(lab):
    return adjusted_mutual_info_score(profil_tr.loc[ada_geo, "geo"].astype(str), lab[ada_geo])


def evaluasi_H2_setelah_deskriptif():
    """Pembaruan H2 setelah tabel deskriptif."""
    global tabel_h2
    # Perbarui uji H2: GMM full kini tersedia pada k = 4 (verdik utama tetap di k = 3)
    tabel_h2 = tabel_H2()
    print("\nH2 pada semua k yang tersedia (diperbarui setelah 10.6):")
    print(tabel_h2.to_string())
    tabel_h2.to_csv(OUT_DIR / "m2_H2_per_k.csv")
    HIPOTESIS["H2"]["bukti"] = HIPOTESIS["H2"]["bukti"].split(" | per k:")[0] + " | per k: " + ", ".join(f"k={k}: {v}" for k, v in tabel_h2["H2 pada k ini"].items())


def tabel_deskriptif_k234():
    """Tabel pivot deskriptif k = 2, 3, 4."""
    global pivot_desk, kol, judul, fmt
    def pivot_desk(kol, fmt):
        t = DESK.pivot(index="Keluarga", columns="k", values=kol).reindex(list(KEL_DESK))
        return t.apply(lambda c: c.map(lambda v: fmt.format(v)))

    print("TABEL DESKRIPTIF k = 2, 3, 4 (5-fold CV, fold validasi; ARI dan AMI pada data latih). Baseline Milestone 1 = K-Means k = 3.")
    print("Tidak ada klaim 'lebih baik' dan tidak ada pemilihan k pada tabel ini.\n")
    for kol, judul, fmt in [("sil_rata2", "Silhouette CV (rata-rata) ↑", "{:.3f}"), ("sil_std", "Silhouette CV (std antar-fold)", "{:.3f}"),
                            ("pct_neg", "% sampel silhouette < 0 ↓", "{:.1f}"), ("db", "Davies-Bouldin ↓", "{:.3f}"),
                            ("pct_terkecil", "% klaster terkecil (fold validasi)", "{:.1f}"),
                            ("ari_sub", "ARI subsampel 80% (rata-rata) ↑", "{:.3f}"), ("ari_sub_min", "ARI subsampel 80% (minimum)", "{:.3f}"),
                            ("ami_geo", "AMI terhadap geo (bukan ground truth)", "{:.3f}")]:
        print(f"=== {judul} ===")
        print(pivot_desk(kol, fmt).to_string())
        print()
    DESK.to_csv(OUT_DIR / "m2_perbandingan_k234_deskriptif.csv", index=False)


def evaluasi_posterior_perbatasan():
    """EXP-18: posterior GMM dan kota perbatasan."""
    global baris, nama, kelas, kw, m, lab, P, pmax, s, neg, rho, cv, tabel_posterior
    baris = {}
    for nama, (kelas, kw) in ALL_KONFIG.items():
        if kelas is not GMMTerkendala:
            continue
        m = MODEL_TRAIN[nama]
        lab = lab_semua[nama]
        P = m.predict_proba(X_train_s)
        pmax = P.max(axis=1)
        s = silhouette_samples(X_train_s.values, np.asarray(m.labels_))
        neg = s < 0
        rho = spearmanr(pmax, s)[0]
        cv = CV_ALL[nama]
        baris[nama] = {"posterior maks median (validasi)": cv["posterior maks (median)"].mean(),
                       "posterior maks P10 (validasi)": cv["posterior maks (P10)"].mean(),
                       "% train posterior < 0,6": 100 * (pmax < 0.6).mean(), "% train posterior < 0,8": 100 * (pmax < 0.8).mean(),
                       "% train posterior < 0,9": 100 * (pmax < 0.9).mean(),
                       "% train silhouette < 0": 100 * neg.mean(),
                       "Spearman (posterior, silhouette)": rho,
                       "% silhouette<0 dengan posterior<0,8": 100 * (pmax[neg] < 0.8).mean() if neg.any() else np.nan}
    tabel_posterior = pd.DataFrame(baris).T
    print(tabel_posterior.to_string())
    tabel_posterior.to_csv(OUT_DIR / "m2_posterior_perbatasan.csv")


def profil_perbatasan(nama):
    lab = lab_semua[nama]
    ada = lab != -1
    s = pd.Series(silhouette_samples(X_train_s.loc[ada].values, lab[ada].values), index=lab[ada].index)
    neg = s < 0
    pt = profil_tr.loc[s.index]
    print(f"\n==================== {nama} ====================")
    print(f"Kota silhouette negatif: {int(neg.sum())} dari {len(s)} ({100 * neg.mean():.1f}%)")
    for v in ["geo", "size_class", "d_fee"]:
        t = pd.concat([(pt.loc[neg, v].value_counts(normalize=True) * 100).rename("perbatasan (%)"),
                       (pt[v].value_counts(normalize=True) * 100).rename("seluruh train (%)")], axis=1).fillna(0)
        print(f"\nKomposisi menurut {v}:")
        print(t.round(1).to_string())
        t.to_csv(OUT_DIR / f"m2_perbatasan_{''.join(ch if ch.isalnum() else '_' for ch in nama)[:60]}_{v}.csv")
    reg = pd.DataFrame({"n kota": pt.groupby("region_impute").size(), "n perbatasan": neg.groupby(pt["region_impute"]).sum()})
    reg = reg[reg["n kota"] >= 30]
    reg["% perbatasan"] = 100 * reg["n perbatasan"] / reg["n kota"]
    print("\nLima region dengan porsi kota perbatasan tertinggi (region dengan >= 30 kota):")
    print(reg.sort_values("% perbatasan", ascending=False).head(5).round(1).to_string())
    reg.sort_values("% perbatasan", ascending=False).head(5).to_csv(
        OUT_DIR / f"m2_perbatasan_{''.join(ch if ch.isalnum() else '_' for ch in nama)[:60]}_region.csv")
    return {"nama": nama, "n_perbatasan": int(neg.sum()), "persen_perbatasan": 100 * neg.mean()}


def evaluasi_profil_klaster():
    """EXP-18: ukuran dan profil klaster."""
    global PROFIL_KLASTER, nama, lab, ada, ukuran, cen, med, stem
    PROFIL_KLASTER = {}
    for nama in NAMA_11:
        if not ada_cl[nama]:
            print(f"\n{nama}: kurang dari 2 cluster, profil dilewati.")
            continue
        lab = lab_semua[nama]
        ada = lab != -1
        ukuran = lab.value_counts().sort_index()
        cen = X_train_s[ada].groupby(lab[ada]).mean()
        med = X_train_imp[ada].groupby(lab[ada]).median()
        med["csor_share"] = (X_train_imp["csor"] / (X_train_imp["cres"] + X_train_imp["csor"]))[ada].groupby(lab[ada]).median()
        med["pop"] = dfp.loc[lab[ada].index, "pop"].astype(float).groupby(lab[ada]).median()
        PROFIL_KLASTER[nama] = {"ukuran": ukuran, "centroid": cen, "median": med}
        print(f"\n==================== {nama} ====================")
        print("Ukuran cluster (train; -1 = noise):")
        print(pd.DataFrame({"n": ukuran, "persen": (100 * ukuran / ukuran.sum()).round(1)}).to_string())
        print("\nCentroid (rata-rata z-score) per cluster:")
        print(cen.round(2).to_string())
        print("\nMedian fitur per cluster (satuan asli, setelah imputasi):")
        print(med.round(2).to_string())
        stem = "".join(ch if ch.isalnum() else "_" for ch in nama)[:60]
        cen.to_csv(OUT_DIR / f"m2_profil_{stem}_centroid_z.csv")
        pd.DataFrame({"n": ukuran, "persen": (100 * ukuran / ukuran.sum()).round(1)}).to_csv(OUT_DIR / f"m2_profil_{stem}_ukuran.csv")
        med.assign(n=ukuran).to_csv(OUT_DIR / f"m2_profil_{stem}_median_asli.csv")


def evaluasi_gradien_pc1():
    """EXP-18: AUC PC1-PC3 dan muatan PCA."""
    global baris, nama, lab, y, r, pc, a, tabel_gradien, muatan
    baris = {}
    for nama in ALL_KONFIG:
        lab = lab_semua[nama]
        if (lab == -1).any() or lab.nunique() != 2:
            continue
        y = (lab.values == lab.max()).astype(int)
        r = {}
        for pc in ["PC1", "PC2", "PC3"]:
            a = roc_auc_score(y, SKOR_PC[pc].values)
            r[f"AUC {pc}"] = max(a, 1 - a)
        r["korelasi |label, PC1|"] = abs(np.corrcoef(y, SKOR_PC["PC1"].values)[0, 1])
        r["bacaan"] = "pemotongan sepanjang PC1 (gradien)" if (r["AUC PC1"] >= 0.90 and r["AUC PC1"] > max(r["AUC PC2"], r["AUC PC3"])) else "tidak didominasi satu komponen"
        baris[nama] = r
    tabel_gradien = pd.DataFrame(baris).T
    print("Pemeriksaan gradien PC1 pada partisi dua klaster (train):")
    print(tabel_gradien.to_string() if len(tabel_gradien) else "Tidak ada partisi dua klaster tanpa noise.")
    tabel_gradien.to_csv(OUT_DIR / "m2_gradien_pc1.csv")

    muatan = pd.DataFrame(pca.components_.T, index=FITUR, columns=["PC1", "PC2", "PC3"])
    print("\nMuatan (loading) tiap fitur pada tiga komponen pertama:")
    print(muatan.round(2).sort_values("PC1", key=abs, ascending=False).to_string())
    muatan.to_csv(OUT_DIR / "m2_pca_muatan.csv")


def tabel_verdik_hipotesis():
    """Verdik hipotesis H1-H3 dan deviasi."""
    global tabel_hip, h, r
    tabel_hip = pd.DataFrame(HIPOTESIS).T[["verdik", "bukti"]]
    print("Verdik hipotesis:")
    for h, r in tabel_hip.iterrows():
        print(f"\n{h}: {r['verdik'].upper()}\n   {r['bukti']}")
    tabel_hip.to_csv(OUT_DIR / "m2_hipotesis.csv")

    print("\n\nDeviasi dari rancangan (Tabel 3.4 butir 8):")
    print("\n".join(f"- {d}" for d in DEVIASI) if DEVIASI else "- tidak ada")
    print("\nPelatihan tambahan di luar T0 (model pembanding pada k yang sama):")
    print("\n".join(f"- {p}" for p in PELATIHAN_TAMBAHAN) if PELATIHAN_TAMBAHAN else "- tidak ada")


def hitung_n_params_m3(model, d):
    '''Menghitung jumlah parameter bebas model untuk analisis kompleksitas lintas dimensi fitur d.'''
    if isinstance(model, KMeansKontrol):
        return int(model.k * d)
    if isinstance(model, GMMTerkendala):
        mean_p = model.k * d
        weight_p = model.k - 1
        if model.covariance_type == "full":
            cov_p = model.k * d * (d + 1) // 2
        elif model.covariance_type == "tied":
            cov_p = d * (d + 1) // 2
        elif model.covariance_type == "diag":
            cov_p = model.k * d
        elif model.covariance_type == "spherical":
            cov_p = model.k
        else:
            raise ValueError(model.covariance_type)
        return int(mean_p + cov_p + weight_p)
    return np.nan


def cv_m3(buat_model, mode_fe=False, selektor_factory=None, pakai_1nn=False):
    '''5-fold CV anti-leakage pada fold beku Milestone 1.
    Preprocessing, Feature Engineering, dan Feature Selection semuanya di-fit ulang hanya pada 4 fold latih.'''
    baris = []
    fitur_fold = {}
    for f in range(N_FOLD):
        i_va = fold_id.index[fold_id == f]
        i_tr = fold_id.index[fold_id != f]
        pp_f = PraprosesSampahM3(mode_fe=mode_fe).fit(X_pre.loc[i_tr], meta)
        Xtr  = pp_f.transform(X_pre.loc[i_tr], meta)
        Xva  = pp_f.transform(X_pre.loc[i_va], meta)

        if selektor_factory is not None:
            sel  = selektor_factory().fit(Xtr)
            cols = list(sel.selected_features_)
            Xtr  = Xtr[cols]
            Xva  = Xva[cols]
        else:
            cols = list(Xtr.columns)

        fitur_fold[f + 1] = cols
        t0 = time.perf_counter()
        m = buat_model().fit(Xtr)
        waktu_fit = time.perf_counter() - t0
        lab_tr = np.asarray(m.labels_)
        if pakai_1nn:
            idx_nn = NearestNeighbors(n_neighbors=1).fit(Xtr.values).kneighbors(Xva.values)[1][:, 0]
            lab_va = lab_tr[idx_nn]
        else:
            lab_va = np.asarray(m.predict(Xva))

        met = metrik_kandidat(Xva, lab_va, Xtr, lab_tr)
        met["silhouette (fold latih)"] = metrik_kandidat(Xtr, lab_tr, Xtr, lab_tr)["silhouette"]
        met["n_fitur"] = len(cols)
        met["n_params"] = hitung_n_params_m3(m, len(cols))
        met["waktu_fit_detik"] = waktu_fit
        if hasattr(m, "ekstra") and not pakai_1nn:
            met.update(m.ekstra(Xtr, Xva))
        baris.append({"fold": f, "n_latih": len(Xtr), "n_validasi": len(Xva), **met})
    return pd.DataFrame(baris).set_index("fold"), fitur_fold


def hitung_vif(df_num):
    '''Menghitung Variance Inflation Factor (VIF) dari invers matriks korelasi.'''
    corr = df_num.corr().values
    inv_corr = np.linalg.pinv(corr)
    return pd.Series(np.diag(inv_corr), index=df_num.columns, name="VIF")


def analisis_fitur_orig():
    """EXP-20: ringkasan 11 fitur, korelasi, VIF, dan energi PCA."""
    global X_tr_raw_m3, Xw_tr_m3, X_tr_mm_m3, sp_tr_m3, pr_tr_m3, vif_orig, pca_fa, pca_e3
    global mean_abs_r, max_abs_r, tabel_fa, mask_u, pas_corr, pas_tinggi
    X_tr_raw_m3 = X_pre.loc[idx_train].copy()
    Xw_tr_m3    = pp._winsor(pp._log(X_train_imp))
    X_tr_mm_m3  = pd.DataFrame(MinMaxScaler().fit_transform(Xw_tr_m3), index=X_tr_raw_m3.index, columns=FITUR_ORIG_M3)

    sp_tr_m3  = X_train_imp.corr(method="spearman")
    pr_tr_m3  = X_train_s.corr(method="pearson")
    vif_orig  = hitung_vif(X_train_s)

    pca_fa    = PCA(n_components=3, random_state=SEED).fit(X_train_s)
    pca_e3    = pd.Series((pca_fa.components_.T ** 2) @ pca_fa.explained_variance_ratio_, index=FITUR_ORIG_M3, name="PCA_energy_3PC")
    mean_abs_r = (pr_tr_m3.abs().sum(axis=1) - 1.0) / (len(FITUR_ORIG_M3) - 1)
    max_abs_r  = (pr_tr_m3.abs() - np.eye(len(FITUR_ORIG_M3))).max(axis=1)

    tabel_fa = pd.DataFrame({
        "Blok": [KELOMPOK_BLOK[c] for c in FITUR_ORIG_M3],
        "Tipe": [str(X_tr_raw_m3[c].dtype) for c in FITUR_ORIG_M3],
        "Missing (n)": X_tr_raw_m3.isna().sum().values,
        "Missing (%)": (100 * X_tr_raw_m3.isna().mean()).round(2).values,
        "Median (asli)": X_train_imp.median().round(2).values,
        "IQR (asli)": (X_train_imp.quantile(0.75) - X_train_imp.quantile(0.25)).round(2).values,
        "Skew (asli)": X_train_imp.skew().round(2).values,
        "Skew (setelah PP)": X_train_s.skew().round(2).values,
        "Var (MinMax 0-1)": X_tr_mm_m3.var().round(4).values,
        "VIF (z-score)": vif_orig.round(2).values,
        "Mean |r|": mean_abs_r.round(3).values,
        "Max |r|": max_abs_r.round(3).values,
        "PCA Energy (3PC)": pca_e3.round(4).values,
    }, index=FITUR_ORIG_M3)
    tabel_fa.index.name = "Fitur"
    tabel_fa.to_csv(OUT_DIR_M3 / "m3_feature_analysis_ringkasan.csv")

    print("=== Ringkasan Feature Analysis 11 Fitur Original (Data Latih N = 3.450) ===")
    print(tabel_fa.to_string())

    mask_u = np.triu(np.ones(pr_tr_m3.shape, dtype=bool), k=1)
    pas_corr = pd.DataFrame({
        "Pearson (z-score)": pr_tr_m3.where(mask_u).stack(),
        "Spearman (imputasi)": sp_tr_m3.where(mask_u).stack(),
    })
    pas_corr["abs_r"] = pas_corr["Pearson (z-score)"].abs()
    pas_tinggi = pas_corr[pas_corr["abs_r"] >= 0.45].sort_values("abs_r", ascending=False).drop(columns="abs_r")
    pas_tinggi.to_csv(OUT_DIR_M3 / "m3_korelasi_tinggi_orig.csv")
    print("\n=== Pasangan Fitur dengan Korelasi |r| >= 0,45 (Data Latih) ===")
    print(pas_tinggi.round(3).to_string())


def unsupervised_permutation_importance(buat_model, mode_fe=False, n_repeats=30):
    '''Model-agnostic unsupervised permutation importance pada 5-fold CV (fold validasi).'''
    rng = np.random.default_rng(SEED)
    fitur_list = FITUR_ENG_ALL if mode_fe else FITUR_ORIG_M3
    drop_sil = {c: [] for c in fitur_list}
    shift_ari = {c: [] for c in fitur_list}

    for f in range(N_FOLD):
        i_va = fold_id.index[fold_id == f]
        i_tr = fold_id.index[fold_id != f]
        pp_f = PraprosesSampahM3(mode_fe=mode_fe).fit(X_pre.loc[i_tr], meta)
        Xtr  = pp_f.transform(X_pre.loc[i_tr], meta)
        Xva  = pp_f.transform(X_pre.loc[i_va], meta)

        m = buat_model().fit(Xtr)
        lab_base = np.asarray(m.predict(Xva))
        sil_base = silhouette_score(Xva.values, lab_base)
        Xva_arr  = Xva.values

        for idx_col, col in enumerate(fitur_list):
            s_reps, a_reps = [], []
            for _ in range(n_repeats):
                Xp = Xva_arr.copy()
                Xp[:, idx_col] = rng.permutation(Xp[:, idx_col])
                lab_p = np.asarray(m.predict(Xp))
                if len(np.unique(lab_p)) >= 2:
                    s_reps.append(sil_base - silhouette_score(Xp, lab_p))
                else:
                    s_reps.append(np.nan)
                a_reps.append(1.0 - adjusted_rand_score(lab_base, lab_p))
            drop_sil[col].append(np.nanmean(s_reps))
            shift_ari[col].append(np.mean(a_reps))

    return pd.DataFrame({
        "ΔSil_mean":  {c: np.mean(drop_sil[c]) for c in fitur_list},
        "ΔSil_std":   {c: np.std(drop_sil[c], ddof=1) for c in fitur_list},
        "1-ARI_mean": {c: np.mean(shift_ari[c]) for c in fitur_list},
        "1-ARI_std":  {c: np.std(shift_ari[c], ddof=1) for c in fitur_list},
    }).rename_axis("Fitur")


def tabel_permutation_importance():
    """Tabel permutation importance lintas model."""
    global perm_sil_df, perm_ari_df, tabel_perm_orig
    perm_sil_df = pd.DataFrame({n: d["ΔSil_mean"] for n, d in PERM_ORIG.items()}).reindex(FITUR_ORIG_M3)
    perm_ari_df = pd.DataFrame({n: d["1-ARI_mean"] for n, d in PERM_ORIG.items()}).reindex(FITUR_ORIG_M3)
    perm_sil_df["Rata-rata ΔSil"] = perm_sil_df.mean(axis=1)
    perm_ari_df["Rata-rata (1-ARI)"] = perm_ari_df.mean(axis=1)

    tabel_perm_orig = pd.concat([
        perm_sil_df.add_prefix("ΔSil | "),
        perm_ari_df.add_prefix("1-ARI | "),
    ], axis=1).sort_values("ΔSil | Rata-rata ΔSil", ascending=False)
    tabel_perm_orig.to_csv(OUT_DIR_M3 / "m3_permutation_importance_orig.csv")

    print("\n=== Unsupervised Permutation Feature Importance (5-Fold CV, n_repeats = 30) ===")
    print(tabel_perm_orig.round(4).to_string())


def tabel_sensitivitas_imputasi():
    """Tabel uji sensitivitas imputasi organic."""
    global tabel_sens_imp
    tabel_sens_imp = pd.DataFrame(sens_imp_rows).set_index("Model")
    tabel_sens_imp.to_csv(OUT_DIR_M3 / "m3_sensitivitas_imputasi_organic.csv")
    print("\n=== Uji Sensitivitas Imputasi organic (Data Latih) ===")
    print(tabel_sens_imp.round(4).to_string())


def tabel_ablasi_blok():
    """Tabel ablasi blok fitur."""
    global tabel_blok
    tabel_blok = pd.DataFrame(blok_rows).set_index("Subset Blok")
    tabel_blok.to_csv(OUT_DIR_M3 / "m3_ablasi_blok_fitur.csv")
    print("\n=== Ablasi Blok Fitur (Biaya vs Komposisi vs msw_pc) ===")
    print(tabel_blok.round(4).to_string())


def tabel_lofo_fitur():
    """Tabel Leave-One-Feature-Out."""
    global tabel_lofo
    tabel_lofo = pd.DataFrame(lofo_rows).set_index("Fitur dibuang").sort_values("ΔSil KM2", ascending=False)
    tabel_lofo.to_csv(OUT_DIR_M3 / "m3_lofo_analisis.csv")
    print("=== Leave-One-Feature-Out (LOFO) pada 11 Fitur Original (5-Fold CV) ===")
    print(tabel_lofo.round(4).to_string())


def dokumentasi_fitur_rekayasa():
    """EXP-21: dokumentasi 4 fitur rekayasa."""
    global doc_fe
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
    doc_fe.to_csv(OUT_DIR_M3 / "m3_feature_engineering_dokumentasi.csv")

    print("=== Dokumentasi 4 Fitur Baru (Data Latih N = 3.450) ===")
    print(doc_fe.to_string())


def dokumentasi_seleksi_fitur():
    """EXP-22: fitur terpilih, VIF, dan kompleksitas."""
    global vif_C, vif_D, dok_fitur, komp_rows, nama_k, n_d, vif_m, tabel_komp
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
    dok_fitur.to_csv(OUT_DIR_M3 / "m3_dokumentasi_fitur_sebelum_sesudah.csv")
    sel_C_tr.skor_relevansi_.assign(eksperimen="Exp C").to_csv(OUT_DIR_M3 / "m3_seleksi_skor_relevansi_C.csv")
    sel_D_tr.skor_relevansi_.assign(eksperimen="Exp D").to_csv(OUT_DIR_M3 / "m3_seleksi_skor_relevansi_D.csv")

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
    tabel_komp.to_csv(OUT_DIR_M3 / "m3_kompleksitas_fitur.csv")
    print("\n=== Perbandingan Kompleksitas Model & VIF Lintas Kondisi Fitur ===")
    print(tabel_komp.to_string())


def tabel_perbandingan_fitur():
    """EXP-23: stabilitas seleksi per fold dan tabel Experiment A-D."""
    global baris_sf, nama_exp, daftar_k, col, frek, tabel_sel_fold, rows_tampil, rows_angka
    global pf_rows, diff_rows, nama_mod, cv_a, cv_a_1, cv, cv1, d_sil, d_db, d_neg, n_pos, row_num, r_pf
    global r_df, i, tabel_m3_tampil, tabel_m3_angka
    # Kestabilan seleksi fitur antar-fold (Exp C & Exp D)
    baris_sf = []
    for nama_exp in ["Exp C: Selected (dari 11)", "Exp D: Eng + Selected (15)"]:
        daftar_k = FITUR_ORIG_M3 if "Exp C" in nama_exp else FITUR_ENG_ALL
        for col in daftar_k:
            frek = sum(1 for f in range(1, N_FOLD + 1) if col in FITUR_PER_FOLD_M3[nama_exp][f])
            baris_sf.append({"Eksperimen": nama_exp, "Fitur": col, "Dipilih (dari 5 fold)": frek})
    tabel_sel_fold = pd.DataFrame(baris_sf)
    tabel_sel_fold.to_csv(OUT_DIR_M3 / "m3_seleksi_stabilitas_fold.csv", index=False)

    print("\n=== Stabilitas Fitur Terpilih Lintas 5 Fold (Exp C & Exp D) ===")
    for nama_exp in ["Exp C: Selected (dari 11)", "Exp D: Eng + Selected (15)"]:
        print(f"\n{nama_exp}:")
        print(tabel_sel_fold[tabel_sel_fold["Eksperimen"] == nama_exp].set_index("Fitur")["Dipilih (dari 5 fold)"].sort_values(ascending=False).to_string())

    # Susun tabel perbandingan utama (tampilan & angka mentah, mencakup kompleksitas Params & waktu latih)
    rows_tampil, rows_angka, pf_rows, diff_rows = [], [], [], []
    for nama_mod in MODEL_P10:
        cv_a   = CV_M3[("Exp A: Original (11)", nama_mod)]
        cv_a_1 = CV_M3_1NN[("Exp A: Original (11)", nama_mod)]
        for nama_exp in KONDISI_M3:
            cv  = CV_M3[(nama_exp, nama_mod)]
            cv1 = CV_M3_1NN[(nama_exp, nama_mod)]
            d_sil = cv["silhouette"].values - cv_a["silhouette"].values
            d_db  = cv["davies_bouldin"].values - cv_a["davies_bouldin"].values
            d_neg = cv["% sampel silhouette < 0"].values - cv_a["% sampel silhouette < 0"].values
            n_pos = int((d_sil > 0).sum())

            rows_tampil.append({
                "Model": nama_mod,
                "Kondisi Fitur": nama_exp,
                "n_fitur": f"{cv['n_fitur'].mean():.1f}",
                "Params": int(round(cv["n_params"].mean())),
                "Silhouette CV ↑": mean_sd(cv["silhouette"]),
                "ΔSil vs Exp A (fold+)": "-" if "Exp A" in nama_exp else f"{d_sil.mean():+.3f} ({n_pos}/5)",
                "% sil < 0 ↓": mean_sd(cv["% sampel silhouette < 0"]),
                "Davies-Bouldin ↓": mean_sd(cv["davies_bouldin"]),
                "Rasio B/W ↑": mean_sd(cv["rasio antar/dalam (B/W)"]),
                "% klaster terkecil": f"{cv['% cluster terkecil'].mean():.1f}",
                "Sil 1-NN ↑": mean_sd(cv1["silhouette"]),
                "Waktu fit/fold (dtk)": f"{cv['waktu_fit_detik'].mean():.3f}",
            })
            row_num = {
                "Model": nama_mod, "Kondisi Fitur": nama_exp,
                "n_fitur": cv["n_fitur"].mean(),
                "n_params": cv["n_params"].mean(),
                "waktu_fit_detik": cv["waktu_fit_detik"].mean(),
                "sil_mean": cv["silhouette"].mean(), "sil_std": cv["silhouette"].std(ddof=1),
                "delta_sil_vs_A": d_sil.mean(), "delta_sil_std": d_sil.std(ddof=1), "fold_sil_pos": n_pos,
                "neg_mean": cv["% sampel silhouette < 0"].mean(), "neg_std": cv["% sampel silhouette < 0"].std(ddof=1),
                "delta_neg_vs_A": d_neg.mean(),
                "db_mean": cv["davies_bouldin"].mean(), "db_std": cv["davies_bouldin"].std(ddof=1),
                "delta_db_vs_A": d_db.mean(),
                "bw_mean": cv["rasio antar/dalam (B/W)"].mean(),
                "pct_terkecil": cv["% cluster terkecil"].mean(),
                "sil_1nn_mean": cv1["silhouette"].mean(),
                "delta_1nn_vs_A": cv1["silhouette"].mean() - cv_a_1["silhouette"].mean(),
            }
            if "log-likelihood validasi (per sampel)" in cv:
                row_num["bic_latih_per_n"] = cv["BIC (latih, per sampel)"].mean()
                row_num["loglik_val_per_n"] = cv["log-likelihood validasi (per sampel)"].mean()
            rows_angka.append(row_num)

            # Skor per fold & selisih per fold
            r_pf = {"Model": nama_mod, "Kondisi Fitur": nama_exp}
            r_df = {"Model": nama_mod, "Kondisi Fitur": nama_exp}
            for i in range(N_FOLD):
                r_pf[f"Fold {i+1}"] = round(float(cv["silhouette"].iloc[i]), 3)
                r_df[f"Fold {i+1}"] = round(float(d_sil[i]), 3)
            r_pf["Rata-rata"] = round(float(cv["silhouette"].mean()), 3)
            r_pf["Std"]       = round(float(cv["silhouette"].std(ddof=1)), 3)
            r_df["Rata-rata"] = round(float(d_sil.mean()), 3)
            r_df["Std"]       = round(float(d_sil.std(ddof=1)), 3)
            pf_rows.append(r_pf)
            if "Exp A" not in nama_exp:
                diff_rows.append(r_df)

    tabel_m3_tampil = pd.DataFrame(rows_tampil)
    tabel_m3_angka  = pd.DataFrame(rows_angka)
    tabel_m3_tampil.to_csv(OUT_DIR_M3 / "m3_perbandingan_fitur_tampil.csv", index=False)
    tabel_m3_angka.to_csv(OUT_DIR_M3 / "m3_perbandingan_fitur_angka.csv", index=False)
    pd.DataFrame(pf_rows).to_csv(OUT_DIR_M3 / "m3_silhouette_per_fold.csv", index=False)
    pd.DataFrame(diff_rows).to_csv(OUT_DIR_M3 / "m3_selisih_vs_expA_silhouette.csv", index=False)

    print("\n=== TABEL PERBANDINGAN UTAMA EXPERIMENT A–D (5-Fold CV, Fold Validasi) ===")
    print(tabel_m3_tampil.to_string(index=False))

    print("\n=== Selisih Silhouette per Fold terhadap Experiment A (Original 11 Fitur) ===")
    print(pd.DataFrame(diff_rows).to_string(index=False))


def tabel_stabilitas_ami_m3():
    """EXP-24: tabel stabilitas, AMI, dan ARI antar-eksperimen."""
    global tabel_stab_ami_m3, kol_tamp, ari_exp_rows, nama_mod, lab_a, r, nama_exp, tabel_ari_exp
    tabel_stab_ami_m3 = pd.DataFrame(stab_ami_rows)
    tabel_stab_ami_m3.to_csv(OUT_DIR_M3 / "m3_stabilitas_dan_ami.csv", index=False)

    print("=== Stabilitas ARI (20 Seed & 20 Subsampel 80%) serta AMI Eksternal/Artefak ===")
    kol_tamp = ["Model", "Kondisi Fitur", "n_fitur", "ARI_seed_mean", "ARI_sub_mean", "ARI_sub_min", "AMI_geo", "AMI_d_fee", "AMI_gap_flag", "AMI_flag_imputasi"]
    print(tabel_stab_ami_m3[kol_tamp].round(3).to_string(index=False))

    # ARI antar-kondisi fitur (seberapa mirip partisi Exp B/C/D dengan Exp A pada model yang sama)
    ari_exp_rows = []
    for nama_mod in MODEL_P10:
        lab_a = LAB_M3_TRAIN[("Exp A: Original (11)", nama_mod)]
        r = {"Model": nama_mod}
        for nama_exp in KONDISI_M3:
            r[nama_exp] = adjusted_rand_score(lab_a, LAB_M3_TRAIN[(nama_exp, nama_mod)])
        ari_exp_rows.append(r)
    tabel_ari_exp = pd.DataFrame(ari_exp_rows).set_index("Model")
    tabel_ari_exp.to_csv(OUT_DIR_M3 / "m3_ari_antar_eksperimen.csv")
    print("\n=== ARI Partisi Exp B, C, D terhadap Exp A (Original 11 Fitur) ===")
    print(tabel_ari_exp.round(3).to_string())


def evaluasi_keputusan_m3():
    """EXP-25: aturan keputusan, H4-H6, dan 6 pertanyaan."""
    global gabung_m3, keputusan_rows, nama_mod, sub, ref_a, nama_exp, r, sa, sb, sc, sd, n_ok
    global status, tabel_keputusan_m3, sub_B, h4_ok, sub_CD, h5_ok, h5_all, ari_imp_km3, ari_imp_km2
    global h6_ok, tabel_hip_m3, h, layak_m3, terbaik_m3, sub_A, sub_C, sub_D, d_sil_B, d_sil_C, d_sil_D
    global n_fitur_A, n_fitur_B, n_fitur_C, n_fitur_D, par_A, par_C, par_D, konsisten_n, tabel_6q_m3
    global exp_best, mod_best, X_best_s, lab_best, cen_best
    gabung_m3 = tabel_m3_angka.merge(
        tabel_stab_ami_m3[["Model", "Kondisi Fitur", "ARI_seed_mean", "ARI_sub_mean", "ARI_sub_min",
                           "AMI_geo", "AMI_d_fee", "AMI_gap_flag", "AMI_flag_imputasi"]],
        on=["Model", "Kondisi Fitur"], how="left"
    )

    keputusan_rows = []
    for nama_mod in MODEL_P10:
        sub   = gabung_m3[gabung_m3["Model"] == nama_mod].set_index("Kondisi Fitur")
        ref_a = sub.loc["Exp A: Original (11)"]
        for nama_exp in ["Exp B: Engineered (15)", "Exp C: Selected (dari 11)", "Exp D: Eng + Selected (15)"]:
            r = sub.loc[nama_exp]
            sa = bool(r["delta_sil_vs_A"] > AMBANG_SELISIH_SIL and r["fold_sil_pos"] == N_FOLD)
            sb = bool(r["db_mean"] <= ref_a["db_mean"] and r["neg_mean"] <= ref_a["neg_mean"])
            sc = bool(r["delta_1nn_vs_A"] > 0)
            sd = bool(r["pct_terkecil"] >= SYARAT_UKURAN_MIN and r["ARI_sub_mean"] >= AMBANG_ARI_SUBSAMPEL)
            n_ok = sum([sa, sb, sc, sd])
            if n_ok == 4:
                status = "Meningkat konsisten (layak menggantikan Exp A)"
            elif sa and sd:
                status = "Meningkat dengan kompromi (cek DB/%sil<0/1-NN)"
            elif r["delta_sil_vs_A"] > 0 and r["n_fitur"] < ref_a["n_fitur"] and sd:
                status = "Lebih ringkas & naik tipis (<0,02 atau <5/5 fold)"
            elif r["n_fitur"] < ref_a["n_fitur"] and abs(r["delta_sil_vs_A"]) <= AMBANG_SELISIH_SIL and sd:
                status = "Setara performa, lebih sederhana (fitur berkurang)"
            else:
                status = "Tidak mengungguli Exp A"

            keputusan_rows.append({
                "Model": nama_mod,
                "Kondisi Fitur": nama_exp,
                "n_fitur (vs 11)": f"{r['n_fitur']:.1f} (vs 11)",
                "Params (vs A)": f"{int(round(r['n_params']))} (vs {int(round(ref_a['n_params']))})",
                "ΔSil (fold+)": f"{r['delta_sil_vs_A']:+.3f} ({int(r['fold_sil_pos'])}/5)",
                "ΔDB": f"{r['delta_db_vs_A']:+.3f}",
                "Δ%sil<0": f"{r['delta_neg_vs_A']:+.1f}",
                "Δ1-NN": f"{r['delta_1nn_vs_A']:+.3f}",
                "ARI sub": round(float(r["ARI_sub_mean"]), 3),
                "Syarat (a,b,c,d)": f"{int(sa)},{int(sb)},{int(sc)},{int(sd)}",
                "Keputusan": status,
            })

    tabel_keputusan_m3 = pd.DataFrame(keputusan_rows)
    tabel_keputusan_m3.to_csv(OUT_DIR_M3 / "m3_keputusan_peningkatan_model.csv", index=False)
    print("=== Evaluasi Aturan Keputusan Peningkatan Model (vs Exp A) ===")
    print(tabel_keputusan_m3.to_string(index=False))

    # Verdik Hipotesis H4, H5, H6
    sub_B = gabung_m3[gabung_m3["Kondisi Fitur"] == "Exp B: Engineered (15)"]
    h4_ok = ((sub_B["delta_sil_vs_A"] > AMBANG_SELISIH_SIL) & (sub_B["fold_sil_pos"] == N_FOLD)).any()
    HIPOTESIS_M3["H4"] = {
        "verdik": "dikuatkan" if h4_ok else "ditolak",
        "bukti": "; ".join(f"{r['Model']}: ΔSil {r['delta_sil_vs_A']:+.3f} ({int(r['fold_sil_pos'])}/5 fold)" for _, r in sub_B.iterrows()),
    }

    sub_CD = gabung_m3[gabung_m3["Kondisi Fitur"].isin(["Exp C: Selected (dari 11)", "Exp D: Eng + Selected (15)"])]
    h5_ok = ((sub_CD["n_fitur"] < 11) & (sub_CD["delta_sil_vs_A"] >= -AMBANG_SELISIH_SIL) & (sub_CD["ARI_sub_mean"] >= AMBANG_ARI_SUBSAMPEL)).any()
    h5_all = ((sub_CD["n_fitur"] < 11) & (sub_CD["delta_sil_vs_A"] > AMBANG_SELISIH_SIL) & (sub_CD["fold_sil_pos"] == N_FOLD) & (sub_CD["ARI_sub_mean"] >= AMBANG_ARI_SUBSAMPEL)).any()
    HIPOTESIS_M3["H5"] = {
        "verdik": "dikuatkan" if h5_all else ("dikuatkan sebagian (ringkas & stabil)" if h5_ok else "ditolak"),
        "bukti": "; ".join(f"{r['Model']} [{r['Kondisi Fitur'][:5]}]: n={r['n_fitur']:.1f}, ΔSil {r['delta_sil_vs_A']:+.3f} ({int(r['fold_sil_pos'])}/5), ARI {r['ARI_sub_mean']:.3f}" for _, r in sub_CD.iterrows()),
    }

    ari_imp_km3 = float(tabel_sens_imp.loc["Baseline: K-Means (k=3)", "ARI (model penuh vs tanpa imputasi)"])
    ari_imp_km2 = float(tabel_sens_imp.loc["K-Means (k=2)", "ARI (model penuh vs tanpa imputasi)"])
    h6_ok = (ari_imp_km3 >= 0.85 and ari_imp_km2 >= 0.85)
    HIPOTESIS_M3["H6"] = {
        "verdik": "dikuatkan" if h6_ok else ("dikuatkan sebagian" if (ari_imp_km3 >= 0.85 or ari_imp_km2 >= 0.85) else "ditolak"),
        "bukti": f"ARI penuh vs tanpa imputasi organic: KM3={ari_imp_km3:.3f}, KM2={ari_imp_km2:.3f}, GMM diag k=2={float(tabel_sens_imp.loc['Kandidat 4b: GMM diag (k=2)', 'ARI (model penuh vs tanpa imputasi)']):.3f}",
    }

    tabel_hip_m3 = pd.DataFrame(HIPOTESIS_M3).T[["verdik", "bukti"]]
    tabel_hip_m3.to_csv(OUT_DIR_M3 / "m3_hipotesis.csv")
    print("\n=== Verdik Hipotesis Kerja Milestone 3 (H4–H6) ===")
    for h, r in tabel_hip_m3.iterrows():
        print(f"  {h}: {r['verdik'].upper()} -> {r['bukti']}")

    layak_m3 = gabung_m3[(gabung_m3["pct_terkecil"] >= SYARAT_UKURAN_MIN) & (gabung_m3["ARI_sub_mean"] >= AMBANG_ARI_SUBSAMPEL)]
    if len(layak_m3) == 0:
        warnings.warn("Tidak ada konfigurasi yang memenuhi syarat ARI>=0.80 & klaster>=5%; memilih peringkat Silhouette tertinggi.")
        layak_m3 = gabung_m3
    terbaik_m3 = layak_m3.sort_values("sil_mean", ascending=False).iloc[0]

    # Ringkasan kuantitatif 6 pertanyaan wajib Tugas 6 Milestone 3
    sub_A = gabung_m3[gabung_m3["Kondisi Fitur"] == "Exp A: Original (11)"]
    sub_C = gabung_m3[gabung_m3["Kondisi Fitur"] == "Exp C: Selected (dari 11)"]
    sub_D = gabung_m3[gabung_m3["Kondisi Fitur"] == "Exp D: Eng + Selected (15)"]
    d_sil_B = float(sub_B["delta_sil_vs_A"].mean())
    d_sil_C = float(sub_C["delta_sil_vs_A"].mean())
    d_sil_D = float(sub_D["delta_sil_vs_A"].mean())
    n_fitur_A = float(sub_A["n_fitur"].mean())
    n_fitur_B = float(sub_B["n_fitur"].mean())
    n_fitur_C = float(sub_C["n_fitur"].mean())
    n_fitur_D = float(sub_D["n_fitur"].mean())
    par_A = float(sub_A["n_params"].mean())
    par_C = float(sub_C["n_params"].mean())
    par_D = float(sub_D["n_params"].mean())
    konsisten_n = int((tabel_keputusan_m3["Keputusan"] == "Meningkat konsisten (layak menggantikan Exp A)").sum())

    tabel_6q_m3 = pd.DataFrame([
        {
            "Pertanyaan Evaluasi (Tugas 6 M3)": "1. Apakah feature engineering meningkatkan performa?",
            "Bukti Kuantitatif": f"Exp B vs A rata-rata ΔSil={d_sil_B:+.3f} ({int((sub_B['delta_sil_vs_A']>0).sum())}/3 model naik); "
                                 f"H4={HIPOTESIS_M3['H4']['verdik']}",
            "Ringkasan Jawaban": "Ya (meningkat bermakna)" if h4_ok else ("Naik selektif/tipis" if d_sil_B > 0 else "Belum meningkatkan performa secara langsung tanpa seleksi fitur"),
        },
        {
            "Pertanyaan Evaluasi (Tugas 6 M3)": "2. Apakah feature selection memberikan manfaat?",
            "Bukti Kuantitatif": f"Exp C vs A rata-rata ΔSil={d_sil_C:+.3f}; Exp D vs A rata-rata ΔSil={d_sil_D:+.3f}; "
                                 f"VIF maks 11->{vif_orig.max():.2f} menjadi C={vif_C.max():.2f}, D={vif_D.max():.2f}",
            "Ringkasan Jawaban": "Ya, mereduksi multikolinearitas/dimensi dan meningkatkan/menjaga performa" if (h5_all or h5_ok) else "Manfaat terbatas pada penyederhanaan dimensi",
        },
        {
            "Pertanyaan Evaluasi (Tugas 6 M3)": "3. Apakah jumlah fitur berkurang?",
            "Bukti Kuantitatif": f"Exp A={n_fitur_A:.1f}, Exp B={n_fitur_B:.1f}, Exp C={n_fitur_C:.1f}, Exp D={n_fitur_D:.1f}",
            "Ringkasan Jawaban": f"Ya: Exp C ({n_fitur_C:.1f} fitur) dan Exp D ({n_fitur_D:.1f} fitur) lebih ringkas dari Exp A ({n_fitur_A:.1f} fitur)",
        },
        {
            "Pertanyaan Evaluasi (Tugas 6 M3)": "4. Apakah perubahan fitur menghasilkan model lebih sederhana?",
            "Bukti Kuantitatif": f"Rata-rata parameter bebas lintas 3 model: Exp A={par_A:.1f} -> Exp C={par_C:.1f}, Exp D={par_D:.1f}",
            "Ringkasan Jawaban": "Ya, dimensi & jumlah parameter bebas berkurang nyata pada Exp C dan Exp D",
        },
        {
            "Pertanyaan Evaluasi (Tugas 6 M3)": "5. Apakah performa meningkat secara konsisten?",
            "Bukti Kuantitatif": f"{konsisten_n}/9 kombinasi memenuhi seluruh 4 syarat (a,b,c,d); terbaik: {terbaik_m3['Model']} @ {terbaik_m3['Kondisi Fitur']} "
                                 f"(ΔSil={terbaik_m3['delta_sil_vs_A']:+.3f}, {int(terbaik_m3['fold_sil_pos'])}/5 fold, ARI={terbaik_m3['ARI_sub_mean']:.3f})",
            "Ringkasan Jawaban": "Ya, konsisten pada konfigurasi yang memenuhi 4 syarat" if konsisten_n > 0 else "Peningkatan bersifat selektif / dengan kompromi antar-metrik",
        },
        {
            "Pertanyaan Evaluasi (Tugas 6 M3)": "6. Konfigurasi fitur mana yang layak untuk tahap berikutnya?",
            "Bukti Kuantitatif": f"Terbaik stabil: {terbaik_m3['Model']} pada {terbaik_m3['Kondisi Fitur']} "
                                 f"(n_fitur={terbaik_m3['n_fitur']:.1f}, Params={int(round(terbaik_m3['n_params']))}, Sil CV={terbaik_m3['sil_mean']:.3f}, DB={terbaik_m3['db_mean']:.3f})",
            "Ringkasan Jawaban": f"Dipilih {terbaik_m3['Kondisi Fitur']} dengan {terbaik_m3['Model']} untuk tahap lanjutan",
        },
    ])
    tabel_6q_m3.to_csv(OUT_DIR_M3 / "m3_ringkasan_6_pertanyaan.csv", index=False)
    print("\n=== Ringkasan Kuantitatif 6 Pertanyaan Evaluasi Milestone 3 (Tugas 6) ===")
    print(tabel_6q_m3.to_string(index=False))

    # Profil centroid & median satuan asli untuk konfigurasi terbaik Milestone 3
    exp_best = terbaik_m3["Kondisi Fitur"]
    mod_best = terbaik_m3["Model"]
    X_best_s = X_M3_TRAIN[exp_best]
    lab_best = LAB_M3_TRAIN[(exp_best, mod_best)]
    cen_best = X_best_s.groupby(lab_best).mean()
    cen_best.to_csv(OUT_DIR_M3 / "m3_profil_terbaik_centroid_z.csv")


def diagnosa_model_sebelumnya():
    """EXP-28: pola kota perbatasan, sebaran geo, VIF/PCA, dan ringkasan diagnosis."""
    global mask_b2, n_b2, pct_b2, n_b3, pct_b3, n_overlap_b, pola_rows, col, m_border, m_inti
    global sd_border, sd_inti, med_b_asli, med_i_asli, tabel_pola_perbatasan, geo_b, pca_diag, cum_var_7d
    global n_pc_80, corr_7d, vif_7d_max, ami_geo_km2, ami_geo_km3, fitur_kontras_b, dz_kontras_b
    global tabel_diagnosa_m4
    # Perbandingan karakteristik fitur (z-score) kota perbatasan (sil < 0) vs kota inti (sil >= 0) pada KM2 (Previous Best)
    mask_b2 = df_oof_diag["border_km2"] == 1
    n_b2 = int(mask_b2.sum())
    pct_b2 = 100.0 * n_b2 / len(df_oof_diag)
    n_b3 = int((df_oof_diag["border_km3"] == 1).sum())
    pct_b3 = 100.0 * n_b3 / len(df_oof_diag)
    n_overlap_b = int(((df_oof_diag["border_km2"] == 1) & (df_oof_diag["border_km3"] == 1)).sum())

    pola_rows = []
    for col in FITUR_M3_TERPILIH:
        m_border = float(X_train_7D_s.loc[mask_b2, col].mean())
        m_inti   = float(X_train_7D_s.loc[~mask_b2, col].mean())
        sd_border = float(X_train_7D_s.loc[mask_b2, col].std(ddof=1))
        sd_inti   = float(X_train_7D_s.loc[~mask_b2, col].std(ddof=1))
        med_b_asli = float(X_train_7D_imp.loc[mask_b2, col].median())
        med_i_asli = float(X_train_7D_imp.loc[~mask_b2, col].median())
        pola_rows.append({
            "Fitur": col,
            "Mean z Perbatasan (sil<0)": round(m_border, 3),
            "Mean z Kota Inti (sil>=0)": round(m_inti, 3),
            "Selisih z (Perbatasan - Inti)": round(m_border - m_inti, 3),
            "Std z Perbatasan": round(sd_border, 3),
            "Std z Kota Inti": round(sd_inti, 3),
            "Median Asli Perbatasan": round(med_b_asli, 2),
            "Median Asli Kota Inti": round(med_i_asli, 2),
        })
    tabel_pola_perbatasan = pd.DataFrame(pola_rows).set_index("Fitur")
    tabel_pola_perbatasan.to_csv(OUT_DIR_M4 / "m4_pola_kota_perbatasan.csv")

    # Distribusi eksternal kota perbatasan menurut wilayah (geo)
    geo_b = (pd.crosstab(profil_tr["geo"].astype(str), df_oof_diag["border_km2"], normalize="index")
             .reindex(columns=[0, 1], fill_value=0.0) * 100)
    geo_b.columns = ["% Kota Inti (sil>=0)", "% Kota Perbatasan (sil<0)"]
    geo_b["N Total"] = profil_tr["geo"].astype(str).value_counts().reindex(geo_b.index)
    geo_b.to_csv(OUT_DIR_M4 / "m4_perbatasan_menurut_geo.csv")

    # Hitung PCA varians & VIF pada 7 fitur Exp C untuk bukti diagnostik representasi
    pca_diag = PCA(random_state=SEED).fit(X_train_7D_s)
    cum_var_7d = np.cumsum(pca_diag.explained_variance_ratio_)
    n_pc_80 = int(np.searchsorted(cum_var_7d, PCA_VAR_TARGET_M4) + 1)
    corr_7d = X_train_7D_s.corr().values
    vif_7d_max = float(np.diag(np.linalg.inv(corr_7d)).max())
    ami_geo_km2 = float(adjusted_mutual_info_score(profil_tr["geo"].astype(str), lab_km2_tr))
    ami_geo_km3 = float(adjusted_mutual_info_score(profil_tr["geo"].astype(str), lab_km3_tr))
    fitur_kontras_b = tabel_pola_perbatasan["Selisih z (Perbatasan - Inti)"].abs().idxmax()
    dz_kontras_b = float(tabel_pola_perbatasan.loc[fitur_kontras_b, "Selisih z (Perbatasan - Inti)"])

    tabel_diagnosa_m4 = pd.DataFrame([
        {
            "Pertanyaan Diagnosis (Slide 3 M4)": "1. Model mana yang memiliki performa terbaik sebelumnya?",
            "Temuan Kuantitatif Aktual (M2–M3)": (
                f"K-Means (k=2) @ Exp C (7 fitur terpilih M3): Sil CV = {REPRO_M4['K-Means (k=2)']['silhouette'].mean():.3f} ± "
                f"{REPRO_M4['K-Means (k=2)']['silhouette'].std(ddof=1):.3f}, DB = {REPRO_M4['K-Means (k=2)']['davies_bouldin'].mean():.3f}, "
                f"%sil<0 = {pct_b2:.2f}%; Pembanding k=3: Sil CV = {REPRO_M4['K-Means (k=3)']['silhouette'].mean():.3f}; "
                f"GMM diag (k=2) M3: Sil CV = 0.187"
            ),
            "Implikasi Pengembangan M4": "K-Means (k=2) @ 7D dijadikan Experiment A (Previous Best Model) beserta pembanding k=3.",
        },
        {
            "Pertanyaan Diagnosis (Slide 3 M4)": "2. Apa kelemahan model terbaik tersebut?",
            "Temuan Kuantitatif Aktual (M2–M3)": (
                f"Sil CV ({REPRO_M4['K-Means (k=2)']['silhouette'].mean():.3f}) masih < 0,25 (struktur klaster kontinu/gradien); "
                f"asumsi batas sferis Euclidean sensitif pada magnitudo ekstrem; AMI_geo KM2 rendah ({ami_geo_km2:.3f} vs KM3 {ami_geo_km3:.3f})"
            ),
            "Implikasi Pengembangan M4": "Perlu menguji geometri alternatif (L2/Cosine) & algoritma non-standar K-Means (Bisecting, BIRCH, Bayesian GMM).",
        },
        {
            "Pertanyaan Diagnosis (Slide 3 M4)": "3. Apakah terdapat pola kesalahan yang berulang?",
            "Temuan Kuantitatif Aktual (M2–M3)": (
                f"Terdapat {n_b2} kotamadya ({pct_b2:.2f}%) bersilhouette negatif OOF di KM2 dan {n_b3} ({pct_b3:.2f}%) di KM3 "
                f"({n_overlap_b} kota tumpang tindih). Fitur paling kontras pada kota perbatasan: "
                f"{fitur_kontras_b} (Δz={dz_kontras_b:+.3f})"
            ),
            "Implikasi Pengembangan M4": "Kota perbatasan berada di zona transisi kontinu; perlu diuji apakah reduksi dimensi/faktor laten mempertegas batas.",
        },
        {
            "Pertanyaan Diagnosis (Slide 3 M4)": "4. Apakah representasi fitur sudah sesuai?",
            "Temuan Kuantitatif Aktual (M2–M3)": (
                f"7 fitur z-score Exp C masih menyisakan multikolinearitas ringan (VIF maks={vif_7d_max:.2f}); "
                f"{n_pc_80} komponen PCA sudah menjelaskan {100*cum_var_7d[n_pc_80-1]:.1f}% varians; seluruh 7 variabel asli bersifat non-negatif"
            ),
            "Implikasi Pengembangan M4": "Eksplorasi 3 representasi baru: PCA Ortogonal (≥80% var), L2-Normalized (Cosine), dan NMF (4 faktor domain non-negatif).",
        },
        {
            "Pertanyaan Diagnosis (Slide 3 M4)": "5. Pendekatan model apa yang belum dieksplorasi?",
            "Temuan Kuantitatif Aktual (M2–M3)": (
                "M1–M2 baru menguji K-Means standar, GMM (full/tied/diag/spherical), Ward, DBSCAN, & HDBSCAN. "
                "Belum diuji divisive hierarchical-centroid, CF-tree hierarchical, dan Variational Bayesian GMM"
            ),
            "Implikasi Pengembangan M4": "Eksplorasi 3 model lanjutan: Bisecting K-Means, BIRCH, dan Bayesian GMM (Dirichlet Process, diag) pada k=2 & k=3.",
        },
    ])
    tabel_diagnosa_m4.to_csv(OUT_DIR_M4 / "m4_diagnosa_model_sebelumnya.csv", index=False)

    print("\n=== Ringkasan Diagnosis Model Sebelumnya (Slide 3 M4) ===")
    print(tabel_diagnosa_m4.to_string(index=False))
    print("\n=== Pola Fitur Kota Perbatasan (sil < 0 OOF) vs Kota Inti (sil >= 0) — K-Means (k=2) @ Exp C ===")
    print(tabel_pola_perbatasan.to_string())
    print("\n=== Sebaran Kota Perbatasan Menurut Wilayah Geografis (geo) ===")
    print(geo_b.round(2).to_string())


def tabel_riwayat_model():
    """EXP-28: riwayat progres model M1-M3."""
    global tabel_riwayat_m123
    # 0) Tabel Ringkasan Riwayat Progres Model Milestone 1 -> Milestone 2 -> Milestone 3 (Tinjauan Slide 3 M4)
    tabel_riwayat_m123 = pd.DataFrame([
        {"Tahap": "Milestone 1 (UTS)", "Model & Representasi": "Baseline: K-Means (k=3) @ 11 Fitur Original", "Dim": 11, "Params": 33, "Silhouette CV": "0.155 ± 0.008", "Davies-Bouldin": "2.101 ± 0.063", "% sil < 0": "10.52", "ARI sub": 0.934, "Catatan Utama": "Acuan awal; 11 fitur masih mengandung multikolinearitas (VIF maks 3,67)"},
        {"Tahap": "Milestone 2 (P09)", "Model & Representasi": "K-Means (k=2) @ 11 Fitur Original", "Dim": 11, "Params": 22, "Silhouette CV": "0.202 ± 0.007", "Davies-Bouldin": "1.891 ± 0.044", "% sil < 0": "4.06", "ARI sub": 0.975, "Catatan Utama": "Unggul di seluruh 5/5 fold vs k=3; struktur biner lebih terpisah"},
        {"Tahap": "Milestone 2 (P09)", "Model & Representasi": "Kandidat 4b: GMM diag (k=2) @ 11 Fitur Original", "Dim": 11, "Params": 45, "Silhouette CV": "0.183 ± 0.022", "Davies-Bouldin": "2.099 ± 0.113", "% sil < 0": "15.16", "ARI sub": 0.901, "Catatan Utama": "Probabilistik terbaik M2, namun %sil<0 tinggi & varians antar-fold lebih besar"},
        {"Tahap": "Milestone 3 (P10)", "Model & Representasi": "Baseline: K-Means (k=3) @ Exp C (7 Fitur Terpilih)", "Dim": 7, "Params": 21, "Silhouette CV": "0.194 ± 0.009", "Davies-Bouldin": "1.683 ± 0.054", "% sil < 0": "5.07", "ARI sub": 0.980, "Catatan Utama": "Naik +0,039 (5/5 fold) vs 11D; lulus 4/4 syarat; pembanding 3 segmen"},
        {"Tahap": "Milestone 3 (P10)", "Model & Representasi": "Kandidat 4b: GMM diag (k=2) @ Exp C (7 Fitur Terpilih)", "Dim": 7, "Params": 29, "Silhouette CV": "0.187 ± 0.024", "Davies-Bouldin": "2.105 ± 0.140", "% sil < 0": "20.15", "ARI sub": 0.961, "Catatan Utama": "Lebih ringkas & stabil, namun tetap kalah jauh dari K-Means (k=2)"},
        {"Tahap": "Milestone 3 (P10) [BEST]", "Model & Representasi": "K-Means (k=2) @ Exp C (7 Fitur Terpilih)", "Dim": 7, "Params": 14, "Silhouette CV": "0.230 ± 0.008", "Davies-Bouldin": "1.713 ± 0.043", "% sil < 0": "3.39", "ARI sub": 0.971, "Catatan Utama": "Previous Best Model (acuan wajib Experiment A M4); paling ringkas & stabil"},
    ])
    tabel_riwayat_m123.to_csv(OUT_DIR_M4 / "m4_riwayat_m1_m2_m3.csv", index=False)
    print("=== Riwayat Progres Model Milestone 1 -> Milestone 2 -> Milestone 3 ===")
    print(tabel_riwayat_m123.to_string(index=False))


def hitung_n_params_m4(model, d):
    '''Menghitung estimasi jumlah parameter bebas model untuk analisis kompleksitas (Pertanyaan 4 M4).'''
    if isinstance(model, (KMeansKontrol, BisectingKMeansKandidat)):
        return int(model.k * d)
    if isinstance(model, BirchKandidat):
        # CF-tree subclusters (subcluster_centers_) + k centroid klaster global
        return int((getattr(model, "n_subclusters_", model.k) + model.k) * d)
    if isinstance(model, BayesianGMMKandidat):
        # Mean (k*d) + varians diag (k*d) + parameter konsentrasi bobot Dirichlet (2*k)
        return int(2 * model.k * d + 2 * model.k)
    return np.nan


def dokumentasi_model_representasi():
    """EXP-29: hasil uji antarmuka dan dokumentasi model/representasi."""
    global df_uji_m4, dok_m4
    df_uji_m4 = pd.DataFrame(uji_m4)
    print("=== Uji Antarmuka 4 Representasi x 4 Model pada Fold 1 ===")
    print(df_uji_m4.to_string(index=False))
    df_uji_m4.to_csv(OUT_DIR_M4 / "m4_uji_antarmuka.csv", index=False)

    # Dokumentasi spesifikasi model & representasi (Artefak wajib #3 Slide 6)
    dok_m4 = pd.DataFrame([
        {"Kategori": "Representasi (Acuan)", "Nama": "Rep A: Selected 7D (M3)", "Konfigurasi Utama": "7 fitur terpilih Exp C M3 (tc, msw_pc, sor, organic, paper, glass, other), skala z-score", "Alasan Domain / Teknis": "Representasi terbaik M3 (100% stabil 5/5 fold, VIF maks 2,50)."},
        {"Kategori": "Representasi Baru", "Nama": "Rep B1: PCA Ortogonal (>=80%)", "Konfigurasi Utama": f"PCA svd_solver='full', varians kumulatif >= {PCA_VAR_TARGET_M4:.0%} (fit fold latih)", "Alasan Domain / Teknis": "Dekorelasi penuh (VIF=1,00) & pemadatan gradien operasional utama (paralel LSA/SVD P11)."},
        {"Kategori": "Representasi Baru", "Nama": "Rep B2: L2-Normalized (Cosine)", "Konfigurasi Utama": "Normalizer(norm='l2') pada 7 fitur z-score per baris kotamadya", "Alasan Domain / Teknis": "Mengukur kemiripan pola proporsi pengelolaan (sudut/kosinus) tanpa terdistorsi magnitudo ekstrem."},
        {"Kategori": "Representasi Baru", "Nama": "Rep B3: NMF Factors (4D)", "Konfigurasi Utama": f"MinMaxScaler([0,1]) + NMF(n_components={NMF_N_KOMPONEN_M4}, init='nndsvda', max_iter=1000)", "Alasan Domain / Teknis": "Variabel limbah secara alami non-negatif; NMF mengekstrak 4 faktor aditif mudah tafsir (P11)."},
        {"Kategori": "Model Acuan (M3)", "Nama": "K-Means", "Konfigurasi Utama": f"k in {K_UJI_M4}, n_init={N_INIT}, random_state={SEED}", "Alasan Domain / Teknis": "Previous Best Model P09–P10 (baseline pembanding wajib Experiment A)."},
        {"Kategori": "Model Lanjutan", "Nama": "Bisecting K-Means", "Konfigurasi Utama": f"k in {K_UJI_M4}, bisecting_strategy='biggest_inertia', n_init={N_INIT}", "Alasan Domain / Teknis": "Hybrid divisive-hierarchical & centroid; membelah klaster terbesar bertahap, native predict()."},
        {"Kategori": "Model Lanjutan", "Nama": "BIRCH", "Konfigurasi Utama": f"k in {K_UJI_M4}, branching_factor={BIRCH_BRANCHING_M4}, threshold=0,20*median_radius (anti-kolaps)", "Alasan Domain / Teknis": "Clustering hierarkis berbasis CF-Tree; merangkum subcluster padat, tahan fluktuasi lokal."},
        {"Kategori": "Model Lanjutan", "Nama": "Bayesian GMM diag", "Konfigurasi Utama": f"k in {K_UJI_M4}, covariance_type='diag', dirichlet_process prior=1.0, max_iter={BGMM_MAX_ITER_M4}", "Alasan Domain / Teknis": "Ekstensi probabilistik Bayesian dari GMM diag M2–M3 dengan regularisasi variasi (VI) & bobot adaptif."},
    ])
    dok_m4.to_csv(OUT_DIR_M4 / "m4_dokumentasi_model_representasi.csv", index=False)


def tabel_muatan_pca_nmf():
    """Tabel muatan PCA dan komponen NMF."""
    global pca_load_m4, nmf_comp_m4
    pca_load_m4 = pd.DataFrame(
        rep_pca_tr.pca_.components_.T,
        index=FITUR_M3_TERPILIH,
        columns=[f"PC{i+1} ({100*v:.1f}%)" for i, v in enumerate(rep_pca_tr.pca_.explained_variance_ratio_)]
    )
    nmf_comp_m4 = pd.DataFrame(
        rep_nmf_tr.nmf_.components_.T,
        index=FITUR_M3_TERPILIH,
        columns=[f"Faktor_NMF_{i+1}" for i in range(NMF_N_KOMPONEN_M4)]
    )
    pca_load_m4.to_csv(OUT_DIR_M4 / "m4_pca_muatan_7d.csv")
    nmf_comp_m4.to_csv(OUT_DIR_M4 / "m4_nmf_komponen_domain.csv")

    print(f"=== Muatan Komponen PCA Ortogonal ({rep_pca_tr.pca_.n_components_} PC menjelaskan "
          f"{100*rep_pca_tr.pca_.explained_variance_ratio_.sum():.1f}% varians 7D) ===")
    print(pca_load_m4.round(3).to_string())
    print(f"\n=== Matriks Basis Faktor Domain NMF (4 Faktor, reconstruction_err={rep_nmf_tr.nmf_.reconstruction_err_:.3f}) ===")
    print(nmf_comp_m4.round(3).to_string())


def cv_m4(model_cls, k, rep_mode="orig_7d", pakai_1nn=False):
    '''5-fold CV anti-leakage untuk Milestone 4.
    Mengukur metrik pada ruang representasi aktif DAN Silhouette pada ruang acuan 7D Exp C (Sil_ref_7D).'''
    baris = []
    for f in range(N_FOLD):
        Xtr_7 = FOLDS_M4_7D[f]["Xtr"]
        Xva_7 = FOLDS_M4_7D[f]["Xva"]

        rep = RepresentasiM4(mode=rep_mode).fit(Xtr_7)
        Ztr = rep.transform(Xtr_7)
        Zva = rep.transform(Xva_7)

        t0 = time.perf_counter()
        m = model_cls(k=k).fit(Ztr)
        waktu_fit = time.perf_counter() - t0
        lab_tr = np.asarray(m.labels_)

        if pakai_1nn:
            idx_nn = NearestNeighbors(n_neighbors=1).fit(Ztr.values).kneighbors(Zva.values)[1][:, 0]
            lab_va = lab_tr[idx_nn]
        else:
            lab_va = np.asarray(m.predict(Zva))

        met = metrik_kandidat(Zva, lab_va, Ztr, lab_tr)
        # Evaluasi jujur pada ruang acuan 7D Exp C yang sama untuk perbandingan adil antar-representasi
        met_ref7 = metrik_kandidat(Xva_7, lab_va, Xtr_7, lab_tr)
        met["sil_ref_7d"] = met_ref7["silhouette"]
        met["db_ref_7d"]  = met_ref7["davies_bouldin"]
        met["neg_ref_7d"] = met_ref7["% sampel silhouette < 0"]
        met["silhouette (fold latih)"] = metrik_kandidat(Ztr, lab_tr, Ztr, lab_tr)["silhouette"]
        met["n_dimensi"] = Ztr.shape[1]
        met["n_params"] = hitung_n_params_m4(m, Ztr.shape[1])
        met["waktu_fit_detik"] = waktu_fit
        if hasattr(m, "ekstra") and not pakai_1nn:
            met.update(m.ekstra(Ztr, Zva))
        baris.append({"fold": f, "n_latih": len(Ztr), "n_validasi": len(Zva), **met})
    return pd.DataFrame(baris).set_index("fold")


def tabel_perbandingan_m4():
    """EXP-30: tabel perbandingan Experiment A, B, C."""
    global rows_tampil_m4, rows_angka_m4, pf_m4, diff_m4, key, cv, sp, k_, cv_a, cv_a_1, cv1, d_sil
    global d_ref7, d_db, d_neg, n_pos, n_pos7, is_expA, row_num, r_pf, r_df, i, tabel_m4_tampil
    global tabel_m4_angka, cv_bgmm2_7d
    # Susun tabel perbandingan komprehensif (konsisten dengan M1–M3: Sil, Sil_ref_7D, %sil<0, DB, Rasio B/W, %min, 1-NN, waktu)
    rows_tampil_m4, rows_angka_m4, pf_m4, diff_m4 = [], [], [], []
    for key, cv in CV_M4.items():
        sp = SPEC_M4[key]
        k_ = sp["k"]
        cv_a   = CV_M4[("Exp A: Previous Best", f"K-Means (k={k_})", "Rep A: Selected 7D (M3)")]
        cv_a_1 = CV_M4_1NN[("Exp A: Previous Best", f"K-Means (k={k_})", "Rep A: Selected 7D (M3)")]
        cv1    = CV_M4_1NN[key]

        d_sil   = cv["silhouette"].values - cv_a["silhouette"].values
        d_ref7  = cv["sil_ref_7d"].values - cv_a["sil_ref_7d"].values
        d_db    = cv["davies_bouldin"].values - cv_a["davies_bouldin"].values
        d_neg   = cv["% sampel silhouette < 0"].values - cv_a["% sampel silhouette < 0"].values
        n_pos   = int((d_sil > 0).sum()) if not np.isnan(d_sil).any() else 0
        n_pos7  = int((d_ref7 > 0).sum()) if not np.isnan(d_ref7).any() else 0
        is_expA = (sp["grup"] == "Exp A: Previous Best")

        rows_tampil_m4.append({
            "Grup": sp["grup"],
            "Model": f"{sp['model_nama']} (k={k_})",
            "Representasi": sp["rep_nama"],
            "Dim": f"{cv['n_dimensi'].mean():.1f}",
            "Params": int(round(cv["n_params"].mean())),
            "Silhouette CV ↑": mean_sd(cv["silhouette"]),
            "ΔSil vs A (fold+)": "-" if is_expA else f"{d_sil.mean():+.3f} ({n_pos}/5)",
            "Sil_ref_7D ↑": mean_sd(cv["sil_ref_7d"]),
            "ΔSil_7D (fold+)": "-" if is_expA else f"{d_ref7.mean():+.3f} ({n_pos7}/5)",
            "% sil < 0 ↓": mean_sd(cv["% sampel silhouette < 0"]),
            "Davies-Bouldin ↓": mean_sd(cv["davies_bouldin"]),
            "Rasio B/W ↑": mean_sd(cv["rasio antar/dalam (B/W)"]),
            "% klaster min": f"{cv['% cluster terkecil'].mean():.1f}",
            "Sil 1-NN ↑": mean_sd(cv1["silhouette"]),
            "Fit (dtk)": f"{cv['waktu_fit_detik'].mean():.3f}",
        })

        row_num = {
            "Grup": sp["grup"], "Model": f"{sp['model_nama']} (k={k_})", "k": k_,
            "Model_keluarga": sp["model_nama"], "Representasi": sp["rep_nama"], "rep_mode": sp["rep_mode"],
            "n_dimensi": cv["n_dimensi"].mean(), "n_params": cv["n_params"].mean(),
            "waktu_fit_detik": cv["waktu_fit_detik"].mean(),
            "sil_mean": cv["silhouette"].mean(), "sil_std": cv["silhouette"].std(ddof=1),
            "delta_sil_vs_A": d_sil.mean(), "delta_sil_std": d_sil.std(ddof=1), "fold_sil_pos": n_pos,
            "sil_ref7_mean": cv["sil_ref_7d"].mean(), "sil_ref7_std": cv["sil_ref_7d"].std(ddof=1),
            "delta_ref7_vs_A": d_ref7.mean(), "fold_ref7_pos": n_pos7,
            "neg_mean": cv["% sampel silhouette < 0"].mean(), "neg_std": cv["% sampel silhouette < 0"].std(ddof=1),
            "delta_neg_vs_A": d_neg.mean(),
            "db_mean": cv["davies_bouldin"].mean(), "db_std": cv["davies_bouldin"].std(ddof=1),
            "delta_db_vs_A": d_db.mean(),
            "bw_mean": cv["rasio antar/dalam (B/W)"].mean(),
            "ch_mean": cv["calinski_harabasz"].mean(),
            "pct_terkecil": cv["% cluster terkecil"].mean(),
            "sil_1nn_mean": cv1["silhouette"].mean(),
            "delta_1nn_vs_A": cv1["silhouette"].mean() - cv_a_1["silhouette"].mean(),
        }
        if "log-likelihood validasi (per sampel)" in cv:
            row_num["loglik_val_per_n"] = cv["log-likelihood validasi (per sampel)"].mean()
            row_num["konvergen_vi_folds"] = int((cv["konvergen (VI)"] >= 1).sum())
        rows_angka_m4.append(row_num)

        r_pf = {"Grup": sp["grup"], "Model": f"{sp['model_nama']} (k={k_})", "Representasi": sp["rep_nama"]}
        r_df = {"Grup": sp["grup"], "Model": f"{sp['model_nama']} (k={k_})", "Representasi": sp["rep_nama"]}
        for i in range(N_FOLD):
            r_pf[f"Fold {i+1}"] = round(float(cv["silhouette"].iloc[i]), 3) if pd.notna(cv["silhouette"].iloc[i]) else np.nan
            r_df[f"Fold {i+1}"] = round(float(d_sil[i]), 3) if pd.notna(d_sil[i]) else np.nan
        r_pf["Rata-rata"] = round(float(cv["silhouette"].mean()), 3)
        r_pf["Std"]       = round(float(cv["silhouette"].std(ddof=1)), 3)
        r_df["Rata-rata"] = round(float(d_sil.mean()), 3)
        r_df["Std"]       = round(float(d_sil.std(ddof=1)), 3)
        pf_m4.append(r_pf)
        if not is_expA:
            diff_m4.append(r_df)

    tabel_m4_tampil = pd.DataFrame(rows_tampil_m4)
    tabel_m4_angka  = pd.DataFrame(rows_angka_m4)
    tabel_m4_tampil.to_csv(OUT_DIR_M4 / "m4_perbandingan_model_tampil.csv", index=False)
    tabel_m4_angka.to_csv(OUT_DIR_M4 / "m4_perbandingan_model_angka.csv", index=False)
    pd.DataFrame(pf_m4).to_csv(OUT_DIR_M4 / "m4_silhouette_per_fold.csv", index=False)
    pd.DataFrame(diff_m4).to_csv(OUT_DIR_M4 / "m4_selisih_vs_expA_silhouette.csv", index=False)

    print(f"\n=== TABEL PERBANDINGAN UTAMA MILESTONE 4 ({len(CV_M4)} Konfigurasi x 5 Fold) ===")
    print(tabel_m4_tampil.to_string(index=False))

    # Perbandingan langsung ekstensi probabilistik: Bayesian GMM diag (k=2) M4 vs GMM diag (k=2) M3 (pada 7D yang sama)
    cv_bgmm2_7d = CV_M4[("Exp B2: Model Baru @ 7D", "Bayesian GMM diag (k=2)", "Rep A: Selected 7D (M3)")]
    print(f"\nCatatan Ekstensi Probabilistik (7D): Bayesian GMM diag (k=2) Sil CV = {cv_bgmm2_7d['silhouette'].mean():.3f} "
          f"(DB={cv_bgmm2_7d['davies_bouldin'].mean():.3f}, %sil<0={cv_bgmm2_7d['% sampel silhouette < 0'].mean():.2f}%) "
          f"vs GMM diag (k=2) M3 = 0.187 (DB=2.105, %sil<0=20.15%).")


def tabel_stabilitas_ami_m4():
    """EXP-31: tabel stabilitas dan AMI."""
    global tabel_stab_ami_m4, kol_ringkas_stab
    tabel_stab_ami_m4 = pd.DataFrame(stab_m4_rows)
    tabel_stab_ami_m4.to_csv(OUT_DIR_M4 / "m4_stabilitas_dan_ami.csv", index=False)

    kol_ringkas_stab = [
        "Grup", "Model", "Representasi", "ARI_seed_mean", "ARI_sub_mean", "ARI_sub_min",
        "ARI_vs_ExpA", "AMI_geo", "AMI_d_fee", "AMI_gap_flag", "AMI_flag_imputasi"
    ]
    print("=== Stabilitas ARI (20 Seed & 20 Subsampel 80%), ARI vs Exp A, dan AMI Eksternal/Artefak ===")
    print(tabel_stab_ami_m4[kol_ringkas_stab].round(3).to_string(index=False))


# 5) Profil Centroid (z-score 7D) & Median Satuan Asli untuk Kandidat Finalis P12 (Utama & Pembanding k=3)
def simpan_profil_m4(row_fin, awalan):
    key_f = (row_fin["Grup"], row_fin["Model"], row_fin["Representasi"])
    lab_f = LAB_M4_TRAIN[key_f]
    cen_z = X_train_7D_s.groupby(lab_f).mean()
    med_a = X_train_7D_imp.groupby(lab_f).median()
    med_a["n_kota"] = lab_f.value_counts().sort_index()
    med_a["pct_kota"] = (100.0 * med_a["n_kota"] / len(lab_f)).round(1)
    cen_z.to_csv(OUT_DIR_M4 / f"m4_profil_{awalan}_centroid_z.csv")
    med_a.to_csv(OUT_DIR_M4 / f"m4_profil_{awalan}_median_asli.csv")
    return cen_z, med_a


def evaluasi_profil_finalis():
    """EXP-33: profil centroid dan median finalis."""
    global cen_fin_z, med_fin_asli, cen_k3_z, med_k3_asli
    cen_fin_z, med_fin_asli = simpan_profil_m4(finalis_utama, "finalis")
    cen_k3_z, med_k3_asli   = simpan_profil_m4(finalis_k3, "pembanding_k3")

    print(f"\n=== Profil Finalis Rekomendasi P12: {finalis_utama['Model']} @ {finalis_utama['Representasi']} ===")
    print("Centroid (z-score pada 7 fitur Exp C):")
    print(cen_fin_z.round(2).to_string())
    print("\nMedian Satuan Asli (EUR/jiwa, kg/jiwa, %):")
    print(med_fin_asli.round(2).to_string())

    print(f"\n=== Profil Pembanding k=3 untuk P12: {finalis_k3['Model']} @ {finalis_k3['Representasi']} ===")
    print(med_k3_asli.round(2).to_string())


def evaluasi_keputusan_m4():
    """EXP-32: aturan keputusan, H7-H9, finalis P12, dan 6 pertanyaan."""
    global keputusan_m4_rows, _, r, k_, ref_a, sa, sb, sc, sd, n_ok, status, tabel_keputusan_m4
    global sub_B1, sub_B2, sub_C, h7_full, h7_part, h8_full, h8_part, h9_ok, h9_all, tabel_hip_m4, h
    global layak_m4, sub_l_k2, sub_l_k3, finalis_k2, finalis_k3, finalis_utama, konsisten_m4, par_expA_avg
    global par_B2_avg, par_B1_avg, best_B2, best_C, best_B1, tabel_6q_m4
    # 1) Evaluasi aturan keputusan peningkatan model vs Experiment A (pada k yang sama)
    keputusan_m4_rows = []
    for _, r in gabung_m4.iterrows():
        if r["Grup"] == "Exp A: Previous Best":
            continue
        k_ = int(r["k"])
        ref_a = gabung_m4[(gabung_m4["Grup"] == "Exp A: Previous Best") & (gabung_m4["k"] == k_)].iloc[0]

        sa = bool(r["delta_sil_vs_A"] > AMBANG_SELISIH_SIL and r["fold_sil_pos"] == N_FOLD and r["delta_ref7_vs_A"] >= -AMBANG_SELISIH_SIL)
        sb = bool(r["db_mean"] <= ref_a["db_mean"] and r["neg_mean"] <= ref_a["neg_mean"])
        sc = bool(r["delta_1nn_vs_A"] > 0)
        sd = bool(r["pct_terkecil"] >= SYARAT_UKURAN_MIN and r["ARI_sub_mean"] >= AMBANG_ARI_SUBSAMPEL)
        n_ok = sum([sa, sb, sc, sd])

        if n_ok == 4:
            status = "Meningkat konsisten (mengungguli Exp A)"
        elif sa and sd:
            status = "Meningkat dengan kompromi (cek DB/%sil<0/1-NN)"
        elif sd and r["delta_ref7_vs_A"] > 0:
            status = "Naik tipis / setara stabil (belum melampaui ambang +0,02)"
        elif sd and abs(r["delta_ref7_vs_A"]) <= AMBANG_SELISIH_SIL:
            status = "Setara pada ruang 7D & stabil (alternatif sebanding)"
        else:
            status = "Tidak mengungguli Exp A (hasil negatif valid)"

        keputusan_m4_rows.append({
            "Grup": r["Grup"],
            "Model": r["Model"],
            "Representasi": r["Representasi"],
            "Dim": f"{r['n_dimensi']:.1f}",
            "Params (vs A)": f"{int(round(r['n_params']))} (vs {int(round(ref_a['n_params']))})",
            "ΔSil (fold+)": f"{r['delta_sil_vs_A']:+.3f} ({int(r['fold_sil_pos'])}/5)",
            "ΔSil_7D (fold+)": f"{r['delta_ref7_vs_A']:+.3f} ({int(r['fold_ref7_pos'])}/5)",
            "ΔDB": f"{r['delta_db_vs_A']:+.3f}",
            "Δ%sil<0": f"{r['delta_neg_vs_A']:+.1f}",
            "ARI sub": round(float(r["ARI_sub_mean"]), 3),
            "Syarat (a,b,c,d)": f"{int(sa)},{int(sb)},{int(sc)},{int(sd)}",
            "Keputusan": status,
        })

    tabel_keputusan_m4 = pd.DataFrame(keputusan_m4_rows)
    tabel_keputusan_m4.to_csv(OUT_DIR_M4 / "m4_keputusan_pengembangan_model.csv", index=False)
    print("=== Evaluasi Empat Syarat Keputusan Pengembangan Model Milestone 4 (vs Exp A) ===")
    print(tabel_keputusan_m4.to_string(index=False))

    # 2) Verdik Hipotesis Kerja Milestone 4 (H7, H8, H9)
    sub_B1 = gabung_m4[gabung_m4["Grup"] == "Exp B1: Rep Baru + KM"]
    sub_B2 = gabung_m4[gabung_m4["Grup"] == "Exp B2: Model Baru @ 7D"]
    sub_C  = gabung_m4[gabung_m4["Grup"] == "Exp C: Model+Rep Terbaik"]

    h7_full = ((sub_B1["delta_sil_vs_A"] > AMBANG_SELISIH_SIL) & (sub_B1["fold_sil_pos"] == N_FOLD) &
               (sub_B1["delta_ref7_vs_A"] >= -AMBANG_SELISIH_SIL) & (sub_B1["ARI_sub_mean"] >= AMBANG_ARI_SUBSAMPEL)).any()
    h7_part = ((sub_B1["delta_sil_vs_A"] > AMBANG_SELISIH_SIL) & (sub_B1["fold_sil_pos"] == N_FOLD) &
               (sub_B1["ARI_sub_mean"] >= AMBANG_ARI_SUBSAMPEL)).any()
    HIPOTESIS_M4["H7"] = {
        "verdik": "dikuatkan" if h7_full else ("dikuatkan sebagian (naik di ruang baru, turun di 7D)" if h7_part else "ditolak"),
        "bukti": "; ".join(
            f"{r['Representasi'].split(':')[0]} ({r['Model']}): ΔSil={r['delta_sil_vs_A']:+.3f} ({int(r['fold_sil_pos'])}/5), "
            f"ΔSil_7D={r['delta_ref7_vs_A']:+.3f}, ARI={r['ARI_sub_mean']:.3f}"
            for _, r in sub_B1.iterrows()
        ),
    }

    h8_full = ((sub_B2["delta_sil_vs_A"] > AMBANG_SELISIH_SIL) & (sub_B2["fold_sil_pos"] == N_FOLD) &
               (sub_B2["ARI_sub_mean"] >= AMBANG_ARI_SUBSAMPEL)).any()
    h8_part = ((sub_B2["delta_sil_vs_A"] > 0) & (sub_B2["ARI_sub_mean"] >= AMBANG_ARI_SUBSAMPEL)).any()
    HIPOTESIS_M4["H8"] = {
        "verdik": "dikuatkan" if h8_full else ("dikuatkan sebagian (naik tipis <0,02)" if h8_part else "ditolak"),
        "bukti": "; ".join(
            f"{r['Model']}: ΔSil={r['delta_sil_vs_A']:+.3f} ({int(r['fold_sil_pos'])}/5), ARI={r['ARI_sub_mean']:.3f}"
            for _, r in sub_B2.iterrows()
        ),
    }

    h9_ok = ((sub_C["ARI_sub_mean"] >= AMBANG_ARI_SUBSAMPEL) &
             (sub_C["AMI_gap_flag"] < AMBANG_AMI_ARTEFAK) &
             (sub_C["AMI_flag_imputasi"] < AMBANG_AMI_ARTEFAK)).any()
    h9_all = ((sub_C["ARI_sub_mean"] >= AMBANG_ARI_SUBSAMPEL) &
              (sub_C["AMI_gap_flag"] < AMBANG_AMI_ARTEFAK) &
              (sub_C["AMI_flag_imputasi"] < AMBANG_AMI_ARTEFAK)).all()
    HIPOTESIS_M4["H9"] = {
        "verdik": "dikuatkan" if h9_all else ("dikuatkan sebagian" if h9_ok else "ditolak"),
        "bukti": "; ".join(
            f"{r['Model']} @ {r['Representasi'].split(':')[0]}: ARI={r['ARI_sub_mean']:.3f}, "
            f"AMI_gap={r['AMI_gap_flag']:.3f}, AMI_imp={r['AMI_flag_imputasi']:.3f}"
            for _, r in sub_C.iterrows()
        ),
    }

    tabel_hip_m4 = pd.DataFrame(HIPOTESIS_M4).T[["verdik", "bukti"]]
    tabel_hip_m4.to_csv(OUT_DIR_M4 / "m4_hipotesis.csv")
    print("\n=== Verdik Hipotesis Kerja Milestone 4 (H7–H9) ===")
    for h, r in tabel_hip_m4.iterrows():
        print(f"  {h}: {r['verdik'].upper()} -> {r['bukti']}")

    # 3) Penetapan Kandidat Rekomendasi P12 secara objektif (layak, stabil ARI>=0.80, klaster>=5%, unggul pada Sil_ref_7D & Sil_CV)
    layak_m4 = gabung_m4[
        (gabung_m4["pct_terkecil"] >= SYARAT_UKURAN_MIN) &
        (gabung_m4["ARI_sub_mean"] >= AMBANG_ARI_SUBSAMPEL) &
        (gabung_m4["AMI_gap_flag"] < AMBANG_AMI_ARTEFAK) &
        (gabung_m4["AMI_flag_imputasi"] < AMBANG_AMI_ARTEFAK)
    ].copy()
    if len(layak_m4) == 0:
        layak_m4 = gabung_m4.copy()

    sub_l_k2 = layak_m4[layak_m4["k"] == 2]
    sub_l_k3 = layak_m4[layak_m4["k"] == 3]
    finalis_k2 = (sub_l_k2 if len(sub_l_k2) > 0 else gabung_m4[gabung_m4["k"] == 2]).sort_values(["sil_ref7_mean", "sil_mean"], ascending=False).iloc[0]
    finalis_k3 = (sub_l_k3 if len(sub_l_k3) > 0 else gabung_m4[gabung_m4["k"] == 3]).sort_values(["sil_ref7_mean", "sil_mean"], ascending=False).iloc[0]
    finalis_utama = layak_m4.sort_values(["sil_ref7_mean", "sil_mean"], ascending=False).iloc[0]

    # 4) Ringkasan Kuantitatif 6 Pertanyaan Wajib Milestone 4 (Slide 5)
    konsisten_m4 = int((tabel_keputusan_m4["Keputusan"] == "Meningkat konsisten (mengungguli Exp A)").sum())
    par_expA_avg = float(gabung_m4[gabung_m4["Grup"] == "Exp A: Previous Best"]["n_params"].mean())
    par_B2_avg   = float(sub_B2["n_params"].mean())
    par_B1_avg   = float(sub_B1["n_params"].mean())
    best_B2 = sub_B2.sort_values("delta_sil_vs_A", ascending=False).iloc[0]
    best_C  = sub_C.sort_values("sil_ref7_mean", ascending=False).iloc[0]
    best_B1 = sub_B1.sort_values("sil_ref7_mean", ascending=False).iloc[0]

    tabel_6q_m4 = pd.DataFrame([
        {
            "Pertanyaan Evaluasi (Slide 5 M4)": "1. Apakah model baru memberikan peningkatan performa?",
            "Bukti Kuantitatif Aktual": (
                f"Exp B2 (7D): terbaik {best_B2['Model']} ΔSil={best_B2['delta_sil_vs_A']:+.3f} ({int(best_B2['fold_sil_pos'])}/5 fold); "
                f"Exp C ({BEST_REP_B1_NAMA.split(':')[0]}): terbaik {best_C['Model']} ΔSil={best_C['delta_sil_vs_A']:+.3f}, "
                f"ΔSil_7D={best_C['delta_ref7_vs_A']:+.3f}; H8={HIPOTESIS_M4['H8']['verdik']}"
            ),
            "Ringkasan Jawaban": "Ya (meningkat konsisten)" if h8_full else "Belum mengungguli K-Means secara konsisten pada ruang 7D (temuan negatif valid)",
        },
        {
            "Pertanyaan Evaluasi (Slide 5 M4)": "2. Apakah representasi data baru lebih sesuai?",
            "Bukti Kuantitatif Aktual": (
                f"Exp B1 terbaik pada ruang 7D: {best_B1['Representasi']} ({best_B1['Model']}) -> "
                f"Sil CV={best_B1['sil_mean']:.3f} (ΔSil={best_B1['delta_sil_vs_A']:+.3f}), "
                f"Sil_ref_7D={best_B1['sil_ref7_mean']:.3f} (Δ={best_B1['delta_ref7_vs_A']:+.3f}); H7={HIPOTESIS_M4['H7']['verdik']}"
            ),
            "Ringkasan Jawaban": "Ya (memperbaiki separabilitas secara adil)" if h7_full else "Berdampak pada ruang transformasi, namun perlu dibaca hati-hati terhadap ruang acuan 7D",
        },
        {
            "Pertanyaan Evaluasi (Slide 5 M4)": "3. Apakah peningkatan performa konsisten?",
            "Bukti Kuantitatif Aktual": (
                f"{konsisten_m4}/{len(tabel_keputusan_m4)} kombinasi lulus seluruh 4 syarat (a,b,c,d) pada 5/5 fold dan 1-NN"
            ),
            "Ringkasan Jawaban": "Ya pada kombinasi yang lulus 4/4 syarat" if konsisten_m4 > 0 else "Tidak ada kandidat baru yang konsisten melampaui Exp A di 5/5 fold",
        },
        {
            "Pertanyaan Evaluasi (Slide 5 M4)": "4. Apakah kompleksitas model meningkat?",
            "Bukti Kuantitatif Aktual": (
                f"Rata-rata parameter bebas: Exp A={par_expA_avg:.1f} vs Exp B1 (Rep Baru)={par_B1_avg:.1f} vs Exp B2 (Model Baru)={par_B2_avg:.1f}; "
                f"waktu latih Exp A={gabung_m4[gabung_m4['Grup']=='Exp A: Previous Best']['waktu_fit_detik'].mean():.3f} dtk vs "
                f"Exp B2={sub_B2['waktu_fit_detik'].mean():.3f} dtk"
            ),
            "Ringkasan Jawaban": "Model lanjutan (BIRCH/Bayesian GMM) meningkatkan kompleksitas & waktu latih; PCA/NMF justru menurunkan dimensi",
        },
        {
            "Pertanyaan Evaluasi (Slide 5 M4)": "5. Apa kelemahan pendekatan yang digunakan?",
            "Bukti Kuantitatif Aktual": (
                f"Sil_ref_7D maks seluruh eksperimen={gabung_m4['sil_ref7_mean'].max():.3f} (<0,25); "
                f"ARI subsampel terendah={gabung_m4['ARI_sub_mean'].min():.3f}; sensitivitas skala metrik antar-ruang representasi"
            ),
            "Ringkasan Jawaban": "Distribusi data tetap berupa gradien kontinu; transformasi dimensi dapat mengaburkan interpretabilitas langsung jika tidak diaudit pada ruang 7D",
        },
        {
            "Pertanyaan Evaluasi (Slide 5 M4)": "6. Model mana yang layak dikembangkan lebih lanjut (Rekomendasi P12)?",
            "Bukti Kuantitatif Aktual": (
                f"Finalis Utama: {finalis_utama['Model']} @ {finalis_utama['Representasi']} "
                f"(Sil CV={finalis_utama['sil_mean']:.3f}, Sil_ref_7D={finalis_utama['sil_ref7_mean']:.3f}, "
                f"DB={finalis_utama['db_mean']:.3f}, ARI={finalis_utama['ARI_sub_mean']:.3f}, Params={int(round(finalis_utama['n_params']))}); "
                f"Pembanding k=3: {finalis_k3['Model']} @ {finalis_k3['Representasi']} (Sil_ref_7D={finalis_k3['sil_ref7_mean']:.3f})"
            ),
            "Ringkasan Jawaban": f"Rekomendasi P12: {finalis_utama['Model']} @ {finalis_utama['Representasi']} (dengan pembanding k=3)",
        },
    ])
    tabel_6q_m4.to_csv(OUT_DIR_M4 / "m4_ringkasan_6_pertanyaan.csv", index=False)
    print("\n=== Ringkasan Kuantitatif 6 Pertanyaan Evaluasi Wajib Milestone 4 (Slide 5) ===")
    print(tabel_6q_m4.to_string(index=False))


def simpan(tabel, nama, judul=None, bulat=3):
    tabel.to_csv(OUT / f"{nama}.csv")
    print(f"\n=== {judul or nama} ===")
    print(tabel.round(bulat).to_string())


def samakan(acuan, lab, k, pakai=None):
    """Ganti nomor klaster `lab` agar paling cocok dengan `acuan` (dihitung pada baris `pakai`)."""
    pakai = slice(None) if pakai is None else pakai
    C = np.zeros((k, k))
    np.add.at(C, (lab[pakai], acuan[pakai]), 1)
    a, b = linear_sum_assignment(-C)
    peta = np.empty(k, dtype=int); peta[a] = b
    return peta[lab]


def pct(x):
    return 100 * float(np.mean(x))


def gerbang_reproduksi_m5():
    """EXP-35: gerbang reproduksi Tabel 1.2."""
    global ACUAN, rg, baris, f, k, a, v, nama, hasil, acu, tol, a_, b_, h, repro
    ACUAN = {("F1",2):(0.202,1.891,4.1,0.975), ("F1",3):(0.155,2.101,10.5,0.934),
             ("F2",2):(0.183,2.099,15.2,0.901), ("F2",3):(0.108,2.488,39.8,0.927),
             ("F3",2):(0.230,1.713,3.4,0.971),  ("F3",3):(0.194,1.683,5.1,0.980),
             ("F4",2):(0.250,1.586,2.5,0.965),  ("F4",3):(0.216,1.557,3.8,0.976)}
    rg = per_fold.groupby(["finalis", "k"])[["sil_sendiri", "db", "neg_sendiri"]].mean()
    baris = []
    for (f, k), a in ACUAN.items():
        v = (*rg.loc[(f, k)].values, PENUH[f, k]["ari_sub"])
        for nama, hasil, acu, tol in zip(["Silhouette CV", "Davies-Bouldin", "% sil<0", "ARI subsampel"], v, a, [6e-4, 6e-4, 0.06, 6e-4]):
            baris.append(dict(finalis=f, k=k, metrik=nama, hasil=hasil, acuan=acu, lulus=abs(hasil - acu) <= tol))
    for a_, b_, k, acu in [("F1","F3",2,0.705), ("F1","F3",3,0.621), ("F4","F3",2,0.986), ("F4","F3",3,0.985)]:
        h = adjusted_rand_score(PENUH[a_, k]["lab"], PENUH[b_, k]["lab"])
        baris.append(dict(finalis=f"{a_} vs {b_}", k=k, metrik="ARI antarfinalis", hasil=h, acuan=acu, lulus=abs(h - acu) <= 6e-4))
    repro = pd.DataFrame(baris)
    simpan(repro.set_index(["finalis", "k", "metrik"]), "m5_1_reproduksi", "Gerbang reproduksi")


def analisis_distribusi_error():
    """E1 2.2: distribusi per konfigurasi dan perbandingan dengan F1."""
    global baris, f, k, p, s, ringkas, base, x, metrik, arah, r, d, v
    baris = []
    for f, k in KONFIG:
        p, s = PENUH[f, k], OOF[f, k]["sendiri"]
        baris.append(dict(finalis=f, k=k, sil_mean=s.mean(), sil_P10=np.quantile(s, .1), sil_median=np.median(s), pct_neg=pct(s < 0),
                          ukuran_yakin="posterior" if f == "F2" else "margin", yakin_P10_dalam_sampel=np.quantile(p["yakin"], .1),
                          yakin_median_dalam_sampel=np.median(p["yakin"]), jarak_median_dalam_sampel=np.median(p["jarak"]),
                          jarak_P95_dalam_sampel=np.quantile(p["jarak"], .95)))
    simpan(pd.DataFrame(baris).set_index(["finalis", "k"]), "m5_2_2_distribusi", "Distribusi per konfigurasi (silhouette out-of-fold)")
    ringkas = per_fold.groupby(["finalis", "k"])[["sil_sendiri", "neg_sendiri", "sil_r11", "sil_r7", "neg_r11", "neg_r7"]].agg(["mean", "std"])
    ringkas.columns = [f"{a}_{b}" for a, b in ringkas.columns]
    simpan(ringkas, "m5_2_2_dua_ruang", "Silhouette dan % sil<0 di ruang model sendiri dan dua ruang acuan (rata-rata, simpangan baku 5 fold)")

    baris = []
    for k in K_UJI:
        base = per_fold[(per_fold.finalis == "F1") & (per_fold.k == k)].set_index("fold")
        for f in ["F2", "F3", "F4"]:
            x = per_fold[(per_fold.finalis == f) & (per_fold.k == k)].set_index("fold")
            for metrik, arah in [("sil", 1), ("neg", -1)]:
                for r in ["r11", "r7"]:
                    d = arah * (x[f"{metrik}_{r}"] - base[f"{metrik}_{r}"])
                    v = "lebih ringan" if (d > 0).all() else "lebih berat" if (d < 0).all() else "tidak konsisten"
                    baris.append(dict(finalis=f, k=k, metrik=metrik, ruang=r, fold_lebih_baik=int((d > 0).sum()), verdik_vs_F1=v))
    simpan(pd.DataFrame(baris).set_index(["finalis", "k", "metrik", "ruang"]), "m5_2_2_vs_baseline", "Perbandingan dengan F1 (per fold)")


def analisis_perbatasan_outlier():
    """E1 2.3: perbatasan, outlier, tidak konsisten."""
    global perbatasan, baris, f, k, p, b, o, t, q
    def perbatasan(f, k):
        return PENUH[f, k]["yakin"] < (PERBATASAN_POSTERIOR if f == "F2" else PERBATASAN_MARGIN)
    baris = []
    for f, k in KONFIG:
        p = PENUH[f, k]; b, o, t, q = p["bermasalah"], p["outlier"], p["takkonsisten"], perbatasan(f, k)
        baris.append(dict(finalis=f, k=k, n_bermasalah=b.sum(), n_perbatasan=q.sum(), n_outlier=o.sum(), n_takkonsisten=t.sum(),
                          bermasalah_dan_perbatasan=(b & q).sum(), bermasalah_dan_outlier=(b & o).sum(),
                          bermasalah_dan_takkonsisten=(b & t).sum()))
    simpan(pd.DataFrame(baris).set_index(["finalis", "k"]), "m5_2_3_perbatasan_outlier", "Perbatasan, outlier, tidak konsisten")


def analisis_kota_bermasalah():
    """E1 2.4-2.5: kota bermasalah bersama/khas dan contoh kasus."""
    global baris, contoh, k, B, jml, peringkat, pilih, j, f, m, jenis, i, d
    baris, contoh = [], []
    for k in K_UJI:
        B = np.column_stack([PENUH[f, k]["bermasalah"] for f in ["F1", "F2", "F3"]])
        jml = B.sum(1)
        baris.append(dict(k=k, tidak_bermasalah=(jml == 0).sum(), tepat_dua=(jml == 2).sum(), bersama=(jml == 3).sum(),
                          khas_F1=((jml == 1) & B[:, 0]).sum(), khas_F2=((jml == 1) & B[:, 1]).sum(), khas_F3=((jml == 1) & B[:, 2]).sum(),
                          F4_bermasalah=PENUH["F4", k]["bermasalah"].sum(),
                          F4_juga_F3=(PENUH["F4", k]["bermasalah"] & B[:, 2]).sum()))
        peringkat = np.mean([pd.Series(OOF[f, k]["sendiri"]).rank(pct=True).values for f in ["F1", "F2", "F3"]], axis=0)
        pilih = [("bersama", i) for i in np.flatnonzero(jml == 3)[np.argsort(peringkat[jml == 3])][:5]]
        for j, f in enumerate(["F1", "F2", "F3"]):
            m = np.flatnonzero((jml == 1) & B[:, j])
            pilih += [(f"khas {f}", i) for i in m[np.argsort(OOF[f, k]["sendiri"][m])][:2]]
        for jenis, i in pilih:
            d = dict(k=k, jenis=jenis, istat=idx_train[i], nama=info["name"].iloc[i], provinsi=info["province"].iloc[i])
            d.update(X_asli.iloc[i].round(2).to_dict())
            d["organic_imputasi"] = int(info["flag_imputasi"].iloc[i])
            for f in ["F1", "F2", "F3"]:
                d[f"{f}_klaster_penuh"], d[f"{f}_klaster_oof"] = PENUH[f, k]["lab"][i], LAB_OOF[f, k][i]
                d[f"{f}_sil_oof"], d[f"{f}_jarak_dalam_sampel"] = OOF[f, k]["sendiri"][i], PENUH[f, k]["jarak"][i]
            contoh.append(d)
    simpan(pd.DataFrame(baris).set_index("k"), "m5_2_5_bersama_khas", "Kota bermasalah lintas finalis")
    contoh = pd.DataFrame(contoh).set_index(["k", "jenis", "istat"])
    simpan(contoh, "m5_2_4_contoh_kasus", "Contoh kasus kotamadya")


def analisis_karakteristik_auc():
    """E1 2.6: median kota bermasalah, AUC PC, dan rasio lembah."""
    global baris, f, k, b, c, SKOR_PC, S, lab, a, m, y, d, j, auc, kde, ma, mb, dens, tab_auc
    baris = []
    for f, k in KONFIG:
        b = PENUH[f, k]["bermasalah"]
        for c in FITUR11:
            baris.append(dict(finalis=f, k=k, fitur=c, median_bermasalah=X_asli[c][b].median(), median_lainnya=X_asli[c][~b].median()))
    simpan(pd.DataFrame(baris).set_index(["finalis", "k", "fitur"]), "m5_2_6_karakteristik", "Median: kota bermasalah vs lainnya")

    baris, SKOR_PC = [], {}
    for f, k in KONFIG:
        S = PCA(n_components=3, svd_solver="full").fit_transform(Z[FINALIS[f]["fitur"]].values)
        SKOR_PC[f, k] = S
        lab = PENUH[f, k]["lab"]
        for a, b in combinations(range(k), 2):
            m = np.isin(lab, [a, b]); y = lab[m] == b
            d = dict(finalis=f, k=k, pasangan=f"{a}-{b}")
            for j in range(3):
                auc = roc_auc_score(y, S[m, j]); d[f"AUC_PC{j+1}"] = max(auc, 1 - auc)
            kde = gaussian_kde(S[m, 0])
            ma, mb = np.median(S[lab == a, 0]), np.median(S[lab == b, 0])
            dens = kde(np.linspace(min(ma, mb), max(ma, mb), 200))
            d["rasio_lembah"] = dens.min() / min(dens[0], dens[-1])
            d["lembah_jelas"] = bool(d["rasio_lembah"] < RASIO_LEMBAH_JELAS)
            d["gradien_melemah"] = bool(d["AUC_PC1"] < 0.90 or d["lembah_jelas"])
            baris.append(d)
    tab_auc = pd.DataFrame(baris).set_index(["finalis", "k", "pasangan"]).sort_index()
    simpan(tab_auc, "m5_2_6_auc_pc", "AUC skor PC dan rasio lembah PC1")


def analisis_segmen():
    """EXP-37: analisis segmen."""
    global teks, geo, organik, payt, SEGMEN, baris, f, k, p, b, t, nama, seg, nilai, m, d, c
    global tab_seg, grup, judul
    def teks(s):
        return s.astype(object).where(s.notna(), "kosong").astype(str)
    geo = teks(info["geo"].astype("Int64"))
    organik = pd.Series(np.where(info["organic"].isna(), "imputasi", np.where(info["organic"] < 2, "< 2%", ">= 2%")), index=idx_train)
    payt = pd.Series(np.where(info["geo"] == 3, teks(info["size_class"]) + " | " + np.where(info["d_fee"] == 1, "PAYT", "STANDARD"), None), index=idx_train)
    SEGMEN = {"geo": geo, "region_impute": info["region_impute"], "size_class": teks(info["size_class"]),
              "urb_rev": teks(info["urb_rev"].astype("Int64")), "PAYT_di_geo3": payt,
              "organic": organik, "gap_flag": teks(info["gap_flag"])}
    baris = []
    for f, k in KONFIG:
        p = PENUH[f, k]; b, t = p["bermasalah"], p["takkonsisten"]
        for nama, seg in SEGMEN.items():
            for nilai in sorted(seg.dropna().unique()):
                m = (seg == nilai).values
                if nama == "region_impute" and m.sum() < N_MIN_SEGMEN:
                    continue
                d = dict(finalis=f, k=k, segmen=nama, nilai=nilai, n=int(m.sum()), pct_neg=pct(b[m]), median_yakin_dalam_sampel=np.median(p["yakin"][m]),
                         pct_takkonsisten=pct(t[m]), rata_neg_konfig=pct(b), rata_takkonsisten_konfig=pct(t))
                for c in range(3):
                    d[f"pct_klaster{c}"] = pct(p["lab"][m] == c) if c < k else np.nan
                d["sulit"] = bool(m.sum() >= N_MIN_SEGMEN and b.any() and d["pct_neg"] >= FAKTOR_SEGMEN * pct(b))
                d["tidak_stabil"] = bool(m.sum() >= N_MIN_SEGMEN and t.any() and d["pct_takkonsisten"] >= FAKTOR_SEGMEN * pct(t))
                baris.append(d)
    tab_seg = pd.DataFrame(baris)
    for nama, grup, judul in [("m5_3_2_wilayah", ["geo", "region_impute"], "3.2 Wilayah"), ("m5_3_3_ukuran_urban", ["size_class", "urb_rev"], "3.3 Ukuran dan urbanisasi"),
                              ("m5_3_4_payt", ["PAYT_di_geo3"], "3.4 PAYT vs STANDARD di geo = 3"), ("m5_3_5_kualitas_data", ["organic", "gap_flag"], "3.5 Kualitas data")]:
        simpan(tab_seg[tab_seg.segmen.isin(grup)].set_index(["finalis", "k", "segmen", "nilai"]), nama, judul)
    simpan(tab_seg[tab_seg.sulit | tab_seg.tidak_stabil].set_index(["finalis", "k", "segmen", "nilai"])
           [["n", "pct_neg", "rata_neg_konfig", "pct_takkonsisten", "rata_takkonsisten_konfig", "sulit", "tidak_stabil"]],
           "m5_3_7_segmen_sulit", "3.7 Segmen sulit dan tidak stabil")

    baris = []
    for f, k in KONFIG:
        for c in range(k):
            m = PENUH[f, k]["lab"] == c
            d = dict(finalis=f, k=k, klaster=c, n=int(m.sum()))
            d.update(X_asli[m][["cres", "csor", "plastic", "metal"]].median().to_dict())
            baris.append(d)
    simpan(pd.DataFrame(baris).set_index(["finalis", "k", "klaster"]), "m5_3_6_profil_biaya", "3.6 Median cres, csor, plastic, metal per klaster")


def analisis_ambang():
    """E3 4.2/4.4: ambang margin dan posterior."""
    global baris, profil, f, k, p, a, r, d, tab_amb, y, q
    baris, profil = [], []
    for f, k in KONFIG:
        p = PENUH[f, k]
        for a in (AMBANG_POSTERIOR if f == "F2" else AMBANG_MARGIN):
            r = p["yakin"] < a
            d = dict(finalis=f, k=k, ambang=a, n_ragu=int(r.sum()), pct_ragu=pct(r))
            if f == "F2":
                d.update(ragu_dan_silneg=int((r & p["bermasalah"]).sum()), ragu_dan_takkonsisten=int((r & p["takkonsisten"]).sum()),
                         yakin_tapi_silneg=int((~r & p["bermasalah"]).sum()), yakin_tapi_takkonsisten=int((~r & p["takkonsisten"]).sum()))
            baris.append(d)
            if r.any():
                profil.append(dict(finalis=f, k=k, ambang=a, n=int(r.sum()), **X_asli[r].median().to_dict()))
    tab_amb = pd.DataFrame(baris).set_index(["finalis", "k", "ambang"])
    simpan(tab_amb, "m5_4_2_ambang", "4.2/4.4 Ambang margin (F1, F3, F4) dan posterior (F2)")
    simpan(pd.DataFrame(profil).set_index(["finalis", "k", "ambang"]), "m5_4_2_profil_ragu", "Profil median kota ragu")
    baris = []
    for k in K_UJI:
        p = PENUH["F2", k]; y = p["yakin"] >= 0.95
        q = np.quantile(p["yakin"], [.01, .05, .10, .25, .50])
        baris.append(dict(k=k, P1=q[0], P5=q[1], P10=q[2], P25=q[3], median=q[4], n_posterior_095=int(y.sum()),
                          silneg=int((y & p["bermasalah"]).sum()), takkonsisten=int((y & p["takkonsisten"]).sum()),
                          silneg_atau_takkonsisten=int((y & (p["bermasalah"] | p["takkonsisten"])).sum())))
    simpan(pd.DataFrame(baris).set_index("k"), "m5_4_4_sebaran_posterior", "4.4 Sebaran posterior F2 dan kota berposterior >= 0,95", bulat=4)


def analisis_k2_vs_k3():
    """E3 4.3: k = 2 lawan k = 3 dan saringan."""
    global baris, saring, rincian, per_geo, komposisi, f, l2, l3, ct, k, lab, ada, sk, c, d, a, _
    global tambah, C, tet, A, B, beda, dz, qa, qb, luar, ok, dinilai, lolos, g, ag, bg, dg, selisih, n_ok
    global s1, s2, s3, jumlah
    baris, saring, rincian, per_geo, komposisi = [], [], [], [], []
    for f in FINALIS:
        l2, l3 = PENUH[f, 2]["lab"], PENUH[f, 3]["lab"]
        ct = pd.crosstab(pd.Series(l2, name="k2"), pd.Series(l3, name="k3"))
        simpan(ct, f"m5_4_3_silang_{f}", f"Tabulasi silang k2 x k3, {f}")
        for k in K_UJI:
            lab = PENUH[f, k]["lab"]
            ada = info["geo"].notna().values
            sk = per_fold[(per_fold.finalis == f) & (per_fold.k == k)]
            for c in range(k):
                d = dict(finalis=f, k=k, klaster=c, n=int((lab == c).sum()), pct=pct(lab == c), ARI_sub=PENUH[f, k]["ari_sub"],
                         AMI_geo=adjusted_mutual_info_score(info["geo"][ada].astype(int), lab[ada]),
                         sil_sendiri=sk.sil_sendiri.mean(), sil_r11=sk.sil_r11.mean(), sil_r7=sk.sil_r7.mean(), DB=sk.db.mean())
                d.update(X_asli[lab == c].median().to_dict()); baris.append(d)

        a, _ = linear_sum_assignment(-ct.values.T)      # baris = klaster k3, kolom = klaster k2
        tambah = (set(range(3)) - set(a)).pop()
        C = PENUH[f, 3]["pusat"]
        tet = min((c for c in range(3) if c != tambah), key=lambda c: np.linalg.norm(C[c] - C[tambah]))
        A, B = l3 == tambah, l3 == tet
        beda = []
        for c in FINALIS[f]["fitur"]:
            dz = Z[c][A].mean() - Z[c][B].mean()
            qa, qb = X_asli[c][A].quantile([.25, .5, .75]).values, X_asli[c][B].quantile([.25, .5, .75]).values
            luar = (qa[1] < qb[0] or qa[1] > qb[2]) and (qb[1] < qa[0] or qb[1] > qa[2])
            ok = abs(dz) >= 0.8 and luar
            rincian.append(dict(finalis=f, fitur=c, selisih_z=dz, median_tambahan=qa[1], median_tetangga=qb[1], beda_jelas=ok))
            if ok:
                beda.append((c, np.sign(dz)))
        dinilai, lolos = 0, 0
        for g in [1, 2, 3]:
            ag, bg = A & (info["geo"] == g).values, B & (info["geo"] == g).values
            dg = dict(finalis=f, geo=g, n_tambahan=int(ag.sum()), n_tetangga=int(bg.sum()), dinilai=bool(ag.sum() >= 30 and bg.sum() >= 30))
            if dg["dinilai"]:
                dinilai += 1
                selisih = {c: Z[c][ag].mean() - Z[c][bg].mean() for c, _ in beda}
                n_ok = sum(selisih[c] * s >= 0.5 for c, s in beda)
                lolos += n_ok >= 2
                dg.update({f"selisih_z_{c}": v for c, v in selisih.items()}, n_fitur_searah=int(n_ok))
            per_geo.append(dg)
        s1, s2, s3 = len(beda) >= 2, pct(A) >= 5 and PENUH[f, 3]["ari_sub"] >= ARI_STABIL, dinilai >= 2 and lolos >= 2
        saring.append(dict(finalis=f, klaster_tambahan=tambah, tetangga=tet, fitur_beda=", ".join(c for c, _ in beda) or "-",
                           median_cres_tambahan=X_asli["cres"][A].median(), median_cres_tetangga=X_asli["cres"][B].median(),
                           median_csor_tambahan=X_asli["csor"][A].median(), median_csor_tetangga=X_asli["csor"][B].median(),
                           pct_ukuran=pct(A), geo_dinilai=dinilai, geo_lolos=lolos, geo_kosong_tambahan=int((A & info["geo"].isna().values).sum()),
                           syarat_beda=s1, syarat_ukuran_stabil=bool(s2), syarat_wilayah=bool(s3),
                           status_wilayah="dapat dinilai" if dinilai >= 2 else "tidak dapat dinilai", lebih_informatif=bool(s1 and s2 and s3)))
        jumlah = info["region_impute"][A].value_counts()
        komposisi += [dict(finalis=f, region=r, n=int(v), persen=100 * v / A.sum()) for r, v in jumlah.items()]
    simpan(pd.DataFrame(baris).set_index(["finalis", "k", "klaster"]), "m5_4_3_profil_k2_k3", "Profil dan ukuran k = 2 dan k = 3")
    simpan(pd.DataFrame(rincian).set_index(["finalis", "fitur"]), "m5_4_3_rincian_saringan", "Rincian selisih fitur klaster tambahan vs tetangga")
    simpan(pd.DataFrame(saring).set_index("finalis"), "m5_4_3_saringan_k3", "Saringan k = 3")
    simpan(pd.DataFrame(per_geo).set_index(["finalis", "geo"]), "m5_4_3_saringan_per_geo", "Saringan k = 3: selisih di dalam tiap geo")
    simpan(pd.DataFrame(komposisi).set_index(["finalis", "region"]), "m5_4_3_region_klaster_tambahan", "Komposisi region klaster tambahan")


def tabel_learning_curve():
    """E5: ringkasan learning curve."""
    global tab_lc
    tab_lc = lc.groupby(["finalis", "k", "ukuran"])[["n_latih", "sil_latih", "sil_validasi", "ARI_vs_penuh"]].mean()
    tab_lc["gap"] = tab_lc.sil_latih - tab_lc.sil_validasi
    tab_lc["sil_validasi_sd"] = lc.groupby(["finalis", "k", "ukuran"]).sil_validasi.std()
    tab_lc["ARI_sd"] = lc.groupby(["finalis", "k", "ukuran"]).ARI_vs_penuh.std()
    simpan(tab_lc, "m5_6_learning_curve", "Learning curve")


def banding(f, k, lab_baru, pos=None):
    ref = PENUH[f, k]["lab"] if pos is None else PENUH[f, k]["lab"][pos]
    return adjusted_rand_score(ref, lab_baru), pct(samakan(ref, lab_baru, k) != ref)


def tabel_noise():
    """E6 7.2: ringkasan noise."""
    global tab_noise
    tab_noise = pd.DataFrame(baris).groupby(["finalis", "k", "sigma"]).agg(
        ARI_mean=("ARI", "mean"), ARI_min=("ARI", "min"), pindah_mean=("pct_pindah", "mean"), pindah_maks=("pct_pindah", "max"))
    simpan(tab_noise, "m5_7_2_noise", "7.2 Noise (20 ulangan)")


def cek_reproduksi_imputasi():
    """E6 7.4: cek angka imputasi terhadap Milestone 3."""
    global cek
    cek = pd.DataFrame([dict(finalis=f, k=k, hasil=tab_imp.loc[("tanpa imputasi organic", f, k), "ARI"], acuan_M3=acu)
                        for (f, k), acu in {("F1", 2): 0.843, ("F1", 3): 0.923, ("F2", 2): 0.923}.items()]).set_index(["finalis", "k"])
    cek["cocok"] = (cek.hasil - cek.acuan_M3).abs() <= 0.002
    simpan(cek, "m5_7_4_cek_M3_imputasi", "Cek reproduksi imputasi terhadap Milestone 3")
    if not cek.cocok.all():
        raise RuntimeError("Angka imputasi Milestone 3 tidak tereproduksi; periksa sebelum melanjutkan.")


def cek_reproduksi_lofo():
    """E6 7.5: cek angka LOFO terhadap Milestone 3."""
    global cek
    cek = pd.DataFrame([dict(finalis="F1", k=k, fitur_dibuang="other", hasil=tab_abl.loc[("F1", k, "other"), "ARI"], acuan_M3=acu)
                        for k, acu in {2: 0.893, 3: 0.294}.items()]).set_index(["finalis", "k"])
    cek["cocok"] = (cek.hasil - cek.acuan_M3).abs() <= 0.002
    simpan(cek, "m5_7_5_cek_M3_lofo", "Cek reproduksi LOFO terhadap Milestone 3")
    if not cek.cocok.all():
        raise RuntimeError("Angka LOFO Milestone 3 tidak tereproduksi; periksa sebelum melanjutkan.")


def ringkasan_robustness():
    """E6 7.6: ringkasan robustness dan ARI antarfinalis."""
    global baris, f, k, lo, ab, ab7, tab_rob, a_, b_
    baris = []
    for f, k in KONFIG:
        lo = tab_loro.loc[(f, k)]
        ab = tab_abl.loc[(f, k)]
        ab7 = ab[ab.fitur_bersama]
        baris.append(dict(finalis=f, k=k, ARI_subsampel=PENUH[f, k]["ari_sub"],
                          noise_005=tab_noise.loc[(f, k, 0.05), "ARI_mean"], noise_010=tab_noise.loc[(f, k, 0.10), "ARI_mean"], noise_020=tab_noise.loc[(f, k, 0.20), "ARI_mean"],
                          LORO_sisa_min=lo.ARI_sisa.min(), LORO_tahan_min=lo.ARI_tahan.min(), n_region_dinilai=int(lo.ARI_tahan.notna().sum()),
                          tanpa_imputasi=tab_imp.loc[("tanpa imputasi organic", f, k), "ARI"], tanpa_ekstrem=tab_imp.loc[("tanpa 35 kota ekstrem", f, k), "ARI"],
                          ablasi7_min=ab7.ARI.min(), fitur7_paling_berpengaruh=ab7.ARI.idxmin(), ablasi_semua_min=ab.ARI.min()))
    tab_rob = pd.DataFrame(baris).set_index(["finalis", "k"])
    simpan(tab_rob, "m5_7_6_ringkasan_robustness", "7.6 Ringkasan robustness (ARI)")
    baris = []
    for k in K_UJI:
        for a_, b_ in combinations(FINALIS, 2):
            baris.append(dict(k=k, pasangan=f"{a_}-{b_}", ARI=adjusted_rand_score(PENUH[a_, k]["lab"], PENUH[b_, k]["lab"])))
    simpan(pd.DataFrame(baris).set_index(["k", "pasangan"]), "m5_7_6_ari_antarfinalis", "ARI antarfinalis")


def ringkasan_uji_dugaan():
    """Bab VIII: status uji dugaan penyebab."""
    global baris, f, k, p, r, seg, auc, lemah, out_rate, all_rate, status, lo, imp_setara
    global wil_setara, wil_stabil
    baris = []
    for f, k in KONFIG:
        p, r = PENUH[f, k], tab_rob.loc[(f, k)]
        seg = tab_seg[(tab_seg.finalis == f) & (tab_seg.k == k)]
        auc = tab_auc.loc[(f, k)].AUC_PC1
        lemah = tab_auc.loc[(f, k)].gradien_melemah
        out_rate, all_rate = pct(p["bermasalah"][p["outlier"]]), pct(p["bermasalah"])
        status = lambda melemah: "melemah" if melemah else "konsisten dengan bukti"
        lo = tab_loro.loc[(f, k)]
        imp_setara = not seg[(seg.segmen == "organic") & (seg.nilai != ">= 2%")].sulit.any()
        wil_setara = not seg[seg.segmen.isin(["gap_flag", "geo", "region_impute"])].sulit.any()
        wil_stabil = bool((lo.ARI_sisa >= ARI_STABIL).all() and (lo.ARI_tahan.dropna() >= ARI_STABIL).all())
        baris.append(dict(finalis=f, k=k,
                          gradien_AUC_PC1=f"{auc.min():.3f}-{auc.max():.3f}",
                          gradien_rasio_lembah_min=tab_auc.loc[(f, k)].rasio_lembah.min(),
                          gradien="melemah" if lemah.all() else f"sebagian ({int(lemah.sum())}/{len(lemah)} pasangan)" if lemah.any() else "konsisten dengan bukti",
                          tanpa_klaster=status(tab_gauss.loc[(f, k), "dugaan_melemah"]),
                          imputasi_organic=status(imp_setara and r.tanpa_imputasi >= ARI_STABIL),
                          imputasi_vs_085="lolos" if r.tanpa_imputasi >= ARI_M3_H6 else "belum",
                          pelaporan_wilayah=status(wil_setara and wil_stabil),
                          nilai_ekstrem=status(out_rate < FAKTOR_SEGMEN * all_rate and r.tanpa_ekstrem >= ARI_STABIL),
                          pct_bermasalah_di_outlier=out_rate, pct_bermasalah_semua=all_rate,
                          dominasi_satu_fitur=status(r.ablasi_semua_min >= ARI_STABIL)))
    simpan(pd.DataFrame(baris).set_index(["finalis", "k"]).T, "m5_8_uji_dugaan", "Ringkasan uji dugaan penyebab")