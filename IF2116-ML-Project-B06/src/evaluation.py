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
