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
# Milestone 2 sampai 5 (ML_final_M2_M3_M4_M5_rev_run.ipynb): evaluasi
# (isi kode evaluasi dipindahkan apa adanya dari notebook; tabel disimpan
# ke ``save_dir``, mis. ``results/tables/milestone_2/`` s.d. ``milestone_5/``)
# ===========================================================================

import json
import os
import platform
import sys
import time
import warnings
import zipfile
from itertools import combinations

import matplotlib.pyplot as plt
import scipy
import sklearn
from scipy.optimize import linear_sum_assignment
from scipy.stats import gaussian_kde, spearmanr
from sklearn.cluster import AgglomerativeClustering, Birch, BisectingKMeans, HDBSCAN, KMeans
from sklearn.decomposition import NMF
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import roc_auc_score, silhouette_score
from sklearn.mixture import BayesianGaussianMixture, GaussianMixture
from sklearn.preprocessing import MinMaxScaler, Normalizer, StandardScaler

try:
    from .data_preprocessing import FITUR, KOL_IMPUTASI, KOL_LOG, KOMP6, PraprosesSampah, TEST_SIZE
    from .feature_engineering import (
        FITUR_ENG_ALL,
        FITUR_ENG_BARU,
        FITUR_M3_TERPILIH,
        FITUR_ORIG_M3,
        KOL_LOG_ENG,
        NMF_N_KOMPONEN_M4,
        PCA_VAR_TARGET_M4,
        REPRESENTASI_M4,
        PraprosesSampahM3,
        RepresentasiM4,
        hitung_vif,
    )
    from .feature_selection import (
        CORR_THRESH_C,
        CORR_THRESH_D,
        N_REPEATS_INT_SEL,
        TOP_K_C,
        TOP_K_D,
        VAR_THRESH_MINMAX,
        SelektorFiturUnsupervised,
    )
    from .models import (
        BGMM_MAX_ITER_M4,
        BGMM_N_INIT_M4,
        BIRCH_BRANCHING_M4,
        BIRCH_REL_THRESH_M4,
        FINALIS_M5,
        FITUR7,
        FITUR11,
        HDB_ACUAN,
        HDB_METODE,
        HDB_MIN_CLUSTER,
        HDB_MIN_SAMPLES,
        MAX_ITER_BAWAAN,
        MAX_ITER_SENSITIVITAS,
        MODEL_LANJUTAN_M4,
        MODEL_P10,
        N_INIT,
        SEED_MODEL_M2,
        SEED_MODEL_M4,
        TIPE_KOV,
        AgglomerativeKandidat,
        BayesianGMMKandidat,
        BirchKandidat,
        BisectingKMeansKandidat,
        Finalis,
        GMMKandidat,
        GMMTerkendala,
        HDBSCANKandidat,
        hitung_n_params_m3,
        hitung_n_params_m4,
    )
except ImportError:
    from data_preprocessing import FITUR, KOL_IMPUTASI, KOL_LOG, KOMP6, PraprosesSampah, TEST_SIZE
    from feature_engineering import (
        FITUR_ENG_ALL,
        FITUR_ENG_BARU,
        FITUR_M3_TERPILIH,
        FITUR_ORIG_M3,
        KOL_LOG_ENG,
        NMF_N_KOMPONEN_M4,
        PCA_VAR_TARGET_M4,
        REPRESENTASI_M4,
        PraprosesSampahM3,
        RepresentasiM4,
        hitung_vif,
    )
    from feature_selection import (
        CORR_THRESH_C,
        CORR_THRESH_D,
        N_REPEATS_INT_SEL,
        TOP_K_C,
        TOP_K_D,
        VAR_THRESH_MINMAX,
        SelektorFiturUnsupervised,
    )
    from models import (
        BGMM_MAX_ITER_M4,
        BGMM_N_INIT_M4,
        BIRCH_BRANCHING_M4,
        BIRCH_REL_THRESH_M4,
        FINALIS_M5,
        FITUR7,
        FITUR11,
        HDB_ACUAN,
        HDB_METODE,
        HDB_MIN_CLUSTER,
        HDB_MIN_SAMPLES,
        MAX_ITER_BAWAAN,
        MAX_ITER_SENSITIVITAS,
        MODEL_LANJUTAN_M4,
        MODEL_P10,
        N_INIT,
        SEED_MODEL_M2,
        SEED_MODEL_M4,
        TIPE_KOV,
        AgglomerativeKandidat,
        BayesianGMMKandidat,
        BirchKandidat,
        BisectingKMeansKandidat,
        Finalis,
        GMMKandidat,
        GMMTerkendala,
        HDBSCANKandidat,
        hitung_n_params_m3,
        hitung_n_params_m4,
    )


def samakan(acuan, lab, k, pakai=None):
    """Ganti nomor klaster ``lab`` agar paling cocok dengan ``acuan`` (dihitung pada baris ``pakai``)."""
    pakai = slice(None) if pakai is None else pakai
    C = np.zeros((k, k))
    np.add.at(C, (lab[pakai], acuan[pakai]), 1)
    a, b = linear_sum_assignment(-C)
    peta = np.empty(k, dtype=int); peta[a] = b
    return peta[lab]


def pct(x):
    return 100 * float(np.mean(x))


def buat_helper_m2(X_train_s, X_pre, meta, fold_id, out_dir, fig_dir):
    """Bangun konteks dan helper Milestone 2 (Bagian 0.6 dan 0.7) yang terikat ke data dan folder lokal."""
    OUT_DIR = Path(out_dir); OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR = Path(fig_dir); FIG_DIR.mkdir(parents=True, exist_ok=True)

    def evaluasi_kandidat_m2(buat_model):
        return evaluasi_kandidat(buat_model, X_train_s)

    def cv_kandidat_m2(buat_model):
        return cv_kandidat(buat_model, X_pre, meta, fold_id)

    def cv_1nn_m2(kelas, kw):
        return cv_1nn(kelas, kw, X_pre, meta, fold_id)

    def cetak_per_fold_m2(daftar, simpan=None):
        semua = []
        for lab, kol in METRIK_TABEL:
            t = tabel_per_fold(daftar, kol)
            print(f"\n=== {lab}: skor per fold ===")
            print(t.to_string())
            semua.append(t.reset_index().assign(Metrik=lab))
        if simpan:
            pd.concat(semua).to_csv(simpan, index=False)

    def stabilitas_model_m2(kelas, kw):
        ref = kelas(**kw).fit(X_train_s)
        lab_ref = np.asarray(ref.labels_)
        ari_seed_ = []
        if kelas in SEED_MODEL_M2:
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

    LOG = {}
    DEVIASI = []
    PELATIHAN_TAMBAHAN = []
    CACHE = {}
    CACHE_NN = {}
    CACHE_STAB = {}

    def catat(id_, eksperimen, konfigurasi, hasil, bagian, catatan=""):
        LOG[id_] = {"ID": id_, "Eksperimen": eksperimen, "Konfigurasi utama": konfigurasi,
                    "Hasil utama": hasil, "Bagian notebook": bagian, "Status": "Selesai", "Catatan": catatan}
        print(f"[{id_}] dicatat ke log: {hasil}")

    def _buat_ref(keluarga, k):
        if keluarga == "K-Means":
            return KMeansKontrol, {"k": k}
        if keluarga == "GMM full":
            return GMMTerkendala, {"k": k, "covariance_type": "full"}
        if keluarga == "Ward":
            return AgglomerativeKandidat, {"k": k}
        raise KeyError(keluarga)

    def cv_ref(keluarga, k):
        if (keluarga, k) not in CACHE:
            kelas, kw = _buat_ref(keluarga, k)
            CACHE[(keluarga, k)] = cv_kandidat_m2(lambda: kelas(**kw))
            PELATIHAN_TAMBAHAN.append(f"{keluarga} k={k}: {N_FOLD} pelatihan CV (pembanding pada k yang sama)")
            print(f"  (pelatihan tambahan dicatat: {keluarga}, k = {k})")
        return CACHE[(keluarga, k)]

    def nn_ref(keluarga, k):
        if (keluarga, k) not in CACHE_NN:
            kelas, kw = _buat_ref(keluarga, k)
            CACHE_NN[(keluarga, k)] = cv_1nn_m2(kelas, kw)
        return CACHE_NN[(keluarga, k)]

    def simpan_gambar(nama):
        plt.savefig(FIG_DIR / f"m2_{nama}.png", dpi=150, bbox_inches="tight")

    return {
        "OUT_DIR": OUT_DIR, "FIG_DIR": FIG_DIR,
        "evaluasi_kandidat": evaluasi_kandidat_m2, "cv_kandidat": cv_kandidat_m2,
        "cv_1nn": cv_1nn_m2, "cetak_per_fold": cetak_per_fold_m2,
        "stabilitas_model": stabilitas_model_m2, "SEED_MODEL": SEED_MODEL_M2,
        "LOG": LOG, "DEVIASI": DEVIASI, "PELATIHAN_TAMBAHAN": PELATIHAN_TAMBAHAN,
        "CACHE": CACHE, "CACHE_NN": CACHE_NN, "CACHE_STAB": CACHE_STAB,
        "catat": catat, "cv_ref": cv_ref, "nn_ref": nn_ref, "simpan_gambar": simpan_gambar,
    }


def kemas_arsip_m2(out_dir: PathLike, fig_dir: PathLike) -> Path:
    """Kemas seluruh keluaran Milestone 2 (tabel dan gambar) ke berkas ZIP lokal."""
    out_dir = Path(out_dir); fig_dir = Path(fig_dir)
    zip_path = out_dir / "hasil_output_m2.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder in (out_dir, fig_dir):
            if folder.exists():
                for p in sorted(folder.rglob("*")):
                    if p.is_file() and p != zip_path:
                        zf.write(p, f"{folder.name}/{p.relative_to(folder).as_posix()}")
    print(f"Arsip Milestone 2 berhasil dibuat: {zip_path}")
    return zip_path



def m2_reproduksi_baseline(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 8.1 (sel 1): reproduksi baseline K-Means k=3."""
    OUT_DIR = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR"] = OUT_DIR
    CACHE = ctx["CACHE"]
    CACHE_STAB = ctx["CACHE_STAB"]
    cv_kandidat = ctx["cv_kandidat"]
    evaluasi_kandidat = ctx["evaluasi_kandidat"]
    ref_base = ctx["ref_base"]
    ref_kand = ctx["ref_kand"]
    ref_kand_pf = ctx["ref_kand_pf"]
    stabilitas_model = ctx["stabilitas_model"]
    TABEL_REPRO = []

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

    KOL_ANGKA = ["silhouette", "% sampel silhouette < 0", "davies_bouldin", "rasio antar/dalam (B/W)", "SSE per sampel"]
    LABEL_PF = {"silhouette": "Silhouette ↑", "% sampel silhouette < 0": "% silhouette < 0 ↓", "davies_bouldin": "Davies-Bouldin ↓",
                "rasio antar/dalam (B/W)": "Rasio B/W ↑", "SSE per sampel": "SSE per sampel ↓ (*)"}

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

    # ---------- Baseline: K-Means k = 3 ----------
    print("Menjalankan baseline K-Means (k = 3) ...")
    model_k, lab_k_tr, mk_tr = evaluasi_kandidat(KMeansKontrol)
    cv_k = cv_kandidat(KMeansKontrol)
    CACHE[("K-Means", 3)] = cv_k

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

    print("Menjalankan stabilitas baseline (20 seed dan 20 subsampel 80%) ...")
    _, a_seed_b, a_sub_b, a_kecil_b = stabilitas_model(KMeansKontrol, {})
    CACHE_STAB["Baseline: K-Means (k=3)"] = (a_seed_b, a_sub_b, a_kecil_b)
    bandingkan(kel, "ARI seed rata-rata", np.mean(a_seed_b), ref_base["ARI_seed_rata2"])
    bandingkan(kel, "ARI subsampel 80% rata-rata", np.mean(a_sub_b), ref_base["ARI_subsampel_rata2"])
    print(f"Baseline selesai: silhouette CV {cv_k['silhouette'].mean():.3f} ± {cv_k['silhouette'].std(ddof=1):.3f}")
    if "KOL_ANGKA" in locals(): ctx["KOL_ANGKA"] = KOL_ANGKA
    if "LABEL_PF" in locals(): ctx["LABEL_PF"] = LABEL_PF
    if "TABEL_REPRO" in locals(): ctx["TABEL_REPRO"] = TABEL_REPRO
    if "a_kecil_b" in locals(): ctx["a_kecil_b"] = a_kecil_b
    if "a_seed_b" in locals(): ctx["a_seed_b"] = a_seed_b
    if "a_sub_b" in locals(): ctx["a_sub_b"] = a_sub_b
    if "bandingkan" in locals(): ctx["bandingkan"] = bandingkan
    if "bandingkan_cv" in locals(): ctx["bandingkan_cv"] = bandingkan_cv
    if "bandingkan_perfold" in locals(): ctx["bandingkan_perfold"] = bandingkan_perfold
    if "cv_k" in locals(): ctx["cv_k"] = cv_k
    if "kel" in locals(): ctx["kel"] = kel
    if "lab_k_tr" in locals(): ctx["lab_k_tr"] = lab_k_tr
    if "mk_tr" in locals(): ctx["mk_tr"] = mk_tr
    if "model_k" in locals(): ctx["model_k"] = model_k
    return ctx


def m2_reproduksi_kandidat(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 8.1 (sel 2): reproduksi kandidat M1 & pembanding k=2."""
    OUT_DIR = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR"] = OUT_DIR
    CACHE = ctx["CACHE"]
    bandingkan = ctx["bandingkan"]
    bandingkan_cv = ctx["bandingkan_cv"]
    bandingkan_perfold = ctx["bandingkan_perfold"]
    cv_kandidat = ctx["cv_kandidat"]
    ref_kand = ctx["ref_kand"]
    ref_kand_pf = ctx["ref_kand_pf"]
    ref_kand_tampil = ctx["ref_kand_tampil"]
    ref_sap = ctx["ref_sap"]
    ref_sap_pf = ctx["ref_sap_pf"]
    print("Menjalankan kandidat Milestone 1 pada k = 3 dan pembanding pada k = 2 ...")
    cv_g3 = cv_kandidat(GMMKandidat)                                  # Kandidat 1 (k = 3)
    cv_w3 = cv_kandidat(AgglomerativeKandidat)                        # Kandidat 2 (k = 3)
    cv_d0 = cv_kandidat(DBSCANKandidat)                               # Kandidat 3 (konfigurasi awal)
    cv_k2 = cv_kandidat(lambda: KMeansKontrol(k=2))
    cv_g2 = cv_kandidat(lambda: GMMKandidat(k=2))
    cv_w2 = cv_kandidat(lambda: AgglomerativeKandidat(k=2))
    CACHE[("Ward", 3)], CACHE[("K-Means", 2)], CACHE[("Ward", 2)] = cv_w3, cv_k2, cv_w2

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
    if "cv" in locals(): ctx["cv"] = cv
    if "cv_d0" in locals(): ctx["cv_d0"] = cv_d0
    if "cv_g2" in locals(): ctx["cv_g2"] = cv_g2
    if "cv_g3" in locals(): ctx["cv_g3"] = cv_g3
    if "cv_k2" in locals(): ctx["cv_k2"] = cv_k2
    if "cv_w2" in locals(): ctx["cv_w2"] = cv_w2
    if "cv_w3" in locals(): ctx["cv_w3"] = cv_w3
    if "kel" in locals(): ctx["kel"] = kel
    if "nama" in locals(): ctx["nama"] = nama
    return ctx


def m2_gerbang_reproduksi(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 8.1 (sel 3): konvergensi EM & gerbang reproduksi EXP-10."""
    OUT_DIR = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR"] = OUT_DIR
    TABEL_REPRO = ctx["TABEL_REPRO"]
    X_pre = ctx["X_pre"]
    catat = ctx["catat"]
    cv_g3 = ctx["cv_g3"]
    cv_k = ctx["cv_k"]
    fold_id = ctx["fold_id"]
    fold_sama = ctx["fold_sama"]
    meta = ctx["meta"]
    split_sama = ctx["split_sama"]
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

    konv_full3 = konvergensi_per_fold(GMMKandidat)
    print("Konvergensi EM, GMM full k = 3 (Kandidat 1 Milestone 1), per fold:")
    print(konv_full3.to_string())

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
    catat("EXP-10", "Pemeriksaan reproduksi",
          "Baseline, GMM full k=3, Ward k=3, DBSCAN awal, dan K-Means/GMM full/Ward k=2 lewat fungsi UTS; split dan fold beku dari run_ML.zip",
          f"{n_tot} pemeriksaan lulus ({n_id} identik, {n_bl} sama pada pembulatan laporan, {n_bd} beda); "
          f"silhouette CV baseline {cv_k['silhouette'].mean():.3f}, GMM full k=3 {cv_g3['silhouette'].mean():.3f}; "
          f"split dibuat ulang sama dengan berkas beku: {'ya' if split_sama else 'tidak'}, fold: {'ya' if fold_sama else 'tidak'}; "
          f"GMM full k=3 konvergen (converged_) pada {int(konv_full3['converged_'].sum())}/{N_FOLD} fold, "
          f"{int(konv_full3['mencapai batas max_iter'].sum())}/{N_FOLD} fold mencapai max_iter",
          "8.1", catatan=f"scikit-learn {sklearn.__version__}")
    if "konv_full3" in locals(): ctx["konv_full3"] = konv_full3
    if "konvergensi_per_fold" in locals(): ctx["konvergensi_per_fold"] = konvergensi_per_fold
    if "n_bd" in locals(): ctx["n_bd"] = n_bd
    if "n_bl" in locals(): ctx["n_bl"] = n_bl
    if "n_id" in locals(): ctx["n_id"] = n_id
    if "n_tot" in locals(): ctx["n_tot"] = n_tot
    if "ringkas_repro" in locals(): ctx["ringkas_repro"] = ringkas_repro
    if "s" in locals(): ctx["s"] = s
    if "tabel_repro" in locals(): ctx["tabel_repro"] = tabel_repro
    return ctx


def m2_verifikasi_gmm_terkendala(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 8.2: verifikasi GMMTerkendala(full) = GMMKandidat M1."""
    OUT_DIR = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR"] = OUT_DIR
    CACHE = ctx["CACHE"]
    cv_g2 = ctx["cv_g2"]
    cv_g3 = ctx["cv_g3"]
    cv_kandidat = ctx["cv_kandidat"]
    # Pemeriksaan: tipe 'full' pada kelas baru = GMMKandidat Milestone 1 (k = 3 dan k = 2)
    for k_, cv_m1 in [(3, cv_g3), (2, cv_g2)]:
        cv_baru = cv_kandidat(lambda k_=k_: GMMTerkendala(k=k_, covariance_type="full"))
        for kol in ["silhouette", "% sampel silhouette < 0", "davies_bouldin", "rasio antar/dalam (B/W)",
                    "BIC (latih, per sampel)", "log-likelihood validasi (per sampel)"]:
            assert np.allclose(cv_baru[kol].values, cv_m1[kol].values, rtol=1e-6, atol=1e-9), f"GMMTerkendala(full, k={k_}) berbeda dari GMMKandidat pada '{kol}'"
        CACHE[("GMM full", k_)] = cv_baru
    print("OK: GMMTerkendala(covariance_type='full') mereproduksi GMMKandidat Milestone 1 pada k = 3 dan k = 2 (semua metrik, per fold).")

    # Parameter yang dipakai (dicatat untuk m2_konfigurasi.json)
    PARAM_GMM = {t: {kk: vv for kk, vv in GaussianMixture(n_components=3, covariance_type=t, n_init=N_INIT, max_iter=MAX_ITER_BAWAAN,
                                                           random_state=SEED).get_params().items()
                     if kk in ("n_components", "covariance_type", "n_init", "max_iter", "tol", "reg_covar", "init_params", "random_state")}
                 for t in ["full"] + TIPE_KOV}
    print(pd.DataFrame(PARAM_GMM).T.to_string())
    if "PARAM_GMM" in locals(): ctx["PARAM_GMM"] = PARAM_GMM
    if "cv_baru" in locals(): ctx["cv_baru"] = cv_baru
    if "cv_m1" in locals(): ctx["cv_m1"] = cv_m1
    if "k_" in locals(): ctx["k_"] = k_
    if "kol" in locals(): ctx["kol"] = kol
    return ctx


def m2_uji_antarmuka_kandidat(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 8.3: uji antarmuka GMMTerkendala & HDBSCANKandidat (EXP-11)."""
    OUT_DIR = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR"] = OUT_DIR
    X_pre = ctx["X_pre"]
    catat = ctx["catat"]
    fold_id = ctx["fold_id"]
    meta = ctx["meta"]
    PARAM_HDB = {kk: vv for kk, vv in HDBSCAN(min_cluster_size=HDB_ACUAN["min_cluster_size"], min_samples=HDB_ACUAN["min_samples"],
                                              cluster_selection_method="eom", metric="euclidean",
                                              cluster_selection_epsilon=0.0, allow_single_cluster=False).get_params().items()}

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

    uji = [uji_antarmuka(lambda t=t: GMMTerkendala(k=3, covariance_type=t), f"GMM {t} (k=3)") for t in TIPE_KOV]
    uji.append(uji_antarmuka(lambda: HDBSCANKandidat(**HDB_ACUAN), "HDBSCAN (konfigurasi acuan)"))
    print("Uji antarmuka pada fold 1:")
    print(pd.DataFrame(uji).set_index("model").to_string())

    catat("EXP-11", "Implementasi kandidat tambahan",
          "Kelas GMMTerkendala (tied, diag, spherical; full sebagai pembanding) dan HDBSCANKandidat; uji antarmuka pada fold 1",
          "Antarmuka fit/labels_/predict/predict_proba/ekstra lulus; GMMTerkendala(full) identik dengan GMMKandidat M1 pada k=3 dan k=2 (semua metrik, per fold)",
          "8.2–8.3")
    if "PARAM_HDB" in locals(): ctx["PARAM_HDB"] = PARAM_HDB
    if "uji" in locals(): ctx["uji"] = uji
    if "uji_antarmuka" in locals(): ctx["uji_antarmuka"] = uji_antarmuka
    return ctx


def m2_evaluasi_kandidat4_k3(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 9.1 (sel 1): Kandidat 4 pada k=3 & tabel per fold."""
    OUT_DIR = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR"] = OUT_DIR
    CACHE = ctx["CACHE"]
    cetak_per_fold = ctx["cetak_per_fold"]
    cv_d0 = ctx["cv_d0"]
    cv_k = ctx["cv_k"]
    cv_kandidat = ctx["cv_kandidat"]
    cv_w3 = ctx["cv_w3"]
    NAMA_BASE = "Baseline: K-Means (k=3)"
    NAMA_G1 = "Kandidat 1: GMM"
    NAMA_W2 = "Kandidat 2: Agglomerative (Ward)"
    NAMA_D3 = "Kandidat 3: DBSCAN"
    NAMA_4 = {"tied": "Kandidat 4a: GMM tied", "diag": "Kandidat 4b: GMM diag", "spherical": "Kandidat 4c: GMM spherical"}

    print("Melatih Kandidat 4 pada k = 3 (3 tipe x 5 fold) ...")
    CV_K3_TIPE = {t: cv_kandidat(lambda t=t: GMMTerkendala(k=3, covariance_type=t)) for t in TIPE_KOV}

    CV_K3 = {NAMA_BASE: cv_k, NAMA_G1: CACHE[("GMM full", 3)], NAMA_W2: cv_w3, NAMA_D3: cv_d0}
    CV_K3.update({f"{NAMA_4[t]} (k=3)": CV_K3_TIPE[t] for t in TIPE_KOV})

    tabel_k3_gmm = tabel_cv(CV_K3)
    print("\nKandidat 4 vs baseline dan kandidat Milestone 1 pada k = 3 (5-fold CV, validation set; (*) SSE hanya ditampilkan):\n")
    print(tabel_k3_gmm.T.to_string())

    cetak_per_fold(CV_K3, simpan=OUT_DIR / "m2_k3_perfold.csv")
    for lab, kol in [("Silhouette ↑", "silhouette"), ("Davies-Bouldin ↓", "davies_bouldin"), ("% silhouette < 0 ↓", "% sampel silhouette < 0")]:
        print(f"\n=== Selisih {lab} per fold terhadap baseline (kandidat - baseline) ===")
        print(selisih_berpasangan({k: v for k, v in CV_K3.items() if k != NAMA_D3}, kol).to_string())
    tabel_k3_gmm.to_csv(OUT_DIR / "m2_k3_perbandingan.csv")
    if "CV_K3" in locals(): ctx["CV_K3"] = CV_K3
    if "CV_K3_TIPE" in locals(): ctx["CV_K3_TIPE"] = CV_K3_TIPE
    if "NAMA_4" in locals(): ctx["NAMA_4"] = NAMA_4
    if "NAMA_BASE" in locals(): ctx["NAMA_BASE"] = NAMA_BASE
    if "NAMA_D3" in locals(): ctx["NAMA_D3"] = NAMA_D3
    if "NAMA_G1" in locals(): ctx["NAMA_G1"] = NAMA_G1
    if "NAMA_W2" in locals(): ctx["NAMA_W2"] = NAMA_W2
    if "kol" in locals(): ctx["kol"] = kol
    if "lab" in locals(): ctx["lab"] = lab
    if "tabel_k3_gmm" in locals(): ctx["tabel_k3_gmm"] = tabel_k3_gmm
    return ctx


def m2_ekstra_dan_uji_h1(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 9.1 (sel 2): ukuran khusus GMM & uji H1 (EXP-12)."""
    OUT_DIR = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR"] = OUT_DIR
    CV_K3 = ctx["CV_K3"]
    CV_K3_TIPE = ctx["CV_K3_TIPE"]
    NAMA_4 = ctx["NAMA_4"]
    NAMA_G1 = ctx["NAMA_G1"]
    catat = ctx["catat"]
    cv_k = ctx["cv_k"]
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

    gmm_k3 = {NAMA_G1 + " (full, k=3)": CV_K3[NAMA_G1], **{f"{NAMA_4[t]} (k=3)": CV_K3_TIPE[t] for t in TIPE_KOV}}
    print("Ukuran khusus GMM pada k = 3 (fold validasi, rata-rata antar-fold):\n")
    print(tabel_ekstra_gmm(gmm_k3).to_string())

    # ---------------- Uji H1 (Tabel 2.4): % sampel silhouette < 0 lebih rendah daripada GMM full pada k yang sama, searah di 5 dari 5 fold ----------------
    def uji_H1(cv_var, cv_full):
        d = cv_var["% sampel silhouette < 0"].values - cv_full["% sampel silhouette < 0"].values
        return {"% sil < 0 varian": cv_var["% sampel silhouette < 0"].mean(), "% sil < 0 GMM full": cv_full["% sampel silhouette < 0"].mean(),
                "selisih rata-rata": d.mean(), "fold dengan nilai lebih rendah": f"{int((d < 0).sum())}/{N_FOLD}",
                "H1 pada k ini": "dikuatkan" if (d < 0).all() else "tidak dikuatkan"}

    H1_K3 = pd.DataFrame({t: uji_H1(CV_K3_TIPE[t], CV_K3[NAMA_G1]) for t in TIPE_KOV}).T
    print("\nUji H1 pada k = 3 (acuan: GMM full, % sampel silhouette < 0 = "
          f"{CV_K3[NAMA_G1]['% sampel silhouette < 0'].mean():.1f} ± {CV_K3[NAMA_G1]['% sampel silhouette < 0'].std(ddof=1):.1f}):")
    print(H1_K3.to_string())

    n_h1 = int((H1_K3["H1 pada k ini"] == "dikuatkan").sum())
    H1_VERDIK = "dikuatkan" if n_h1 == len(TIPE_KOV) else ("dikuatkan sebagian" if n_h1 > 0 else "ditolak")
    print(f"\nVerdik H1 (k = 3): {H1_VERDIK} ({n_h1} dari {len(TIPE_KOV)} varian terkendala memenuhi aturan).")

    HIPOTESIS = {"H1": {"verdik": H1_VERDIK, "bukti": "pada k=3: " + "; ".join(
        f"{t} {H1_K3.loc[t, '% sil < 0 varian']:.1f}% vs full {H1_K3.loc[t, '% sil < 0 GMM full']:.1f}% ({H1_K3.loc[t, 'fold dengan nilai lebih rendah']} fold lebih rendah)" for t in TIPE_KOV)}}

    catat("EXP-12", "Kandidat 4 pada k = 3", "GMM tied, diag, spherical; n_init=10; seed 42; k=3",
          "silhouette CV: " + ", ".join(f"{t} {CV_K3_TIPE[t]['silhouette'].mean():.3f}" for t in TIPE_KOV) +
          f" (baseline {cv_k['silhouette'].mean():.3f}, GMM full {CV_K3[NAMA_G1]['silhouette'].mean():.3f}); "
          "% sil<0: " + ", ".join(f"{t} {CV_K3_TIPE[t]['% sampel silhouette < 0'].mean():.1f}" for t in TIPE_KOV) +
          f" (full {CV_K3[NAMA_G1]['% sampel silhouette < 0'].mean():.1f}); H1 pada k=3: {H1_VERDIK}",
          "9.1")
    if "H1_K3" in locals(): ctx["H1_K3"] = H1_K3
    if "H1_VERDIK" in locals(): ctx["H1_VERDIK"] = H1_VERDIK
    if "HIPOTESIS" in locals(): ctx["HIPOTESIS"] = HIPOTESIS
    if "gmm_k3" in locals(): ctx["gmm_k3"] = gmm_k3
    if "n_h1" in locals(): ctx["n_h1"] = n_h1
    if "tabel_ekstra_gmm" in locals(): ctx["tabel_ekstra_gmm"] = tabel_ekstra_gmm
    if "uji_H1" in locals(): ctx["uji_H1"] = uji_H1
    return ctx


def m2_sapuan_gmm_terkendala(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 9.2 (sel 1): sapuan k=2..8 GMM terkendala & konvergensi EM."""
    OUT_DIR = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR"] = OUT_DIR
    CV_K3_TIPE = ctx["CV_K3_TIPE"]
    DEVIASI = ctx["DEVIASI"]
    FULL_SEMUA_K = ctx["FULL_SEMUA_K"]
    cv_kandidat = ctx["cv_kandidat"]
    cv_ref = ctx["cv_ref"]
    print("Menjalankan sapuan GMM terkendala (21 konfigurasi x 5 fold). Ini bagian yang paling lama ...")
    CV_SAP = {}
    for tipe in TIPE_KOV:
        for k in K_RENTANG:
            CV_SAP[(tipe, k)] = cv_kandidat(lambda tipe=tipe, k=k: GMMTerkendala(k=k, covariance_type=tipe))
        print(f"  {tipe}: selesai")

    # Konsistensi: k = 3 pada sapuan identik dengan 9.1
    for tipe in TIPE_KOV:
        for kol in ["silhouette", "% sampel silhouette < 0", "davies_bouldin", "BIC (latih, per sampel)", "log-likelihood validasi (per sampel)"]:
            assert np.allclose(CV_SAP[(tipe, 3)][kol].values, CV_K3_TIPE[tipe][kol].values), f"Sapuan k=3 ({tipe}) berbeda dari 9.1 pada '{kol}'"
    print("OK: hasil sapuan pada k = 3 identik dengan 9.1.\n")

    # GMM full pada k tambahan hanya bila diminta (sesuai Tabel 4.2, selain k = 2 dan 3 yang sudah ada dari 8.2)
    if FULL_SEMUA_K:
        for k in K_RENTANG:
            cv_ref("GMM full", k)

    # Status konvergensi EM
    def tidak_konv(cv, max_iter=MAX_ITER_BAWAAN):
        return (cv["konvergen (EM)"] < 1) | (cv["iterasi EM"] >= max_iter)

    baris = []
    for (tipe, k), cv in CV_SAP.items():
        baris.append({"tipe": tipe, "k": k, "fold tidak konvergen": int(tidak_konv(cv).sum()), "iterasi EM maks": int(cv["iterasi EM"].max())})
    tabel_konv = pd.DataFrame(baris).pivot(index="k", columns="tipe", values="fold tidak konvergen")[TIPE_KOV]
    print("Jumlah fold (dari 5) dengan EM tidak konvergen pada max_iter = 100 (konvergen_ = False atau iterasi mencapai batas):")
    print(tabel_konv.to_string())

    KONFIG_TIDAK_KONV = [key for key, cv in CV_SAP.items() if tidak_konv(cv).any()]
    CV_SENS = {}
    if KONFIG_TIDAK_KONV:
        print(f"\n{len(KONFIG_TIDAK_KONV)} konfigurasi punya fold tidak konvergen. Dilatih ulang dengan max_iter = {MAX_ITER_SENSITIVITAS} (pemeriksaan sensitivitas) ...")
        for (tipe, k) in KONFIG_TIDAK_KONV:
            CV_SENS[(tipe, k)] = cv_kandidat(lambda tipe=tipe, k=k: GMMTerkendala(k=k, covariance_type=tipe, max_iter=MAX_ITER_SENSITIVITAS))
        baris = []
        for (tipe, k) in KONFIG_TIDAK_KONV:
            a, b = CV_SAP[(tipe, k)], CV_SENS[(tipe, k)]
            baris.append({"tipe": tipe, "k": k, "fold tidak konvergen (100)": int(tidak_konv(a).sum()),
                          "fold tidak konvergen (500)": int(tidak_konv(b, MAX_ITER_SENSITIVITAS).sum()),
                          "silhouette (100)": a["silhouette"].mean(), "silhouette (500)": b["silhouette"].mean(),
                          "selisih silhouette": b["silhouette"].mean() - a["silhouette"].mean(),
                          "log-lik. val. (100)": a["log-likelihood validasi (per sampel)"].mean(), "log-lik. val. (500)": b["log-likelihood validasi (per sampel)"].mean()})
        tabel_sens = pd.DataFrame(baris).set_index(["tipe", "k"])
        print(tabel_sens.to_string())
        DEVIASI.append(f"EM tidak konvergen pada max_iter=100 di {len(KONFIG_TIDAK_KONV)} konfigurasi GMM terkendala "
                       f"({', '.join(f'{t} k={k}' for t, k in KONFIG_TIDAK_KONV)}); dilatih ulang dengan max_iter={MAX_ITER_SENSITIVITAS} "
                       "sebagai pemeriksaan sensitivitas. Pemilihan konfigurasi tetap memakai hasil max_iter=100 sesuai rancangan; kedua hasil dilaporkan.")
        tabel_sens.to_csv(OUT_DIR / "m2_gmm_sensitivitas_max_iter.csv")
    else:
        print("\nSemua konfigurasi konvergen pada max_iter = 100 di semua fold: tidak ada deviasi.")
    if "CV_SAP" in locals(): ctx["CV_SAP"] = CV_SAP
    if "CV_SENS" in locals(): ctx["CV_SENS"] = CV_SENS
    if "KONFIG_TIDAK_KONV" in locals(): ctx["KONFIG_TIDAK_KONV"] = KONFIG_TIDAK_KONV
    if "a" in locals(): ctx["a"] = a
    if "b" in locals(): ctx["b"] = b
    if "baris" in locals(): ctx["baris"] = baris
    if "cv" in locals(): ctx["cv"] = cv
    if "k" in locals(): ctx["k"] = k
    if "kol" in locals(): ctx["kol"] = kol
    if "tabel_konv" in locals(): ctx["tabel_konv"] = tabel_konv
    if "tabel_sens" in locals(): ctx["tabel_sens"] = tabel_sens
    if "tidak_konv" in locals(): ctx["tidak_konv"] = tidak_konv
    if "tipe" in locals(): ctx["tipe"] = tipe
    return ctx


def m2_ringkas_sapuan_gmm(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 9.2 (sel 2): ringkasan tabel sapuan GMM terkendala."""
    OUT_DIR = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR"] = OUT_DIR
    CV_SAP = ctx["CV_SAP"]
    tidak_konv = ctx["tidak_konv"]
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

    SAPUAN = {t: ringkas_sapuan_gmm(t) for t in TIPE_KOV}

    def tampil_sapuan(tipe):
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

    semua_sapuan = []
    for tipe in TIPE_KOV:
        print(f"=== GMM {tipe}: sapuan k (rata-rata ± simpangan baku 5-fold CV; validation set) ===")
        print(tampil_sapuan(tipe).to_string())
        print()
        semua_sapuan.append(tampil_sapuan(tipe).reset_index().assign(tipe=tipe))
    pd.concat(semua_sapuan).to_csv(OUT_DIR / "m2_gmm_terkendala_sapuan.csv", index=False)
    pd.concat([SAPUAN[t].assign(tipe=t) for t in TIPE_KOV]).to_csv(OUT_DIR / "m2_gmm_terkendala_sapuan_angka.csv")
    if "SAPUAN" in locals(): ctx["SAPUAN"] = SAPUAN
    if "ringkas_sapuan_gmm" in locals(): ctx["ringkas_sapuan_gmm"] = ringkas_sapuan_gmm
    if "semua_sapuan" in locals(): ctx["semua_sapuan"] = semua_sapuan
    if "tampil_sapuan" in locals(): ctx["tampil_sapuan"] = tampil_sapuan
    if "tipe" in locals(): ctx["tipe"] = tipe
    return ctx


def m2_ukuran_klaster_gmm(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 9.2 (sel 4): ukuran klaster GMM terkendala pada train penuh."""
    OUT_DIR = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR"] = OUT_DIR
    evaluasi_kandidat = ctx["evaluasi_kandidat"]
    baris = []
    for tipe in TIPE_KOV:
        for k in K_RENTANG:
            _, lab, _ = evaluasi_kandidat(lambda tipe=tipe, k=k: GMMTerkendala(k=k, covariance_type=tipe))
            ukuran = lab.value_counts().sort_values(ascending=False)
            baris.append({"Tipe": tipe, "k": k, "Ukuran cluster (train, besar ke kecil)": ", ".join(str(int(v)) for v in ukuran.values),
                          "% cluster terkecil (train)": round(100 * ukuran.min() / ukuran.sum(), 1)})
    tabel_ukuran_gmm = pd.DataFrame(baris).set_index(["Tipe", "k"])
    print(tabel_ukuran_gmm.to_string())
    tabel_ukuran_gmm.to_csv(OUT_DIR / "m2_gmm_terkendala_ukuran_klaster_train.csv")
    if "baris" in locals(): ctx["baris"] = baris
    if "k" in locals(): ctx["k"] = k
    if "lab" in locals(): ctx["lab"] = lab
    if "tabel_ukuran_gmm" in locals(): ctx["tabel_ukuran_gmm"] = tabel_ukuran_gmm
    if "tipe" in locals(): ctx["tipe"] = tipe
    if "ukuran" in locals(): ctx["ukuran"] = ukuran
    return ctx


def m2_uji_h2(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 9.2 (sel 5): uji H2 log-likelihood validasi (EXP-13)."""
    OUT_DIR = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR"] = OUT_DIR
    CACHE = ctx["CACHE"]
    CV_SAP = ctx["CV_SAP"]
    HIPOTESIS = ctx["HIPOTESIS"]
    KONFIG_TIDAK_KONV = ctx["KONFIG_TIDAK_KONV"]
    SAPUAN = ctx["SAPUAN"]
    catat = ctx["catat"]
    tidak_konv = ctx["tidak_konv"]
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

    tabel_h2 = tabel_H2()
    print("Log-likelihood validasi per sampel (fold validasi) menurut tipe kovarians, pada k yang tersedia:")
    print(tabel_h2.to_string())
    H2_VERDIK = tabel_h2.loc[3, "H2 pada k ini"]
    print(f"\nVerdik H2 (k = 3): {H2_VERDIK}. Pada k lain yang tersedia: " +
          ", ".join(f"k={k}: {v}" for k, v in tabel_h2["H2 pada k ini"].items() if k != 3))
    HIPOTESIS["H2"] = {"verdik": H2_VERDIK, "bukti": "log-likelihood validasi/n pada k=3: " + ", ".join(
        f"{t} {tabel_h2.loc[3, f'log-lik. {t}']:.3f}" for t in ["full", "tied", "diag", "spherical"])}

    n_ok = sum(1 for tipe in TIPE_KOV for k in K_RENTANG if not tidak_konv(CV_SAP[(tipe, k)]).any())
    catat("EXP-13", "Sapuan k GMM terkendala", "tied, diag, spherical x k=2..8 (21 konfigurasi, 105 pelatihan CV); max_iter=100",
          f"k=3 identik dengan 9.1; {n_ok}/21 konfigurasi konvergen di semua fold; silhouette CV tertinggi: " +
          ", ".join(f"{t} {SAPUAN[t]['sil_rata2'].max():.3f} (k={int(SAPUAN[t]['sil_rata2'].idxmax())})" for t in TIPE_KOV) +
          f"; H2 pada k=3: {H2_VERDIK}",
          "9.2", catatan=(f"{len(KONFIG_TIDAK_KONV)} konfigurasi diuji ulang dengan max_iter={MAX_ITER_SENSITIVITAS} (deviasi dicatat)" if KONFIG_TIDAK_KONV else ""))
    if "H2_VERDIK" in locals(): ctx["H2_VERDIK"] = H2_VERDIK
    if "n_ok" in locals(): ctx["n_ok"] = n_ok
    if "tabel_H2" in locals(): ctx["tabel_H2"] = tabel_H2
    if "tabel_h2" in locals(): ctx["tabel_h2"] = tabel_h2
    if "uji_H2_pada_k" in locals(): ctx["uji_H2_pada_k"] = uji_H2_pada_k
    return ctx


def m2_hdbscan_acuan(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 9.3 (sel 1): HDBSCAN konfigurasi acuan (T1)."""
    OUT_DIR = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR"] = OUT_DIR
    cv_kandidat = ctx["cv_kandidat"]
    evaluasi_kandidat = ctx["evaluasi_kandidat"]
    print("Menjalankan HDBSCAN konfigurasi acuan (T1) ...")
    cv_hdb_ref = cv_kandidat(lambda: HDBSCANKandidat(**HDB_ACUAN))
    model_hdb_ref, lab_hdb_ref, m_hdb_ref_tr = evaluasi_kandidat(lambda: HDBSCANKandidat(**HDB_ACUAN))

    print("Konfigurasi acuan:", HDB_ACUAN)
    print("\nPer fold validasi:")
    print(cv_hdb_ref[["n_latih", "n_validasi", "n_cluster", "% noise", "% cluster terkecil", "silhouette",
                      "silhouette (noise = kelompok sendiri)"]].round(3).to_string())
    ut = pd.Series(lab_hdb_ref).value_counts().sort_index()
    print("\nData latih penuh (N = 3.450): ukuran klaster (label -1 = noise):")
    print(ut.to_string())
    if "cv_hdb_ref" in locals(): ctx["cv_hdb_ref"] = cv_hdb_ref
    if "lab_hdb_ref" in locals(): ctx["lab_hdb_ref"] = lab_hdb_ref
    if "m_hdb_ref_tr" in locals(): ctx["m_hdb_ref_tr"] = m_hdb_ref_tr
    if "model_hdb_ref" in locals(): ctx["model_hdb_ref"] = model_hdb_ref
    if "ut" in locals(): ctx["ut"] = ut
    return ctx


def m2_hdbscan_grid(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 9.3 (sel 2): grid 18 konfigurasi HDBSCAN (T2)."""
    OUT_DIR = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR"] = OUT_DIR
    X_train_s = ctx["X_train_s"]
    cv_hdb_ref = ctx["cv_hdb_ref"]
    cv_kandidat = ctx["cv_kandidat"]
    print("Menjalankan grid HDBSCAN (18 konfigurasi x 5 fold) ...")
    CV_HDB, UKURAN_HDB = {}, {}
    for mcs in HDB_MIN_CLUSTER:
        for ms in HDB_MIN_SAMPLES:
            for metode in HDB_METODE:
                kunci = (mcs, ms, metode)
                CV_HDB[kunci] = cv_kandidat(lambda mcs=mcs, ms=ms, metode=metode: HDBSCANKandidat(mcs, ms, metode))
                lab_ = HDBSCANKandidat(mcs, ms, metode).fit(X_train_s).labels_
                cnt = pd.Series(lab_[lab_ != -1]).value_counts().sort_values(ascending=False)
                UKURAN_HDB[kunci] = (f"{', '.join(str(int(v)) for v in cnt.values) if len(cnt) else '-'} | noise {int((lab_ == -1).sum())}")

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
    if "CV_HDB" in locals(): ctx["CV_HDB"] = CV_HDB
    if "LAYAK_HDB" in locals(): ctx["LAYAK_HDB"] = LAYAK_HDB
    if "UKURAN_HDB" in locals(): ctx["UKURAN_HDB"] = UKURAN_HDB
    if "baris" in locals(): ctx["baris"] = baris
    if "cnt" in locals(): ctx["cnt"] = cnt
    if "cv" in locals(): ctx["cv"] = cv
    if "kol" in locals(): ctx["kol"] = kol
    if "kunci" in locals(): ctx["kunci"] = kunci
    if "kunci_ref" in locals(): ctx["kunci_ref"] = kunci_ref
    if "lab_" in locals(): ctx["lab_"] = lab_
    if "mcs" in locals(): ctx["mcs"] = mcs
    if "metode" in locals(): ctx["metode"] = metode
    if "ms" in locals(): ctx["ms"] = ms
    if "n_multi_hdb" in locals(): ctx["n_multi_hdb"] = n_multi_hdb
    if "tabel_hdb" in locals(): ctx["tabel_hdb"] = tabel_hdb
    return ctx


def m2_dbscan_pembanding_dan_h3(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 9.3 (sel 4): pembanding grid DBSCAN & uji H3 (EXP-14)."""
    OUT_DIR = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR"] = OUT_DIR
    CV_HDB = ctx["CV_HDB"]
    LAYAK_HDB = ctx["LAYAK_HDB"]
    catat = ctx["catat"]
    cv_hdb_ref = ctx["cv_hdb_ref"]
    cv_kandidat = ctx["cv_kandidat"]
    n_multi_hdb = ctx["n_multi_hdb"]
    print("Menjalankan ulang grid DBSCAN Milestone 1 (16 konfigurasi x 5 fold) ...")
    CV_DB = {}
    for ms in MIN_SAMPLES_GRID:
        for q in EPS_PERSENTIL:
            CV_DB[(ms, q)] = cv_kandidat(lambda ms=ms, q=q: DBSCANKandidat(eps_pct=q, min_samples=ms))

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

    catat("EXP-14", "Kandidat 5: HDBSCAN", "konfigurasi acuan (mcs=140, ms=22, eom) lalu grid 18 konfigurasi (mcs 70/140/280 x ms 11/22/44 x eom/leaf); 90 pelatihan CV",
          f"acuan: {rentang_int(cv_hdb_ref['n_cluster'])} cluster/fold, noise {cv_hdb_ref['% noise'].mean():.1f}%; grid: {len(LAYAK_HDB)}/18 memenuhi syarat, "
          f"{n_multi_hdb}/18 punya >= 2 cluster di tiap fold; DBSCAN M1 diulang: {n_layak_db}/16 memenuhi syarat",
          "9.3")
    if "CV_DB" in locals(): ctx["CV_DB"] = CV_DB
    if "baris" in locals(): ctx["baris"] = baris
    if "cocok_m1" in locals(): ctx["cocok_m1"] = cocok_m1
    if "cv" in locals(): ctx["cv"] = cv
    if "ms" in locals(): ctx["ms"] = ms
    if "n_layak_db" in locals(): ctx["n_layak_db"] = n_layak_db
    if "n_multi_db" in locals(): ctx["n_multi_db"] = n_multi_db
    if "q" in locals(): ctx["q"] = q
    if "sbs" in locals(): ctx["sbs"] = sbs
    if "tabel_db" in locals(): ctx["tabel_db"] = tabel_db
    return ctx


def m2_pemilihan_konfigurasi(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 9.4: pemilihan konfigurasi aturan tetap (EXP-15)."""
    OUT_DIR = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR"] = OUT_DIR
    CV_SAP = ctx["CV_SAP"]
    CV_SENS = ctx["CV_SENS"]
    DEVIASI = ctx["DEVIASI"]
    HIPOTESIS = ctx["HIPOTESIS"]
    KONFIG_TIDAK_KONV = ctx["KONFIG_TIDAK_KONV"]
    LAYAK_HDB = ctx["LAYAK_HDB"]
    NAMA_4 = ctx["NAMA_4"]
    SAPUAN = ctx["SAPUAN"]
    catat = ctx["catat"]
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

    PILIHAN = {tipe: ringkas_pilihan(SAPUAN[tipe]) for tipe in TIPE_KOV}
    print("Ringkasan pemilihan k per tipe (kolom pertama = hasil aturan yang dipakai; kolom lain = pemeriksa silang):")
    print(pd.DataFrame(PILIHAN).T.to_string())
    pd.DataFrame(PILIHAN).T.to_csv(OUT_DIR / "m2_gmm_terkendala_pilihan_k.csv")

    # Bila EM tidak konvergen pada max_iter = 100, apakah pilihan k berubah bila hasil max_iter = 500 dipakai? (hanya dilaporkan)
    if KONFIG_TIDAK_KONV:
        for tipe in TIPE_KOV:
            t2 = SAPUAN[tipe].copy()
            for (tp, k) in KONFIG_TIDAK_KONV:
                if tp == tipe:
                    cv = CV_SENS[(tp, k)]
                    t2.loc[k, ["sil_rata2", "sil_std", "pct_terkecil"]] = [cv["silhouette"].mean(), cv["silhouette"].std(ddof=1), cv["% cluster terkecil"].mean()]
            k_baru, k_lama = pilih_k_aturan(t2), PILIHAN[tipe]["k terpilih (aturan utama)"] if PILIHAN[tipe] else None
            print(f"  {tipe}: k terpilih dengan max_iter=100 -> {k_lama}; bila hasil max_iter={MAX_ITER_SENSITIVITAS} dipakai -> {k_baru} "
                  f"({'tidak berubah' if k_baru == k_lama else 'BERUBAH, dilaporkan sebagai deviasi'})")
            if k_baru != k_lama:
                DEVIASI.append(f"GMM {tipe}: pemilihan k akan berubah ({k_lama} -> {k_baru}) bila hasil max_iter={MAX_ITER_SENSITIVITAS} dipakai; pilihan resmi tetap max_iter=100.")

    # ---------------- Konfigurasi terpilih ----------------
    KONFIG_M2, CV_M2 = {}, {}
    for tipe in TIPE_KOV:
        if PILIHAN[tipe] is None:
            print(f"GMM {tipe}: tidak ada k yang memenuhi syarat ukuran minimum.")
            continue
        k = PILIHAN[tipe]["k terpilih (aturan utama)"]
        nama = f"{NAMA_4[tipe]} (k={k})"
        KONFIG_M2[nama] = (GMMTerkendala, {"k": k, "covariance_type": tipe})
        CV_M2[nama] = CV_SAP[(tipe, k)]

    HDB_TERPILIH = None
    if LAYAK_HDB:
        key_h = max(LAYAK_HDB, key=lambda key: LAYAK_HDB[key]["silhouette (noise = kelompok sendiri)"].mean())
        sil_h = LAYAK_HDB[key_h]["silhouette (noise = kelompok sendiri)"].mean()
        nama_h = f"Kandidat 5: HDBSCAN (mcs={key_h[0]}, ms={key_h[1]}, {key_h[2]})"
        KONFIG_M2[nama_h] = (HDBSCANKandidat, {"min_cluster_size": key_h[0], "min_samples": key_h[1], "metode": key_h[2]})
        CV_M2[nama_h] = LAYAK_HDB[key_h]
        HDB_TERPILIH = nama_h
        H3_VERDIK = "dikuatkan" if sil_h > 0 else "ditolak"
        H3_BUKTI = (f"{len(LAYAK_HDB)}/18 konfigurasi layak; terpilih {key_h} dengan silhouette (noise = kelompok sendiri) {sil_h:.3f}"
                    f" ({'> 0' if sil_h > 0 else '<= 0'})")
        print(f"\nHDBSCAN terpilih: {nama_h} | silhouette (noise = kelompok) = {sil_h:.3f}")
    else:
        H3_VERDIK = "ditolak"
        H3_BUKTI = "0/18 konfigurasi memenuhi syarat kelayakan: tidak terbukti ada struktur kepadatan terpisah pada 11 fitur ini"
        print("\nHDBSCAN: tidak ada konfigurasi pada grid 18 yang memenuhi syarat (>= 2 cluster di tiap fold, cluster terkecil >= 5%, noise <= 20%).")
        print("         HDBSCAN dilaporkan tanpa konfigurasi terpilih dan tidak ikut penilaian klaim; konfigurasi acuan tetap dianalisis secara deskriptif (analisis saja).")
    HIPOTESIS["H3"] = {"verdik": H3_VERDIK, "bukti": H3_BUKTI}
    print(f"\nVerdik H3: {H3_VERDIK}")

    # Konfigurasi HDBSCAN yang dianalisis di bagian 10-11 walaupun tidak terpilih (analisis saja)
    KONFIG_ANALISIS = {}
    if HDB_TERPILIH is None:
        nama_an = "Kandidat 5: HDBSCAN (acuan T1; analisis saja)"
        KONFIG_ANALISIS[nama_an] = (HDBSCANKandidat, dict(HDB_ACUAN))

    # Konfigurasi terpilih Milestone 1 (pembanding pada k yang sama)
    KONFIG_M1 = {"K-Means (k=2)": (KMeansKontrol, {"k": 2}),
                 "GMM full (k=2)": (GMMTerkendala, {"k": 2, "covariance_type": "full"}),
                 "Ward (k=2)": (AgglomerativeKandidat, {"k": 2})}
    print("\nKonfigurasi terpilih Milestone 2:", list(KONFIG_M2))

    catat("EXP-15", "Pemilihan konfigurasi", "Aturan Tabel 3.4 butir 1 sampai 3 diterapkan lewat kode",
          "; ".join(f"GMM {t}: k={PILIHAN[t]['k terpilih (aturan utama)']}" for t in TIPE_KOV if PILIHAN[t]) +
          f"; HDBSCAN: {'terpilih ' + str(key_h) if HDB_TERPILIH else 'tidak ada konfigurasi layak'}; H3 {H3_VERDIK}",
          "9.4")
    if "CV_M2" in locals(): ctx["CV_M2"] = CV_M2
    if "H3_BUKTI" in locals(): ctx["H3_BUKTI"] = H3_BUKTI
    if "H3_VERDIK" in locals(): ctx["H3_VERDIK"] = H3_VERDIK
    if "HDB_TERPILIH" in locals(): ctx["HDB_TERPILIH"] = HDB_TERPILIH
    if "KONFIG_ANALISIS" in locals(): ctx["KONFIG_ANALISIS"] = KONFIG_ANALISIS
    if "KONFIG_M1" in locals(): ctx["KONFIG_M1"] = KONFIG_M1
    if "KONFIG_M2" in locals(): ctx["KONFIG_M2"] = KONFIG_M2
    if "PILIHAN" in locals(): ctx["PILIHAN"] = PILIHAN
    if "cv" in locals(): ctx["cv"] = cv
    if "k" in locals(): ctx["k"] = k
    if "k_baru" in locals(): ctx["k_baru"] = k_baru
    if "k_lama" in locals(): ctx["k_lama"] = k_lama
    if "key_h" in locals(): ctx["key_h"] = key_h
    if "nama" in locals(): ctx["nama"] = nama
    if "nama_an" in locals(): ctx["nama_an"] = nama_an
    if "nama_h" in locals(): ctx["nama_h"] = nama_h
    if "pilih_k_aturan" in locals(): ctx["pilih_k_aturan"] = pilih_k_aturan
    if "ringkas_pilihan" in locals(): ctx["ringkas_pilihan"] = ringkas_pilihan
    if "sil_h" in locals(): ctx["sil_h"] = sil_h
    if "t2" in locals(): ctx["t2"] = t2
    if "tipe" in locals(): ctx["tipe"] = tipe
    if "tp" in locals(): ctx["tp"] = tp
    return ctx


def m2_tabel_perbandingan_terpilih(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 10.1 (sel 1): tabel perbandingan konfigurasi terpilih."""
    OUT_DIR = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR"] = OUT_DIR
    CACHE = ctx["CACHE"]
    CV_K3 = ctx["CV_K3"]
    CV_M2 = ctx["CV_M2"]
    KONFIG_ANALISIS = ctx["KONFIG_ANALISIS"]
    KONFIG_M1 = ctx["KONFIG_M1"]
    KONFIG_M2 = ctx["KONFIG_M2"]
    NAMA_BASE = ctx["NAMA_BASE"]
    cetak_per_fold = ctx["cetak_per_fold"]
    cv_hdb_ref = ctx["cv_hdb_ref"]
    cv_k = ctx["cv_k"]
    # Himpunan konfigurasi yang dianalisis di bagian 10 dan 11
    ALL_KONFIG = {NAMA_BASE: (KMeansKontrol, {}), **KONFIG_M1, **KONFIG_M2, **KONFIG_ANALISIS}
    CV_ALL = {NAMA_BASE: cv_k, "K-Means (k=2)": CACHE[("K-Means", 2)], "GMM full (k=2)": CACHE[("GMM full", 2)],
              "Ward (k=2)": CACHE[("Ward", 2)], **CV_M2}
    for nama in KONFIG_ANALISIS:
        CV_ALL[nama] = cv_hdb_ref
    assert list(ALL_KONFIG) == list(CV_ALL), "Urutan ALL_KONFIG dan CV_ALL harus sama"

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
    if "ALL_KONFIG" in locals(): ctx["ALL_KONFIG"] = ALL_KONFIG
    if "CV_ALL" in locals(): ctx["CV_ALL"] = CV_ALL
    if "CV_TABEL_A" in locals(): ctx["CV_TABEL_A"] = CV_TABEL_A
    if "SEL" in locals(): ctx["SEL"] = SEL
    if "kol" in locals(): ctx["kol"] = kol
    if "lab" in locals(): ctx["lab"] = lab
    if "nama" in locals(): ctx["nama"] = nama
    if "tabel_A" in locals(): ctx["tabel_A"] = tabel_A
    if "tabel_B" in locals(): ctx["tabel_B"] = tabel_B
    return ctx


def m2_ketahanan_1nn(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 10.2 (sel 1): uji ketahanan aturan penugasan 1-NN."""
    OUT_DIR = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR"] = OUT_DIR
    ALL_KONFIG = ctx["ALL_KONFIG"]
    CV_ALL = ctx["CV_ALL"]
    NAMA_BASE = ctx["NAMA_BASE"]
    cv_1nn = ctx["cv_1nn"]
    print("Menghitung silhouette 1-NN untuk semua konfigurasi ...")
    CV_NN = {nama: cv_1nn(kelas, kw) for nama, (kelas, kw) in ALL_KONFIG.items()}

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
    if "CV_NN" in locals(): ctx["CV_NN"] = CV_NN
    if "asli" in locals(): ctx["asli"] = asli
    if "baris" in locals(): ctx["baris"] = baris
    if "kelas" in locals(): ctx["kelas"] = kelas
    if "kw" in locals(): ctx["kw"] = kw
    if "nama" in locals(): ctx["nama"] = nama
    if "nn" in locals(): ctx["nn"] = nn
    if "sil_bawaan" in locals(): ctx["sil_bawaan"] = sil_bawaan
    if "tabel_1nn" in locals(): ctx["tabel_1nn"] = tabel_1nn
    return ctx


def m2_ari_antarmodel_tabel(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 10.2 (sel 2): hitung & simpan tabel ARI antar-partisi."""
    OUT_DIR = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR"] = OUT_DIR
    ALL_KONFIG = ctx["ALL_KONFIG"]
    X_train_s = ctx["X_train_s"]
    # Latih semua konfigurasi pada train penuh dan hitung ARI antar-partisi
    MODEL_TRAIN, lab_semua = {}, {}
    for nama, (kelas, kw) in ALL_KONFIG.items():
        m = kelas(**kw).fit(X_train_s)
        MODEL_TRAIN[nama] = m
        lab_semua[nama] = urut_ukuran(pd.Series(np.asarray(m.labels_), index=X_train_s.index))

    ada_cl = {n: l[l != -1].nunique() >= 2 for n, l in lab_semua.items()}
    nama_ = list(lab_semua)
    ari_tab = pd.DataFrame([[adjusted_rand_score(lab_semua[a], lab_semua[c]) if ada_cl[a] and ada_cl[c] else np.nan
                             for c in nama_] for a in nama_], index=nama_, columns=nama_)
    print("ARI antar-partisi (train penuh; noise = kelompok sendiri; NaN = < 2 cluster):")
    print(ari_tab.round(3).to_string())
    ari_tab.to_csv(OUT_DIR / "m2_ari_antarmodel.csv")
    if "MODEL_TRAIN" in locals(): ctx["MODEL_TRAIN"] = MODEL_TRAIN
    if "ada_cl" in locals(): ctx["ada_cl"] = ada_cl
    if "ari_tab" in locals(): ctx["ari_tab"] = ari_tab
    if "kelas" in locals(): ctx["kelas"] = kelas
    if "kw" in locals(): ctx["kw"] = kw
    if "lab_semua" in locals(): ctx["lab_semua"] = lab_semua
    if "m" in locals(): ctx["m"] = m
    if "nama" in locals(): ctx["nama"] = nama
    if "nama_" in locals(): ctx["nama_"] = nama_
    return ctx


def m2_stabilitas_partisi(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 10.3: stabilitas partisi ARI seed & subsampel 80%."""
    OUT_DIR = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR"] = OUT_DIR
    ALL_KONFIG = ctx["ALL_KONFIG"]
    CACHE_STAB = ctx["CACHE_STAB"]
    NAMA_BASE = ctx["NAMA_BASE"]
    stabilitas_model = ctx["stabilitas_model"]
    STAB = {NAMA_BASE: CACHE_STAB[NAMA_BASE]}
    print("Menghitung stabilitas (20 seed dan 20 subsampel) untuk konfigurasi lain ...")
    for nama, (kelas, kw) in ALL_KONFIG.items():
        if nama in STAB:
            continue
        _, a_seed, a_sub, a_kecil = stabilitas_model(kelas, kw)
        STAB[nama] = (a_seed, a_sub, a_kecil)
        print(f"  {nama}: selesai")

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
    if "STAB" in locals(): ctx["STAB"] = STAB
    if "a_kecil" in locals(): ctx["a_kecil"] = a_kecil
    if "a_seed" in locals(): ctx["a_seed"] = a_seed
    if "a_sub" in locals(): ctx["a_sub"] = a_sub
    if "baris" in locals(): ctx["baris"] = baris
    if "kelas" in locals(): ctx["kelas"] = kelas
    if "kw" in locals(): ctx["kw"] = kw
    if "nama" in locals(): ctx["nama"] = nama
    if "tabel_stab" in locals(): ctx["tabel_stab"] = tabel_stab
    return ctx


def m2_ami_variabel_penjelas(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 10.4: AMI dengan variabel penjelas (EXP-17)."""
    OUT_DIR = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR"] = OUT_DIR
    STAB = ctx["STAB"]
    VAR_PENJELAS = ctx["VAR_PENJELAS"]
    ada_cl = ctx["ada_cl"]
    catat = ctx["catat"]
    lab_semua = ctx["lab_semua"]
    profil_tr = ctx["profil_tr"]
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

    catat("EXP-17", "Stabilitas dan pemeriksaan eksternal", "20 seed (K-Means, GMM), 20 subsampel 80%, AMI; 1-NN seragam untuk semua konfigurasi",
          "ARI subsampel rata-rata: " + ", ".join(f"{n} {np.mean(STAB[n][1]):.3f}" for n in STAB) +
          "; AMI maks terhadap geo: " + (f"{tabel_ami.loc['geo'].max():.3f}" if len(tabel_ami.columns) else "-") +
          "; AMI maks terhadap gap_flag/flag_imputasi: " + (f"{tabel_ami.loc[['gap_flag', 'flag_imputasi']].max().max():.3f}" if len(tabel_ami.columns) else "-"),
          "10.2–10.4")
    if "ada" in locals(): ctx["ada"] = ada
    if "ami_semua" in locals(): ctx["ami_semua"] = ami_semua
    if "lab" in locals(): ctx["lab"] = lab
    if "nama" in locals(): ctx["nama"] = nama
    if "r" in locals(): ctx["r"] = r
    if "tabel_ami" in locals(): ctx["tabel_ami"] = tabel_ami
    if "v" in locals(): ctx["v"] = v
    return ctx


def m2_evaluasi_klaim(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 10.5 (sel 1): evaluasi klaim 'lebih baik dari acuan'."""
    OUT_DIR = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR"] = OUT_DIR
    ALL_KONFIG = ctx["ALL_KONFIG"]
    AMBANG_ARI_SUBSAMPEL = ctx["AMBANG_ARI_SUBSAMPEL"]
    AMBANG_SELISIH_SIL = ctx["AMBANG_SELISIH_SIL"]
    CV_ALL = ctx["CV_ALL"]
    CV_NN = ctx["CV_NN"]
    KONFIG_ANALISIS = ctx["KONFIG_ANALISIS"]
    KONFIG_M2 = ctx["KONFIG_M2"]
    STAB = ctx["STAB"]
    cv_k = ctx["cv_k"]
    cv_ref = ctx["cv_ref"]
    nn_ref = ctx["nn_ref"]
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
    if "NAMA_M2_ANALISIS" in locals(): ctx["NAMA_M2_ANALISIS"] = NAMA_M2_ANALISIS
    if "evaluasi_klaim" in locals(): ctx["evaluasi_klaim"] = evaluasi_klaim
    if "hasil_klaim" in locals(): ctx["hasil_klaim"] = hasil_klaim
    if "kol_s" in locals(): ctx["kol_s"] = kol_s
    if "n" in locals(): ctx["n"] = n
    if "r" in locals(): ctx["r"] = r
    if "tabel_klaim" in locals(): ctx["tabel_klaim"] = tabel_klaim
    return ctx


def m2_h1_ketahanan_dan_log16(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 10.5 (sel 2): ketahanan H1 pada k terpilih & log EXP-16."""
    OUT_DIR = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR"] = OUT_DIR
    CV_SAP = ctx["CV_SAP"]
    HIPOTESIS = ctx["HIPOTESIS"]
    PELATIHAN_TAMBAHAN = ctx["PELATIHAN_TAMBAHAN"]
    PILIHAN = ctx["PILIHAN"]
    catat = ctx["catat"]
    cv_ref = ctx["cv_ref"]
    tabel_H2 = ctx["tabel_H2"]
    tabel_klaim = ctx["tabel_klaim"]
    uji_H1 = ctx["uji_H1"]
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

    catat("EXP-16", "Perbandingan dengan baseline dan kandidat Milestone 1",
          "Tabel A (k=3) dan B (terpilih); selisih berpasangan per fold; 1-NN seragam; ARI antar-model; klaim Tabel 3.4 butir 5",
          "klaim: " + "; ".join(f"{n}: {r['klaim']}" for n, r in tabel_klaim.iterrows()),
          "10.1–10.2, 10.5–10.6",
          catatan=("; ".join(PELATIHAN_TAMBAHAN) if PELATIHAN_TAMBAHAN else ""))
    if "H1_KSEL" in locals(): ctx["H1_KSEL"] = H1_KSEL
    if "baris" in locals(): ctx["baris"] = baris
    if "k" in locals(): ctx["k"] = k
    if "tabel_h2" in locals(): ctx["tabel_h2"] = tabel_h2
    if "tipe" in locals(): ctx["tipe"] = tipe
    return ctx


def m2_perbandingan_k234_tabel(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 10.6 (bagian 1): perbandingan deskriptif k=2, 3, 4."""
    OUT_DIR = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR"] = OUT_DIR
    ALL_KONFIG = ctx["ALL_KONFIG"]
    CV_SAP = ctx["CV_SAP"]
    NAMA_BASE = ctx["NAMA_BASE"]
    PELATIHAN_TAMBAHAN = ctx["PELATIHAN_TAMBAHAN"]
    STAB = ctx["STAB"]
    X_train_s = ctx["X_train_s"]
    cv_ref = ctx["cv_ref"]
    lab_semua = ctx["lab_semua"]
    profil_tr = ctx["profil_tr"]
    stabilitas_model = ctx["stabilitas_model"]
    K_DESKRIPTIF = [2, 3, 4]
    KEL_DESK = {"K-Means": (KMeansKontrol, lambda k: {"k": k}),
                "Ward": (AgglomerativeKandidat, lambda k: {"k": k}),
                "GMM full": (GMMTerkendala, lambda k: {"k": k, "covariance_type": "full"}),
                "GMM tied": (GMMTerkendala, lambda k: {"k": k, "covariance_type": "tied"}),
                "GMM diag": (GMMTerkendala, lambda k: {"k": k, "covariance_type": "diag"}),
                "GMM spherical": (GMMTerkendala, lambda k: {"k": k, "covariance_type": "spherical"})}

    def cv_desk(nama, k):
        if nama in ("K-Means", "Ward", "GMM full"):
            return cv_ref(nama, k)                       # cache; dilatih dan dicatat bila belum ada
        return CV_SAP[(nama.split()[1], k)]              # varian terkendala: dari sapuan 9.2

    STAB_DESK = {}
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

    def lab_desk(kelas, kw):
        if kelas is KMeansKontrol and kw == {"k": K_BASELINE}:
            return lab_semua[NAMA_BASE]
        for n, (kl, kwn) in ALL_KONFIG.items():
            if kl is kelas and kwn == kw:
                return lab_semua[n]
        m = kelas(**kw).fit(X_train_s)
        return urut_ukuran(pd.Series(np.asarray(m.labels_), index=X_train_s.index))

    ada_geo = profil_tr["geo"].notna()
    def ami_geo(lab):
        return adjusted_mutual_info_score(profil_tr.loc[ada_geo, "geo"].astype(str), lab[ada_geo])

    n_stab_awal = len(STAB_DESK)
    baris = []
    for nama, (kelas, fkw) in KEL_DESK.items():
        for k in K_DESKRIPTIF:
            kw = fkw(k)
            cv = cv_desk(nama, k)
            a_seed, a_sub, a_kecil = stab_desk(kelas, kw)
            baris.append({"Keluarga": nama, "k": k,
                          "sil_rata2": cv["silhouette"].mean(), "sil_std": cv["silhouette"].std(ddof=1),
                          "pct_neg": cv["% sampel silhouette < 0"].mean(), "db": cv["davies_bouldin"].mean(),
                          "pct_terkecil": cv["% cluster terkecil"].mean(),
                          "ari_sub": float(np.mean(a_sub)), "ari_sub_min": float(np.min(a_sub)),
                          "ami_geo": ami_geo(lab_desk(kelas, kw))})
    DESK = pd.DataFrame(baris)
    if len(STAB_DESK) > n_stab_awal:
        PELATIHAN_TAMBAHAN.append(f"Tabel deskriptif k = 2, 3, 4 (10.6): stabilitas (20 subsampel; 20 seed bila model beracak) dan label latih untuk {len(STAB_DESK) - n_stab_awal} konfigurasi yang belum dihitung di 10.3-10.4")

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
    if "DESK" in locals(): ctx["DESK"] = DESK
    if "KEL_DESK" in locals(): ctx["KEL_DESK"] = KEL_DESK
    if "K_DESKRIPTIF" in locals(): ctx["K_DESKRIPTIF"] = K_DESKRIPTIF
    if "STAB_DESK" in locals(): ctx["STAB_DESK"] = STAB_DESK
    if "a_kecil" in locals(): ctx["a_kecil"] = a_kecil
    if "a_seed" in locals(): ctx["a_seed"] = a_seed
    if "a_sub" in locals(): ctx["a_sub"] = a_sub
    if "ada_geo" in locals(): ctx["ada_geo"] = ada_geo
    if "ami_geo" in locals(): ctx["ami_geo"] = ami_geo
    if "baris" in locals(): ctx["baris"] = baris
    if "cv" in locals(): ctx["cv"] = cv
    if "cv_desk" in locals(): ctx["cv_desk"] = cv_desk
    if "fkw" in locals(): ctx["fkw"] = fkw
    if "fmt" in locals(): ctx["fmt"] = fmt
    if "judul" in locals(): ctx["judul"] = judul
    if "k" in locals(): ctx["k"] = k
    if "kelas" in locals(): ctx["kelas"] = kelas
    if "kol" in locals(): ctx["kol"] = kol
    if "kw" in locals(): ctx["kw"] = kw
    if "lab_desk" in locals(): ctx["lab_desk"] = lab_desk
    if "n_stab_awal" in locals(): ctx["n_stab_awal"] = n_stab_awal
    if "nama" in locals(): ctx["nama"] = nama
    if "pivot_desk" in locals(): ctx["pivot_desk"] = pivot_desk
    if "stab_desk" in locals(): ctx["stab_desk"] = stab_desk
    return ctx


def m2_perbandingan_k234_pasca(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 10.6 (bagian 2): pembaruan H2 & log EXP-16."""
    OUT_DIR = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR"] = OUT_DIR
    DESK = ctx["DESK"]
    HIPOTESIS = ctx["HIPOTESIS"]
    K_DESKRIPTIF = ctx["K_DESKRIPTIF"]
    LOG = ctx["LOG"]
    PELATIHAN_TAMBAHAN = ctx["PELATIHAN_TAMBAHAN"]
    tabel_H2 = ctx["tabel_H2"]
    # Perbarui uji H2: GMM full kini tersedia pada k = 4 (verdik utama tetap di k = 3)
    tabel_h2 = tabel_H2()
    print("\nH2 pada semua k yang tersedia (diperbarui setelah 10.6):")
    print(tabel_h2.to_string())
    tabel_h2.to_csv(OUT_DIR / "m2_H2_per_k.csv")
    HIPOTESIS["H2"]["bukti"] = HIPOTESIS["H2"]["bukti"].split(" | per k:")[0] + " | per k: " + ", ".join(f"k={k}: {v}" for k, v in tabel_h2["H2 pada k ini"].items())

    # Perbarui log EXP-16
    terbaik = [DESK[DESK["k"] == k].sort_values("sil_rata2", ascending=False).iloc[0] for k in K_DESKRIPTIF]
    LOG["EXP-16"]["Hasil utama"] += "; tabel deskriptif k = 2, 3, 4 (10.6), silhouette CV tertinggi per k: " + ", ".join(
        f"k={int(r['k'])} {r['Keluarga']} {r['sil_rata2']:.3f}" for r in terbaik) + " (deskriptif, tanpa pemilihan k)"
    LOG["EXP-16"]["Catatan"] = "; ".join(PELATIHAN_TAMBAHAN)
    if "tabel_h2" in locals(): ctx["tabel_h2"] = tabel_h2
    if "terbaik" in locals(): ctx["terbaik"] = terbaik
    return ctx


def m2_posterior_perbatasan(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 11.1: hubungan posterior maksimum vs silhouette."""
    OUT_DIR = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR"] = OUT_DIR
    ALL_KONFIG = ctx["ALL_KONFIG"]
    CV_ALL = ctx["CV_ALL"]
    MODEL_TRAIN = ctx["MODEL_TRAIN"]
    X_train_s = ctx["X_train_s"]
    lab_semua = ctx["lab_semua"]
    from scipy.stats import spearmanr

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
    if "P" in locals(): ctx["P"] = P
    if "baris" in locals(): ctx["baris"] = baris
    if "cv" in locals(): ctx["cv"] = cv
    if "kelas" in locals(): ctx["kelas"] = kelas
    if "kw" in locals(): ctx["kw"] = kw
    if "lab" in locals(): ctx["lab"] = lab
    if "m" in locals(): ctx["m"] = m
    if "nama" in locals(): ctx["nama"] = nama
    if "neg" in locals(): ctx["neg"] = neg
    if "pmax" in locals(): ctx["pmax"] = pmax
    if "rho" in locals(): ctx["rho"] = rho
    if "s" in locals(): ctx["s"] = s
    if "spearmanr" in locals(): ctx["spearmanr"] = spearmanr
    if "tabel_posterior" in locals(): ctx["tabel_posterior"] = tabel_posterior
    return ctx


def m2_profil_perbatasan(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 11.2: profil kota di perbatasan klaster."""
    OUT_DIR = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR"] = OUT_DIR
    KONFIG_ANALISIS = ctx["KONFIG_ANALISIS"]
    KONFIG_M2 = ctx["KONFIG_M2"]
    NAMA_BASE = ctx["NAMA_BASE"]
    X_train_s = ctx["X_train_s"]
    ada_cl = ctx["ada_cl"]
    lab_semua = ctx["lab_semua"]
    profil_tr = ctx["profil_tr"]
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
        reg = pd.DataFrame({"n kota": pt.groupby("region_impute").size(), "n perbatasan": neg.groupby(pt["region_impute"]).sum()})
        reg = reg[reg["n kota"] >= 30]
        reg["% perbatasan"] = 100 * reg["n perbatasan"] / reg["n kota"]
        print("\nLima region dengan porsi kota perbatasan tertinggi (region dengan >= 30 kota):")
        print(reg.sort_values("% perbatasan", ascending=False).head(5).round(1).to_string())
        return {"nama": nama, "n_perbatasan": int(neg.sum()), "persen_perbatasan": 100 * neg.mean()}

    NAMA_11 = [NAMA_BASE] + list(KONFIG_M2) + list(KONFIG_ANALISIS)
    ringkas_perbatasan = [profil_perbatasan(n) for n in NAMA_11 if ada_cl[n]]
    pd.DataFrame(ringkas_perbatasan).to_csv(OUT_DIR / "m2_perbatasan_ringkas.csv", index=False)
    if "NAMA_11" in locals(): ctx["NAMA_11"] = NAMA_11
    if "profil_perbatasan" in locals(): ctx["profil_perbatasan"] = profil_perbatasan
    if "ringkas_perbatasan" in locals(): ctx["ringkas_perbatasan"] = ringkas_perbatasan
    return ctx


def m2_profil_klaster_tabel(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 11.3 (bagian 1): ukuran, centroid, median klaster terpilih."""
    OUT_DIR = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR"] = OUT_DIR
    NAMA_11 = ctx["NAMA_11"]
    X_train_imp = ctx["X_train_imp"]
    X_train_s = ctx["X_train_s"]
    ada_cl = ctx["ada_cl"]
    dfp = ctx["dfp"]
    lab_semua = ctx["lab_semua"]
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
        med.assign(n=ukuran).to_csv(OUT_DIR / f"m2_profil_{stem}_median_asli.csv")
    if "PROFIL_KLASTER" in locals(): ctx["PROFIL_KLASTER"] = PROFIL_KLASTER
    if "ada" in locals(): ctx["ada"] = ada
    if "cen" in locals(): ctx["cen"] = cen
    if "lab" in locals(): ctx["lab"] = lab
    if "med" in locals(): ctx["med"] = med
    if "nama" in locals(): ctx["nama"] = nama
    if "stem" in locals(): ctx["stem"] = stem
    if "ukuran" in locals(): ctx["ukuran"] = ukuran
    return ctx


def m2_pemeriksaan_gradien_pc1(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 11.4: pemeriksaan gradien PC1 & log EXP-18."""
    OUT_DIR = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR"] = OUT_DIR
    ALL_KONFIG = ctx["ALL_KONFIG"]
    SKOR_PC = ctx["SKOR_PC"]
    catat = ctx["catat"]
    lab_semua = ctx["lab_semua"]
    pca = ctx["pca"]
    tabel_posterior = ctx["tabel_posterior"]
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

    catat("EXP-18", "Analisis kota perbatasan dan profil", "Posterior GMM, silhouette negatif, profil satuan asli, gradien PC1 (AUC)",
          ("posterior maks (median validasi): " + ", ".join(f"{i} {r['posterior maks median (validasi)']:.3f}" for i, r in tabel_posterior.iterrows()) if len(tabel_posterior) else "tidak ada GMM terpilih") +
          ("; AUC PC1 pada partisi k=2: " + ", ".join(f"{i} {r['AUC PC1']:.3f}" for i, r in tabel_gradien.iterrows()) if len(tabel_gradien) else ""),
          "11.1–11.4")
    if "a" in locals(): ctx["a"] = a
    if "baris" in locals(): ctx["baris"] = baris
    if "lab" in locals(): ctx["lab"] = lab
    if "muatan" in locals(): ctx["muatan"] = muatan
    if "nama" in locals(): ctx["nama"] = nama
    if "pc" in locals(): ctx["pc"] = pc
    if "r" in locals(): ctx["r"] = r
    if "tabel_gradien" in locals(): ctx["tabel_gradien"] = tabel_gradien
    if "y" in locals(): ctx["y"] = y
    return ctx


def m2_ringkasan_hipotesis_deviasi(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 12.1: ringkasan verdik hipotesis & deviasi."""
    OUT_DIR = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR"] = OUT_DIR
    DEVIASI = ctx["DEVIASI"]
    HIPOTESIS = ctx["HIPOTESIS"]
    PELATIHAN_TAMBAHAN = ctx["PELATIHAN_TAMBAHAN"]
    tabel_hip = pd.DataFrame(HIPOTESIS).T[["verdik", "bukti"]]
    print("Verdik hipotesis:")
    for h, r in tabel_hip.iterrows():
        print(f"\n{h}: {r['verdik'].upper()}\n   {r['bukti']}")
    tabel_hip.to_csv(OUT_DIR / "m2_hipotesis.csv")

    print("\n\nDeviasi dari rancangan (Tabel 3.4 butir 8):")
    print("\n".join(f"- {d}" for d in DEVIASI) if DEVIASI else "- tidak ada")
    print("\nPelatihan tambahan di luar T0 (model pembanding pada k yang sama):")
    print("\n".join(f"- {p}" for p in PELATIHAN_TAMBAHAN) if PELATIHAN_TAMBAHAN else "- tidak ada")
    (OUT_DIR / "m2_deviasi.txt").write_text("DEVIASI:\n" + "\n".join(DEVIASI) + "\n\nPELATIHAN TAMBAHAN:\n" + "\n".join(PELATIHAN_TAMBAHAN), encoding="utf-8")
    if "h" in locals(): ctx["h"] = h
    if "r" in locals(): ctx["r"] = r
    if "tabel_hip" in locals(): ctx["tabel_hip"] = tabel_hip
    return ctx


def m2_simpan_konfigurasi(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 12.2: simpan m2_konfigurasi.json & requirements.txt."""
    OUT_DIR = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR"] = OUT_DIR
    ALL_KONFIG = ctx["ALL_KONFIG"]
    AMBANG_ARI_SUBSAMPEL = ctx["AMBANG_ARI_SUBSAMPEL"]
    AMBANG_SELISIH_SIL = ctx["AMBANG_SELISIH_SIL"]
    FULL_SEMUA_K = ctx["FULL_SEMUA_K"]
    HIPOTESIS = ctx["HIPOTESIS"]
    KONFIG_ANALISIS = ctx["KONFIG_ANALISIS"]
    KONFIG_M2 = ctx["KONFIG_M2"]
    PARAM_GMM = ctx["PARAM_GMM"]
    PARAM_HDB = ctx["PARAM_HDB"]
    VERSI = ctx["VERSI"]
    df = ctx["df"]
    dfp = ctx["dfp"]
    idx_test = ctx["idx_test"]
    idx_train = ctx["idx_train"]
    konfig = {
        "versi_pustaka": VERSI,
        "data": {"baris_mentah": int(df.shape[0]), "baris_bersih": int(len(dfp)), "n_train": int(len(idx_train)), "n_test_tidak_dipakai": int(len(idx_test)),
                 "fitur": FITUR, "split_beku": "baseline_split_istat.csv (run_ML.zip)", "fold_beku": "baseline_folds_istat.csv (run_ML.zip)"},
        "keacakan": {"SEED": SEED, "seed_stabilitas": "1000-1019", "n_init": N_INIT},
        "aturan_keputusan": {"syarat_ukuran_min_persen": SYARAT_UKURAN_MIN, "syarat_noise_maks_persen": SYARAT_NOISE_MAKS,
                             "ambang_selisih_silhouette": AMBANG_SELISIH_SIL, "ambang_ARI_subsampel": AMBANG_ARI_SUBSAMPEL,
                             "max_iter_bawaan": MAX_ITER_BAWAAN, "max_iter_sensitivitas": MAX_ITER_SENSITIVITAS},
        "grid": {"GMM_tipe_kovarians": TIPE_KOV, "GMM_k": K_RENTANG, "HDBSCAN_min_cluster_size": HDB_MIN_CLUSTER,
                 "HDBSCAN_min_samples": HDB_MIN_SAMPLES, "HDBSCAN_metode": HDB_METODE, "HDBSCAN_acuan": HDB_ACUAN,
                 "DBSCAN_min_samples": MIN_SAMPLES_GRID, "DBSCAN_eps_persentil": EPS_PERSENTIL},
        "parameter_model": {"GMM (get_params)": PARAM_GMM, "HDBSCAN (get_params)": PARAM_HDB,
                            "K-Means": {"n_clusters": "k", "n_init": N_INIT, "random_state": SEED, "init": "k-means++", "max_iter": 300, "tol": 1e-4},
                            "Ward": {"linkage": "ward", "metric": "euclidean"},
                            "DBSCAN awal": {"min_samples": MIN_SAMPLES_DBSCAN, "eps": "lutut kurva k-distance"}},
        "konfigurasi_terpilih_M2": {n: {"kelas": ALL_KONFIG[n][0].__name__, "kwargs": ALL_KONFIG[n][1]} for n in KONFIG_M2},
        "konfigurasi_analisis_saja": {n: {"kelas": ALL_KONFIG[n][0].__name__, "kwargs": ALL_KONFIG[n][1]} for n in KONFIG_ANALISIS},
        "FULL_SEMUA_K": FULL_SEMUA_K,
        "hipotesis": {h: r["verdik"] for h, r in HIPOTESIS.items()},
    }
    with open(OUT_DIR / "m2_konfigurasi.json", "w", encoding="utf-8") as f:
        json.dump(konfig, f, indent=2, ensure_ascii=False, default=str)
    print("Tersimpan: m2_output/m2_konfigurasi.json")

    # ---------- requirements.txt (Subbab 3.2): versi yang dipakai saat eksekusi ----------
    REQ = [f"numpy=={VERSI['numpy']}", f"pandas=={VERSI['pandas']}", f"scipy=={VERSI['scipy']}",
           f"scikit-learn=={VERSI['scikit-learn']}", f"matplotlib=={VERSI['matplotlib']}", f"seaborn=={VERSI['seaborn']}"]
    teks_req = (f"# Dihasilkan otomatis oleh ML_final_M2.ipynb (bagian 12.2); Python {VERSI['python']}\n"
                "# HDBSCAN (sklearn.cluster.HDBSCAN) memerlukan scikit-learn >= 1.3\n" + "\n".join(REQ) + "\n")
    for lokasi in (OUT_DIR / "requirements.txt",):
        lokasi.write_text(teks_req, encoding="utf-8")
    print("Tersimpan: requirements.txt dan m2_output/requirements.txt")
    print(teks_req)
    if "REQ" in locals(): ctx["REQ"] = REQ
    if "f" in locals(): ctx["f"] = f
    if "konfig" in locals(): ctx["konfig"] = konfig
    if "lokasi" in locals(): ctx["lokasi"] = lokasi
    if "teks_req" in locals(): ctx["teks_req"] = teks_req
    return ctx


def m2_log_eksperimen(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 12.3: simpan & verifikasi m2_log_eksperimen.csv."""
    OUT_DIR = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR"] = OUT_DIR
    LOG = ctx["LOG"]
    RENCANA = {"EXP-10": ("Pemeriksaan reproduksi", "8.1"), "EXP-11": ("Implementasi kandidat tambahan", "8.2–8.3"),
               "EXP-12": ("Kandidat 4 pada k = 3", "9.1"), "EXP-13": ("Sapuan k GMM terkendala", "9.2"),
               "EXP-14": ("Kandidat 5: HDBSCAN", "9.3"), "EXP-15": ("Pemilihan konfigurasi", "9.4"),
               "EXP-16": ("Perbandingan dengan baseline dan kandidat Milestone 1", "10.1–10.2, 10.5–10.6"),
               "EXP-17": ("Stabilitas dan pemeriksaan eksternal", "10.3–10.4"), "EXP-18": ("Analisis kota perbatasan dan profil", "11")}
    baris = []
    for id_, (nama, bagian) in RENCANA.items():
        baris.append(LOG.get(id_, {"ID": id_, "Eksperimen": nama, "Konfigurasi utama": "-", "Hasil utama": "-",
                                   "Bagian notebook": bagian, "Status": "Belum dijalankan", "Catatan": ""}))
    log_df = pd.DataFrame(baris).set_index("ID")
    pd.set_option("display.max_colwidth", 400)
    print(log_df[["Eksperimen", "Status", "Hasil utama", "Bagian notebook"]].to_string())
    log_df.to_csv(OUT_DIR / "m2_log_eksperimen.csv")
    assert (log_df["Status"] == "Selesai").all(), "Ada eksperimen yang belum dijalankan (lihat log di atas)."

    print("\nBerkas keluaran di", OUT_DIR, ":")
    for p in sorted(OUT_DIR.rglob("*")):
        if p.is_file():
            print("  ", p.as_posix())
    print("\nSelesai. Angka untuk bagian Comparative Experimentation, Result Analysis, dan Limitations dapat diambil dari keluaran di atas dan dari m2_output/.")
    if "RENCANA" in locals(): ctx["RENCANA"] = RENCANA
    if "bagian" in locals(): ctx["bagian"] = bagian
    if "baris" in locals(): ctx["baris"] = baris
    if "id_" in locals(): ctx["id_"] = id_
    if "log_df" in locals(): ctx["log_df"] = log_df
    if "nama" in locals(): ctx["nama"] = nama
    if "p" in locals(): ctx["p"] = p
    return ctx


def m3_gerbang_konsistensi(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M3 13.2: cv_m3 & gerbang konsistensi M3 vs M1/M2 (EXP-19)."""
    OUT_DIR_M3 = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR_M3"])
    OUT_DIR_M3.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR_M3"] = OUT_DIR_M3
    CV_SAP = ctx["CV_SAP"]
    X_pre = ctx["X_pre"]
    catat_m3 = ctx["catat_m3"]
    cv_k = ctx["cv_k"]
    cv_k2 = ctx["cv_k2"]
    fold_id = ctx["fold_id"]
    meta = ctx["meta"]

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


    # ---------- Gerbang konsistensi M3 vs M1/M2 pada Experiment A (11 fitur original) ----------
    CV_M3_REPRO = {}
    ref_m12 = {
        "Baseline: K-Means (k=3)":     cv_k,
        "K-Means (k=2)":               cv_k2,
        "Kandidat 4b: GMM diag (k=2)": CV_SAP[("diag", 2)],
    }
    for nama, (cls, kw) in MODEL_P10.items():
        cv_df, _ = cv_m3(lambda cls=cls, kw=kw: cls(**kw), mode_fe=False, selektor_factory=None)
        CV_M3_REPRO[nama] = cv_df
        for kol in ["silhouette", "% sampel silhouette < 0", "davies_bouldin", "rasio antar/dalam (B/W)"]:
            assert np.allclose(cv_df[kol].values, ref_m12[nama][kol].values, rtol=1e-6, atol=1e-9), (
                f"Inkonsistensi cv_m3 pada {nama} / {kol}"
            )
        print(f"OK {nama:28s} | Sil CV {cv_df['silhouette'].mean():.3f} ± {cv_df['silhouette'].std(ddof=1):.3f} "
              f"| DB {cv_df['davies_bouldin'].mean():.3f} | identik per fold dengan M1/M2")

    catat_m3(
        "EXP-19",
        "Pemeriksaan reproduksi acuan M1 & M2 untuk Milestone 3",
        "3 model kandidat P10 (K-Means k=3, K-Means k=2, GMM diag k=2) pada 11 fitur original via PraprosesSampahM3(mode_fe=False)",
        "Seluruh 3 model (12 metrik x 5 fold) identik dengan M1/M2: "
        f"KM3 {CV_M3_REPRO['Baseline: K-Means (k=3)']['silhouette'].mean():.3f}, "
        f"KM2 {CV_M3_REPRO['K-Means (k=2)']['silhouette'].mean():.3f}, "
        f"GMM diag k=2 {CV_M3_REPRO['Kandidat 4b: GMM diag (k=2)']['silhouette'].mean():.3f}",
        "13.2"
    )
    if "CV_M3_REPRO" in locals(): ctx["CV_M3_REPRO"] = CV_M3_REPRO
    if "cls" in locals(): ctx["cls"] = cls
    if "cv_df" in locals(): ctx["cv_df"] = cv_df
    if "cv_m3" in locals(): ctx["cv_m3"] = cv_m3
    if "kol" in locals(): ctx["kol"] = kol
    if "kw" in locals(): ctx["kw"] = kw
    if "nama" in locals(): ctx["nama"] = nama
    if "ref_m12" in locals(): ctx["ref_m12"] = ref_m12
    return ctx


def m3_feature_analysis_ringkasan(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M3 14.1: ringkasan karakteristik, korelasi, & VIF 11 fitur."""
    OUT_DIR_M3 = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR_M3"])
    OUT_DIR_M3.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR_M3"] = OUT_DIR_M3
    X_pre = ctx["X_pre"]
    X_train_imp = ctx["X_train_imp"]
    X_train_s = ctx["X_train_s"]
    idx_train = ctx["idx_train"]
    pp = ctx["pp"]
    def hitung_vif(df_num):
        '''Menghitung Variance Inflation Factor (VIF) dari invers matriks korelasi.'''
        corr = df_num.corr().values
        inv_corr = np.linalg.pinv(corr)
        return pd.Series(np.diag(inv_corr), index=df_num.columns, name="VIF")

    KELOMPOK_BLOK = {
        "tc": "Biaya", "cres": "Biaya", "csor": "Biaya",
        "msw_pc": "Volume/Kinerja", "sor": "Volume/Kinerja",
        "organic": "Komposisi", "paper": "Komposisi", "glass": "Komposisi",
        "plastic": "Komposisi", "metal": "Komposisi", "other": "Komposisi",
    }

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
    if "KELOMPOK_BLOK" in locals(): ctx["KELOMPOK_BLOK"] = KELOMPOK_BLOK
    if "X_tr_mm_m3" in locals(): ctx["X_tr_mm_m3"] = X_tr_mm_m3
    if "X_tr_raw_m3" in locals(): ctx["X_tr_raw_m3"] = X_tr_raw_m3
    if "Xw_tr_m3" in locals(): ctx["Xw_tr_m3"] = Xw_tr_m3
    if "hitung_vif" in locals(): ctx["hitung_vif"] = hitung_vif
    if "mask_u" in locals(): ctx["mask_u"] = mask_u
    if "max_abs_r" in locals(): ctx["max_abs_r"] = max_abs_r
    if "mean_abs_r" in locals(): ctx["mean_abs_r"] = mean_abs_r
    if "pas_corr" in locals(): ctx["pas_corr"] = pas_corr
    if "pas_tinggi" in locals(): ctx["pas_tinggi"] = pas_tinggi
    if "pca_e3" in locals(): ctx["pca_e3"] = pca_e3
    if "pca_fa" in locals(): ctx["pca_fa"] = pca_fa
    if "pr_tr_m3" in locals(): ctx["pr_tr_m3"] = pr_tr_m3
    if "sp_tr_m3" in locals(): ctx["sp_tr_m3"] = sp_tr_m3
    if "tabel_fa" in locals(): ctx["tabel_fa"] = tabel_fa
    if "vif_orig" in locals(): ctx["vif_orig"] = vif_orig
    return ctx


def m3_permutation_importance(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M3 14.3: Unsupervised Permutation Feature Importance (5-fold CV)."""
    OUT_DIR_M3 = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR_M3"])
    OUT_DIR_M3.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR_M3"] = OUT_DIR_M3
    N_REPEATS_PERM = ctx["N_REPEATS_PERM"]
    X_pre = ctx["X_pre"]
    fold_id = ctx["fold_id"]
    meta = ctx["meta"]
    def unsupervised_permutation_importance(buat_model, mode_fe=False, n_repeats=N_REPEATS_PERM):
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

    PERM_ORIG = {}
    for nama, (cls, kw) in MODEL_P10.items():
        print(f"Menghitung Unsupervised Permutation Importance (n_repeats={N_REPEATS_PERM}): {nama} ...")
        PERM_ORIG[nama] = unsupervised_permutation_importance(lambda cls=cls, kw=kw: cls(**kw), mode_fe=False)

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
    if "PERM_ORIG" in locals(): ctx["PERM_ORIG"] = PERM_ORIG
    if "cls" in locals(): ctx["cls"] = cls
    if "kw" in locals(): ctx["kw"] = kw
    if "nama" in locals(): ctx["nama"] = nama
    if "perm_ari_df" in locals(): ctx["perm_ari_df"] = perm_ari_df
    if "perm_sil_df" in locals(): ctx["perm_sil_df"] = perm_sil_df
    if "tabel_perm_orig" in locals(): ctx["tabel_perm_orig"] = tabel_perm_orig
    if "unsupervised_permutation_importance" in locals(): ctx["unsupervised_permutation_importance"] = unsupervised_permutation_importance
    return ctx


def m3_ablasi_dan_sensitivitas(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M3 14.4: LOFO, ablasi blok fitur, & sensitivitas imputasi (EXP-20)."""
    OUT_DIR_M3 = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR_M3"])
    OUT_DIR_M3.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR_M3"] = OUT_DIR_M3
    CV_M3_REPRO = ctx["CV_M3_REPRO"]
    N_REPEATS_PERM = ctx["N_REPEATS_PERM"]
    X_pre = ctx["X_pre"]
    X_train_s = ctx["X_train_s"]
    catat_m3 = ctx["catat_m3"]
    cv_m3 = ctx["cv_m3"]
    dfp = ctx["dfp"]
    idx_train = ctx["idx_train"]
    meta = ctx["meta"]
    tabel_perm_orig = ctx["tabel_perm_orig"]
    vif_orig = ctx["vif_orig"]
    # ---------- 1) LOFO pada 11 fitur original ----------
    lofo_rows = []
    sil_km3_base = CV_M3_REPRO["Baseline: K-Means (k=3)"]["silhouette"].mean()
    sil_km2_base = CV_M3_REPRO["K-Means (k=2)"]["silhouette"].mean()
    lab_km3_ref  = KMeansKontrol(k=3).fit(X_train_s).labels_
    lab_km2_ref  = KMeansKontrol(k=2).fit(X_train_s).labels_

    for drop_c in FITUR_ORIG_M3:
        cols_keep = [c for c in FITUR_ORIG_M3 if c != drop_c]
        class DropOne:
            def fit(self, X):
                self.selected_features_ = cols_keep
                return self
        cv3, _ = cv_m3(lambda: KMeansKontrol(k=3), mode_fe=False, selektor_factory=DropOne)
        cv2, _ = cv_m3(lambda: KMeansKontrol(k=2), mode_fe=False, selektor_factory=DropOne)
        ari3 = adjusted_rand_score(lab_km3_ref, KMeansKontrol(k=3).fit(X_train_s[cols_keep]).labels_)
        ari2 = adjusted_rand_score(lab_km2_ref, KMeansKontrol(k=2).fit(X_train_s[cols_keep]).labels_)
        lofo_rows.append({
            "Fitur dibuang": drop_c,
            "Sil CV KM3": cv3["silhouette"].mean(),
            "ΔSil KM3": cv3["silhouette"].mean() - sil_km3_base,
            "ARI KM3": ari3,
            "Sil CV KM2": cv2["silhouette"].mean(),
            "ΔSil KM2": cv2["silhouette"].mean() - sil_km2_base,
            "ARI KM2": ari2,
        })

    tabel_lofo = pd.DataFrame(lofo_rows).set_index("Fitur dibuang").sort_values("ΔSil KM2", ascending=False)
    tabel_lofo.to_csv(OUT_DIR_M3 / "m3_lofo_analisis.csv")
    print("=== Leave-One-Feature-Out (LOFO) pada 11 Fitur Original (5-Fold CV) ===")
    print(tabel_lofo.round(4).to_string())

    # ---------- 2) Ablasi Blok Fitur ----------
    BLOK_UJI = {
        "Penuh (11 fitur)":                  FITUR_ORIG_M3,
        "Tanpa msw_pc (10 fitur)":           [c for c in FITUR_ORIG_M3 if c != "msw_pc"],
        "Tanpa 3 fitur biaya (8 fitur)":     [c for c in FITUR_ORIG_M3 if c not in ["tc", "cres", "csor"]],
        "Tanpa 6 fitur komposisi (5 fitur)": ["tc", "cres", "csor", "msw_pc", "sor"],
    }
    blok_rows = []
    for nama_b, cols_b in BLOK_UJI.items():
        class KeepBlok:
            def fit(self, X):
                self.selected_features_ = cols_b
                return self
        cv3, _ = cv_m3(lambda: KMeansKontrol(k=3), mode_fe=False, selektor_factory=KeepBlok)
        cv2, _ = cv_m3(lambda: KMeansKontrol(k=2), mode_fe=False, selektor_factory=KeepBlok)
        ari3 = adjusted_rand_score(lab_km3_ref, KMeansKontrol(k=3).fit(X_train_s[cols_b]).labels_)
        ari2 = adjusted_rand_score(lab_km2_ref, KMeansKontrol(k=2).fit(X_train_s[cols_b]).labels_)
        blok_rows.append({
            "Subset Blok": nama_b,
            "n_fitur": len(cols_b),
            "Sil CV KM3": cv3["silhouette"].mean(),
            "ARI vs Penuh (KM3)": ari3,
            "Sil CV KM2": cv2["silhouette"].mean(),
            "ARI vs Penuh (KM2)": ari2,
        })
    tabel_blok = pd.DataFrame(blok_rows).set_index("Subset Blok")
    tabel_blok.to_csv(OUT_DIR_M3 / "m3_ablasi_blok_fitur.csv")
    print("\n=== Ablasi Blok Fitur (Biaya vs Komposisi vs msw_pc) ===")
    print(tabel_blok.round(4).to_string())

    # ---------- 3) Uji Sensitivitas Imputasi organic ----------
    idx_non_imp = idx_train[dfp.loc[idx_train, "flag_imputasi"] == 0]
    pp_noimp    = PraprosesSampahM3(mode_fe=False).fit(X_pre.loc[idx_non_imp], meta)
    X_noimp_s   = pp_noimp.transform(X_pre.loc[idx_non_imp], meta)

    sens_imp_rows = []
    for nama, (cls, kw) in MODEL_P10.items():
        lab_full = pd.Series(cls(**kw).fit(X_train_s).labels_, index=idx_train).loc[idx_non_imp]
        lab_noim = pd.Series(cls(**kw).fit(X_noimp_s).labels_, index=idx_non_imp)
        sens_imp_rows.append({
            "Model": nama,
            "N non-imputasi": len(idx_non_imp),
            "N dibuang (imputasi organic)": len(idx_train) - len(idx_non_imp),
            "ARI (model penuh vs tanpa imputasi)": adjusted_rand_score(lab_full, lab_noim),
            "Silhouette train (tanpa imputasi)": silhouette_score(X_noimp_s.values, lab_noim.values),
        })
    tabel_sens_imp = pd.DataFrame(sens_imp_rows).set_index("Model")
    tabel_sens_imp.to_csv(OUT_DIR_M3 / "m3_sensitivitas_imputasi_organic.csv")
    print("\n=== Uji Sensitivitas Imputasi organic (Data Latih) ===")
    print(tabel_sens_imp.round(4).to_string())

    top3_p = list(tabel_perm_orig.index[:3])
    bot3_p = list(tabel_perm_orig.index[-3:])
    catat_m3(
        "EXP-20",
        "Feature Analysis 11 fitur original (VIF, Permutation, LOFO, Blok, Imputasi)",
        f"Data latih N=3.450; Permutation Importance n_repeats={N_REPEATS_PERM} pada 5-fold CV; LOFO; Sensitivitas imputasi organic",
        f"VIF maks {vif_orig.idxmax()}={vif_orig.max():.2f}; Top-3 Perm ΔSil: {', '.join(top3_p)}; Bottom-3: {', '.join(bot3_p)}; "
        f"ARI tanpa imputasi organic KM3={tabel_sens_imp.loc['Baseline: K-Means (k=3)', 'ARI (model penuh vs tanpa imputasi)']:.3f}, "
        f"KM2={tabel_sens_imp.loc['K-Means (k=2)', 'ARI (model penuh vs tanpa imputasi)']:.3f}",
        "14.1–14.4"
    )
    if "BLOK_UJI" in locals(): ctx["BLOK_UJI"] = BLOK_UJI
    if "DropOne" in locals(): ctx["DropOne"] = DropOne
    if "KeepBlok" in locals(): ctx["KeepBlok"] = KeepBlok
    if "X_noimp_s" in locals(): ctx["X_noimp_s"] = X_noimp_s
    if "ari2" in locals(): ctx["ari2"] = ari2
    if "ari3" in locals(): ctx["ari3"] = ari3
    if "blok_rows" in locals(): ctx["blok_rows"] = blok_rows
    if "bot3_p" in locals(): ctx["bot3_p"] = bot3_p
    if "cls" in locals(): ctx["cls"] = cls
    if "cols_b" in locals(): ctx["cols_b"] = cols_b
    if "cols_keep" in locals(): ctx["cols_keep"] = cols_keep
    if "cv2" in locals(): ctx["cv2"] = cv2
    if "cv3" in locals(): ctx["cv3"] = cv3
    if "drop_c" in locals(): ctx["drop_c"] = drop_c
    if "idx_non_imp" in locals(): ctx["idx_non_imp"] = idx_non_imp
    if "kw" in locals(): ctx["kw"] = kw
    if "lab_full" in locals(): ctx["lab_full"] = lab_full
    if "lab_km2_ref" in locals(): ctx["lab_km2_ref"] = lab_km2_ref
    if "lab_km3_ref" in locals(): ctx["lab_km3_ref"] = lab_km3_ref
    if "lab_noim" in locals(): ctx["lab_noim"] = lab_noim
    if "lofo_rows" in locals(): ctx["lofo_rows"] = lofo_rows
    if "nama" in locals(): ctx["nama"] = nama
    if "nama_b" in locals(): ctx["nama_b"] = nama_b
    if "pp_noimp" in locals(): ctx["pp_noimp"] = pp_noimp
    if "sens_imp_rows" in locals(): ctx["sens_imp_rows"] = sens_imp_rows
    if "sil_km2_base" in locals(): ctx["sil_km2_base"] = sil_km2_base
    if "sil_km3_base" in locals(): ctx["sil_km3_base"] = sil_km3_base
    if "tabel_blok" in locals(): ctx["tabel_blok"] = tabel_blok
    if "tabel_lofo" in locals(): ctx["tabel_lofo"] = tabel_lofo
    if "tabel_sens_imp" in locals(): ctx["tabel_sens_imp"] = tabel_sens_imp
    if "top3_p" in locals(): ctx["top3_p"] = top3_p
    return ctx


def m3_catat_exp21(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M3 15: catat log EXP-21 setelah feature engineering & visualisasi."""
    OUT_DIR_M3 = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR_M3"])
    OUT_DIR_M3.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR_M3"] = OUT_DIR_M3
    X_tr_eng_i = ctx["X_tr_eng_i"]
    X_tr_eng_s = ctx["X_tr_eng_s"]
    catat_m3 = ctx["catat_m3"]
    vif_eng = ctx["vif_eng"]
    catat_m3(
        "EXP-21",
        "Feature Engineering domain pengelolaan sampah rumah tangga",
        "4 fitur baru (csor_share, cost_per_kg, overhead_ratio, dry_recyclable_share) di dalam PraprosesSampahM3(mode_fe=True)",
        f"11 -> 15 fitur; skew cost_per_kg {X_tr_eng_i['cost_per_kg'].skew():.2f} -> {X_tr_eng_s['cost_per_kg'].skew():.2f}; "
        f"VIF maks pada 15 fitur: {vif_eng.idxmax()} ({vif_eng.max():.2f})",
        "15"
    )
    return ctx


def m3_catat_exp22(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M3 16: catat log EXP-22 setelah feature selection."""
    OUT_DIR_M3 = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR_M3"])
    OUT_DIR_M3.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR_M3"] = OUT_DIR_M3
    catat_m3 = ctx["catat_m3"]
    sel_C_tr = ctx["sel_C_tr"]
    sel_D_tr = ctx["sel_D_tr"]
    vif_C = ctx["vif_C"]
    vif_D = ctx["vif_D"]
    vif_eng = ctx["vif_eng"]
    vif_orig = ctx["vif_orig"]
    catat_m3(
        "EXP-22",
        "Feature Selection Unsupervised Anti-Leakage",
        f"VarianceThreshold({VAR_THRESH_MINMAX}) + Correlation Pruning (0,55/0,60) + Relevance Ranking (top_k=7/8)",
        f"Exp C: {len(sel_C_tr.selected_features_)}/11 fitur (VIF maks {vif_orig.max():.2f} -> {vif_C.max():.2f}); "
        f"Exp D: {len(sel_D_tr.selected_features_)}/15 fitur (VIF maks {vif_eng.max():.2f} -> {vif_D.max():.2f})",
        "16"
    )
    return ctx


def m3_comparative_experiments(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M3 17.1: Experiment A, B, C, D pada 3 model P10 (EXP-23)."""
    OUT_DIR_M3 = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR_M3"])
    OUT_DIR_M3.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR_M3"] = OUT_DIR_M3
    catat_m3 = ctx["catat_m3"]
    cv_m3 = ctx["cv_m3"]
    KONDISI_M3 = {
        "Exp A: Original (11)":       {"mode_fe": False, "sel": None},
        "Exp B: Engineered (15)":     {"mode_fe": True,  "sel": None},
        "Exp C: Selected (dari 11)":  {"mode_fe": False, "sel": lambda: SelektorFiturUnsupervised(corr_thresh=CORR_THRESH_C, top_k=TOP_K_C)},
        "Exp D: Eng + Selected (15)": {"mode_fe": True,  "sel": lambda: SelektorFiturUnsupervised(corr_thresh=CORR_THRESH_D, top_k=TOP_K_D)},
    }

    CV_M3     = {}
    CV_M3_1NN = {}
    FITUR_PER_FOLD_M3 = {}

    for nama_exp, cfg in KONDISI_M3.items():
        print(f"Menjalankan {nama_exp} ...")
        for nama_mod, (cls, kw) in MODEL_P10.items():
            cv_df, f_folds = cv_m3(lambda cls=cls, kw=kw: cls(**kw), mode_fe=cfg["mode_fe"],
                                   selektor_factory=cfg["sel"], pakai_1nn=False)
            cv_nn, _       = cv_m3(lambda cls=cls, kw=kw: cls(**kw), mode_fe=cfg["mode_fe"],
                                   selektor_factory=cfg["sel"], pakai_1nn=True)
            CV_M3[(nama_exp, nama_mod)] = cv_df
            CV_M3_1NN[(nama_exp, nama_mod)] = cv_nn
            if nama_mod == "Baseline: K-Means (k=3)":
                FITUR_PER_FOLD_M3[nama_exp] = f_folds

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

    catat_m3(
        "EXP-23",
        "Comparative Feature Experimentation (Exp A, B, C, D)",
        "4 kondisi fitur x 3 model kandidat P10 pada 5-fold CV beku + 1-NN seragam (anti-leakage)",
        "Selesai (60 pelatihan CV + 60 evaluasi 1-NN); tersimpan di m3_perbandingan_fitur_tampil.csv & m3_selisih_vs_expA_silhouette.csv",
        "17.1"
    )
    if "CV_M3" in locals(): ctx["CV_M3"] = CV_M3
    if "CV_M3_1NN" in locals(): ctx["CV_M3_1NN"] = CV_M3_1NN
    if "FITUR_PER_FOLD_M3" in locals(): ctx["FITUR_PER_FOLD_M3"] = FITUR_PER_FOLD_M3
    if "KONDISI_M3" in locals(): ctx["KONDISI_M3"] = KONDISI_M3
    if "baris_sf" in locals(): ctx["baris_sf"] = baris_sf
    if "cfg" in locals(): ctx["cfg"] = cfg
    if "cls" in locals(): ctx["cls"] = cls
    if "col" in locals(): ctx["col"] = col
    if "cv" in locals(): ctx["cv"] = cv
    if "cv1" in locals(): ctx["cv1"] = cv1
    if "cv_a" in locals(): ctx["cv_a"] = cv_a
    if "cv_a_1" in locals(): ctx["cv_a_1"] = cv_a_1
    if "cv_df" in locals(): ctx["cv_df"] = cv_df
    if "cv_nn" in locals(): ctx["cv_nn"] = cv_nn
    if "d_db" in locals(): ctx["d_db"] = d_db
    if "d_neg" in locals(): ctx["d_neg"] = d_neg
    if "d_sil" in locals(): ctx["d_sil"] = d_sil
    if "daftar_k" in locals(): ctx["daftar_k"] = daftar_k
    if "diff_rows" in locals(): ctx["diff_rows"] = diff_rows
    if "f_folds" in locals(): ctx["f_folds"] = f_folds
    if "frek" in locals(): ctx["frek"] = frek
    if "i" in locals(): ctx["i"] = i
    if "kw" in locals(): ctx["kw"] = kw
    if "n_pos" in locals(): ctx["n_pos"] = n_pos
    if "nama_exp" in locals(): ctx["nama_exp"] = nama_exp
    if "nama_mod" in locals(): ctx["nama_mod"] = nama_mod
    if "pf_rows" in locals(): ctx["pf_rows"] = pf_rows
    if "r_df" in locals(): ctx["r_df"] = r_df
    if "r_pf" in locals(): ctx["r_pf"] = r_pf
    if "row_num" in locals(): ctx["row_num"] = row_num
    if "rows_angka" in locals(): ctx["rows_angka"] = rows_angka
    if "rows_tampil" in locals(): ctx["rows_tampil"] = rows_tampil
    if "tabel_m3_angka" in locals(): ctx["tabel_m3_angka"] = tabel_m3_angka
    if "tabel_m3_tampil" in locals(): ctx["tabel_m3_tampil"] = tabel_m3_tampil
    if "tabel_sel_fold" in locals(): ctx["tabel_sel_fold"] = tabel_sel_fold
    return ctx


def m3_stabilitas_dan_ami(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M3 17.2: stabilitas ARI, ARI antar-kondisi, & AMI (EXP-24)."""
    OUT_DIR_M3 = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR_M3"])
    OUT_DIR_M3.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR_M3"] = OUT_DIR_M3
    KONDISI_M3 = ctx["KONDISI_M3"]
    X_tr_raw_m3 = ctx["X_tr_raw_m3"]
    catat_m3 = ctx["catat_m3"]
    idx_train = ctx["idx_train"]
    meta = ctx["meta"]
    profil_tr = ctx["profil_tr"]
    stab_ami_rows = []
    LAB_M3_TRAIN  = {}
    X_M3_TRAIN    = {}

    for nama_exp, cfg in KONDISI_M3.items():
        pp_e   = PraprosesSampahM3(mode_fe=cfg["mode_fe"]).fit(X_tr_raw_m3, meta)
        X_full = pp_e.transform(X_tr_raw_m3, meta)
        if cfg["sel"] is not None:
            sel_e  = cfg["sel"]().fit(X_full)
            cols_e = list(sel_e.selected_features_)
            X_full = X_full[cols_e]
        else:
            cols_e = list(X_full.columns)
        X_M3_TRAIN[nama_exp] = X_full

        for nama_mod, (cls, kw) in MODEL_P10.items():
            ref_m   = cls(**kw).fit(X_full)
            lab_ref = urut_ukuran(pd.Series(np.asarray(ref_m.labels_), index=idx_train))
            LAB_M3_TRAIN[(nama_exp, nama_mod)] = lab_ref

            # 20 seed (1000-1019)
            ari_sd = []
            for s in range(1000, 1020):
                ms = cls(**kw, seed=s).fit(X_full)
                ari_sd.append(adjusted_rand_score(lab_ref.values, np.asarray(ms.labels_)))

            # 20 subsampel 80%
            rng_ = np.random.default_rng(SEED)
            ari_sb, min_pct_sb = [], []
            for _ in range(20):
                pilih = rng_.choice(len(X_full), size=int(0.8 * len(X_full)), replace=False)
                msub  = cls(**kw).fit(X_full.iloc[pilih])
                ari_sb.append(adjusted_rand_score(lab_ref.values, np.asarray(msub.predict(X_full))))
                _, cnt = np.unique(msub.labels_, return_counts=True)
                min_pct_sb.append(100 * cnt.min() / len(msub.labels_))

            # AMI eksternal & artefak
            ami_d = {}
            for v in ["geo", "region_impute", "d_fee", "urb_rev", "size_class", "gap_flag", "flag_imputasi"]:
                ada = profil_tr[v].notna()
                ami_d[f"AMI_{v}"] = adjusted_mutual_info_score(profil_tr.loc[ada, v].astype(str), lab_ref[ada])

            stab_ami_rows.append({
                "Model": nama_mod,
                "Kondisi Fitur": nama_exp,
                "n_fitur": len(cols_e),
                "ARI_seed_mean": np.mean(ari_sd),
                "ARI_seed_min": np.min(ari_sd),
                "ARI_sub_mean": np.mean(ari_sb),
                "ARI_sub_min": np.min(ari_sb),
                "Pct_terkecil_min": np.min(min_pct_sb),
                **ami_d,
            })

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

    catat_m3(
        "EXP-24",
        "Stabilitas ARI dan pemeriksaan eksternal AMI lintas kondisi fitur A–D",
        "20 seed + 20 subsampel 80% data latih + AMI eksternal/artefak + ARI vs Exp A",
        f"ARI subsampel maks {tabel_stab_ami_m3['ARI_sub_mean'].max():.3f}; "
        f"AMI gap_flag maks {tabel_stab_ami_m3['AMI_gap_flag'].max():.3f}; "
        f"AMI flag_imputasi maks {tabel_stab_ami_m3['AMI_flag_imputasi'].max():.3f}",
        "17.2"
    )
    if "LAB_M3_TRAIN" in locals(): ctx["LAB_M3_TRAIN"] = LAB_M3_TRAIN
    if "X_M3_TRAIN" in locals(): ctx["X_M3_TRAIN"] = X_M3_TRAIN
    if "X_full" in locals(): ctx["X_full"] = X_full
    if "ada" in locals(): ctx["ada"] = ada
    if "ami_d" in locals(): ctx["ami_d"] = ami_d
    if "ari_exp_rows" in locals(): ctx["ari_exp_rows"] = ari_exp_rows
    if "ari_sb" in locals(): ctx["ari_sb"] = ari_sb
    if "ari_sd" in locals(): ctx["ari_sd"] = ari_sd
    if "cfg" in locals(): ctx["cfg"] = cfg
    if "cls" in locals(): ctx["cls"] = cls
    if "cnt" in locals(): ctx["cnt"] = cnt
    if "cols_e" in locals(): ctx["cols_e"] = cols_e
    if "kol_tamp" in locals(): ctx["kol_tamp"] = kol_tamp
    if "kw" in locals(): ctx["kw"] = kw
    if "lab_a" in locals(): ctx["lab_a"] = lab_a
    if "lab_ref" in locals(): ctx["lab_ref"] = lab_ref
    if "min_pct_sb" in locals(): ctx["min_pct_sb"] = min_pct_sb
    if "ms" in locals(): ctx["ms"] = ms
    if "msub" in locals(): ctx["msub"] = msub
    if "nama_exp" in locals(): ctx["nama_exp"] = nama_exp
    if "nama_mod" in locals(): ctx["nama_mod"] = nama_mod
    if "pilih" in locals(): ctx["pilih"] = pilih
    if "pp_e" in locals(): ctx["pp_e"] = pp_e
    if "r" in locals(): ctx["r"] = r
    if "ref_m" in locals(): ctx["ref_m"] = ref_m
    if "rng_" in locals(): ctx["rng_"] = rng_
    if "s" in locals(): ctx["s"] = s
    if "sel_e" in locals(): ctx["sel_e"] = sel_e
    if "stab_ami_rows" in locals(): ctx["stab_ami_rows"] = stab_ami_rows
    if "tabel_ari_exp" in locals(): ctx["tabel_ari_exp"] = tabel_ari_exp
    if "tabel_stab_ami_m3" in locals(): ctx["tabel_stab_ami_m3"] = tabel_stab_ami_m3
    if "v" in locals(): ctx["v"] = v
    return ctx


def m3_analisis_keputusan_dan_profil(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M3 18.1 (bagian 1): keputusan peningkatan, H4-H6, 6Q, & centroid terbaik."""
    OUT_DIR_M3 = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR_M3"])
    OUT_DIR_M3.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR_M3"] = OUT_DIR_M3
    AMBANG_ARI_SUBSAMPEL = ctx["AMBANG_ARI_SUBSAMPEL"]
    AMBANG_SELISIH_SIL = ctx["AMBANG_SELISIH_SIL"]
    HIPOTESIS_M3 = ctx["HIPOTESIS_M3"]
    LAB_M3_TRAIN = ctx["LAB_M3_TRAIN"]
    X_M3_TRAIN = ctx["X_M3_TRAIN"]
    tabel_m3_angka = ctx["tabel_m3_angka"]
    tabel_sens_imp = ctx["tabel_sens_imp"]
    tabel_stab_ami_m3 = ctx["tabel_stab_ami_m3"]
    vif_C = ctx["vif_C"]
    vif_D = ctx["vif_D"]
    vif_orig = ctx["vif_orig"]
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
    if "X_best_s" in locals(): ctx["X_best_s"] = X_best_s
    if "ari_imp_km2" in locals(): ctx["ari_imp_km2"] = ari_imp_km2
    if "ari_imp_km3" in locals(): ctx["ari_imp_km3"] = ari_imp_km3
    if "cen_best" in locals(): ctx["cen_best"] = cen_best
    if "d_sil_B" in locals(): ctx["d_sil_B"] = d_sil_B
    if "d_sil_C" in locals(): ctx["d_sil_C"] = d_sil_C
    if "d_sil_D" in locals(): ctx["d_sil_D"] = d_sil_D
    if "exp_best" in locals(): ctx["exp_best"] = exp_best
    if "gabung_m3" in locals(): ctx["gabung_m3"] = gabung_m3
    if "h" in locals(): ctx["h"] = h
    if "h4_ok" in locals(): ctx["h4_ok"] = h4_ok
    if "h5_all" in locals(): ctx["h5_all"] = h5_all
    if "h5_ok" in locals(): ctx["h5_ok"] = h5_ok
    if "h6_ok" in locals(): ctx["h6_ok"] = h6_ok
    if "keputusan_rows" in locals(): ctx["keputusan_rows"] = keputusan_rows
    if "konsisten_n" in locals(): ctx["konsisten_n"] = konsisten_n
    if "lab_best" in locals(): ctx["lab_best"] = lab_best
    if "layak_m3" in locals(): ctx["layak_m3"] = layak_m3
    if "mod_best" in locals(): ctx["mod_best"] = mod_best
    if "n_fitur_A" in locals(): ctx["n_fitur_A"] = n_fitur_A
    if "n_fitur_B" in locals(): ctx["n_fitur_B"] = n_fitur_B
    if "n_fitur_C" in locals(): ctx["n_fitur_C"] = n_fitur_C
    if "n_fitur_D" in locals(): ctx["n_fitur_D"] = n_fitur_D
    if "n_ok" in locals(): ctx["n_ok"] = n_ok
    if "nama_exp" in locals(): ctx["nama_exp"] = nama_exp
    if "nama_mod" in locals(): ctx["nama_mod"] = nama_mod
    if "par_A" in locals(): ctx["par_A"] = par_A
    if "par_C" in locals(): ctx["par_C"] = par_C
    if "par_D" in locals(): ctx["par_D"] = par_D
    if "r" in locals(): ctx["r"] = r
    if "ref_a" in locals(): ctx["ref_a"] = ref_a
    if "sa" in locals(): ctx["sa"] = sa
    if "sb" in locals(): ctx["sb"] = sb
    if "sc" in locals(): ctx["sc"] = sc
    if "sd" in locals(): ctx["sd"] = sd
    if "status" in locals(): ctx["status"] = status
    if "sub" in locals(): ctx["sub"] = sub
    if "sub_A" in locals(): ctx["sub_A"] = sub_A
    if "sub_B" in locals(): ctx["sub_B"] = sub_B
    if "sub_C" in locals(): ctx["sub_C"] = sub_C
    if "sub_CD" in locals(): ctx["sub_CD"] = sub_CD
    if "sub_D" in locals(): ctx["sub_D"] = sub_D
    if "tabel_6q_m3" in locals(): ctx["tabel_6q_m3"] = tabel_6q_m3
    if "tabel_hip_m3" in locals(): ctx["tabel_hip_m3"] = tabel_hip_m3
    if "tabel_keputusan_m3" in locals(): ctx["tabel_keputusan_m3"] = tabel_keputusan_m3
    if "terbaik_m3" in locals(): ctx["terbaik_m3"] = terbaik_m3
    return ctx


def m3_catat_exp25(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M3 18.1 (bagian 2): catat log EXP-25."""
    OUT_DIR_M3 = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR_M3"])
    OUT_DIR_M3.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR_M3"] = OUT_DIR_M3
    HIPOTESIS_M3 = ctx["HIPOTESIS_M3"]
    catat_m3 = ctx["catat_m3"]
    exp_best = ctx["exp_best"]
    mod_best = ctx["mod_best"]
    terbaik_m3 = ctx["terbaik_m3"]
    catat_m3(
        "EXP-25",
        "Model Improvement Decision & Verdik Hipotesis M3",
        "4 syarat keputusan pra-registrasi vs Exp A; verdik H4, H5, H6; ringkasan 6 pertanyaan M3",
        f"Terbaik stabil: {mod_best} pada {exp_best} (Sil CV {terbaik_m3['sil_mean']:.3f}, DB {terbaik_m3['db_mean']:.3f}, "
        f"ARI sub {terbaik_m3['ARI_sub_mean']:.3f}, n_fitur {terbaik_m3['n_fitur']:.1f}, Params {int(round(terbaik_m3['n_params']))}); "
        f"H4={HIPOTESIS_M3['H4']['verdik']}, H5={HIPOTESIS_M3['H5']['verdik']}, H6={HIPOTESIS_M3['H6']['verdik']}",
        "18.1"
    )
    return ctx


def m3_dokumentasi_dan_arsip(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M3 18.2: m3_konfigurasi.json, log M3, & arsip (EXP-26)."""
    OUT_DIR_M3 = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR_M3"])
    OUT_DIR_M3.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR_M3"] = OUT_DIR_M3
    AMBANG_ARI_SUBSAMPEL = ctx["AMBANG_ARI_SUBSAMPEL"]
    AMBANG_SELISIH_SIL = ctx["AMBANG_SELISIH_SIL"]
    DEVIASI_M3 = ctx["DEVIASI_M3"]
    LOG_M3 = ctx["LOG_M3"]
    N_REPEATS_PERM = ctx["N_REPEATS_PERM"]
    VERSI = ctx["VERSI"]
    catat_m3 = ctx["catat_m3"]
    df = ctx["df"]
    dfp = ctx["dfp"]
    idx_test = ctx["idx_test"]
    idx_train = ctx["idx_train"]
    sel_C_tr = ctx["sel_C_tr"]
    sel_D_tr = ctx["sel_D_tr"]
    terbaik_m3 = ctx["terbaik_m3"]
    konfig_m3 = {
        "milestone": "Milestone 3 (Pertemuan 10) — Feature Analysis, Feature Engineering, and Feature Selection",
        "versi_pustaka": VERSI,
        "data": {
            "baris_mentah": int(df.shape[0]),
            "baris_bersih": int(len(dfp)),
            "n_train": int(len(idx_train)),
            "n_test_tidak_dipakai": int(len(idx_test)),
            "split_beku": "baseline_split_istat.csv (run_ML.zip)",
            "fold_beku": "baseline_folds_istat.csv (run_ML.zip)",
        },
        "fitur": {
            "Exp A (Original)": FITUR_ORIG_M3,
            "Exp B (Engineered)": FITUR_ENG_ALL,
            "fitur_engineered_baru": FITUR_ENG_BARU,
            "Exp C (Selected, data latih)": sel_C_tr.selected_features_,
            "Exp D (Eng + Selected, data latih)": sel_D_tr.selected_features_,
        },
        "parameter_seleksi": {
            "var_thresh_minmax": VAR_THRESH_MINMAX,
            "corr_thresh_C": CORR_THRESH_C,
            "corr_thresh_D": CORR_THRESH_D,
            "top_k_C": TOP_K_C,
            "top_k_D": TOP_K_D,
            "n_repeats_permutation": N_REPEATS_PERM,
        },
        "model_kandidat_P10": {n: {"kelas": cls.__name__, "params": kw} for n, (cls, kw) in MODEL_P10.items()},
        "aturan_keputusan": {
            "ambang_selisih_silhouette": AMBANG_SELISIH_SIL,
            "ambang_ARI_subsampel": AMBANG_ARI_SUBSAMPEL,
            "syarat_ukuran_min_persen": SYARAT_UKURAN_MIN,
        },
        "konfigurasi_terbaik_stabil": {
            "model": str(terbaik_m3["Model"]),
            "kondisi_fitur": str(terbaik_m3["Kondisi Fitur"]),
            "n_fitur": float(terbaik_m3["n_fitur"]),
            "n_params": int(round(terbaik_m3["n_params"])),
            "silhouette_cv": round(float(terbaik_m3["sil_mean"]), 4),
            "davies_bouldin_cv": round(float(terbaik_m3["db_mean"]), 4),
            "ari_subsampel": round(float(terbaik_m3["ARI_sub_mean"]), 4),
        },
    }
    (OUT_DIR_M3 / "m3_konfigurasi.json").write_text(json.dumps(konfig_m3, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR_M3 / "m3_deviasi.txt").write_text(
        "DEVIASI MILESTONE 3:\n" + ("\n".join(DEVIASI_M3) if DEVIASI_M3 else "- tidak ada"),
        encoding="utf-8"
    )

    req_lines_m3 = [
        "# Dihasilkan otomatis oleh ML_final_M2_M3_revisi.ipynb (Bagian 18.2)",
        f"# Python {VERSI['python']} | scikit-learn >= 1.3 diperlukan untuk HDBSCAN",
        f"numpy=={VERSI['numpy']}",
        f"pandas=={VERSI['pandas']}",
        f"scipy=={VERSI['scipy']}",
        f"scikit-learn=={VERSI['scikit-learn']}",
        f"matplotlib=={VERSI['matplotlib']}",
        f"seaborn=={VERSI['seaborn']}",
    ]
    Path("requirements.txt").write_text("\n".join(req_lines_m3) + "\n", encoding="utf-8")
    (OUT_DIR_M3 / "requirements.txt").write_text("\n".join(req_lines_m3) + "\n", encoding="utf-8")

    catat_m3(
        "EXP-26",
        "Dokumentasi konfigurasi, log eksperimen, dan arsip keluaran M3",
        "m3_konfigurasi.json, m3_log_eksperimen.csv, requirements.txt, hasil_output_m3.zip",
        f"{len(list(OUT_DIR_M3.rglob('*')))} artefak keluaran tersimpan di {OUT_DIR_M3}/",
        "18.2"
    )

    RENCANA_M3 = {
        "EXP-19": ("Pemeriksaan reproduksi acuan M1 & M2", "13.2"),
        "EXP-20": ("Feature Analysis 11 fitur original", "14.1–14.4"),
        "EXP-21": ("Feature Engineering 4 fitur domain", "15"),
        "EXP-22": ("Feature Selection Unsupervised Anti-Leakage", "16"),
        "EXP-23": ("Comparative Feature Experimentation (Exp A–D)", "17.1"),
        "EXP-24": ("Stabilitas ARI dan pemeriksaan eksternal AMI", "17.2"),
        "EXP-25": ("Model Improvement Decision & Verdik Hipotesis M3", "18.1"),
        "EXP-26": ("Dokumentasi konfigurasi dan penyimpanan M3", "18.2"),
    }
    baris_log_m3 = [
        LOG_M3.get(id_, {"ID": id_, "Eksperimen": nm, "Konfigurasi utama": "-", "Hasil utama": "-",
                         "Bagian notebook": bg, "Status": "Belum dijalankan", "Catatan": ""})
        for id_, (nm, bg) in RENCANA_M3.items()
    ]
    log_m3_df = pd.DataFrame(baris_log_m3).set_index("ID")
    log_m3_df.to_csv(OUT_DIR_M3 / "m3_log_eksperimen.csv")
    assert (log_m3_df["Status"] == "Selesai").all(), "Ada eksperimen M3 yang belum dijalankan."

    print("=== Log Eksperimen Milestone 3 (EXP-19 sampai EXP-26) ===")
    print(log_m3_df[["Eksperimen", "Status", "Hasil utama", "Bagian notebook"]].to_string())

    print(f"\nDaftar berkas keluaran di {OUT_DIR_M3}/:")
    for p in sorted(OUT_DIR_M3.rglob("*")):
        if p.is_file():
            print(" ", p.as_posix())

    # Kemas seluruh hasil Milestone 3 (+ M2 & ref_M1 bila ada) ke ZIP agar mudah diunduh dari Colab
    zip_out_path = OUT_DIR_M3 / "hasil_output_m3.zip"
    with zipfile.ZipFile(zip_out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder in [OUT_DIR_M3, Path("m2_output"), Path("ref_M1")]:
            if folder.exists():
                for p in sorted(folder.rglob("*")):
                    if p.is_file():
                        zf.write(p, p.as_posix())
        if Path("requirements.txt").exists():
            zf.write("requirements.txt", "requirements.txt")

    print(f"\nArsip lengkap berhasil dibuat: {zip_out_path.resolve()}")
    print("Selesai! Seluruh angka aktual pada m3_output/ siap disalin ke Laporan Milestone 3.")
    if "RENCANA_M3" in locals(): ctx["RENCANA_M3"] = RENCANA_M3
    if "baris_log_m3" in locals(): ctx["baris_log_m3"] = baris_log_m3
    if "folder" in locals(): ctx["folder"] = folder
    if "konfig_m3" in locals(): ctx["konfig_m3"] = konfig_m3
    if "log_m3_df" in locals(): ctx["log_m3_df"] = log_m3_df
    if "p" in locals(): ctx["p"] = p
    if "req_lines_m3" in locals(): ctx["req_lines_m3"] = req_lines_m3
    if "zf" in locals(): ctx["zf"] = zf
    if "zip_out_path" in locals(): ctx["zip_out_path"] = zip_out_path
    return ctx


def m4_cache_dan_reproduksi(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M4 19.2: cache 5-fold 7D & gerbang reproduksi M3 (EXP-27)."""
    OUT_DIR_M4 = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR_M4"])
    OUT_DIR_M4.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR_M4"] = OUT_DIR_M4
    K_UJI_M4 = ctx["K_UJI_M4"]
    REF_M3_EXPC = ctx["REF_M3_EXPC"]
    X_pre = ctx["X_pre"]
    catat_m4 = ctx["catat_m4"]
    fold_id = ctx["fold_id"]
    idx_train = ctx["idx_train"]
    meta = ctx["meta"]
    # Bangun 5 fold basis Exp C (anti-leakage: preprocess + seleksi fitur di-fit HANYA pada 4 fold latih)
    FOLDS_M4_7D = {}
    for f in range(N_FOLD):
        i_va = fold_id.index[fold_id == f]
        i_tr = fold_id.index[fold_id != f]
        pp_f = PraprosesSampahM3(mode_fe=False).fit(X_pre.loc[i_tr], meta)
        Xtr_11 = pp_f.transform(X_pre.loc[i_tr], meta)
        Xva_11 = pp_f.transform(X_pre.loc[i_va], meta)
        sel_f  = SelektorFiturUnsupervised(var_thresh=0.01, corr_thresh=0.55, top_k=7, seed=SEED).fit(Xtr_11)
        cols_f = list(sel_f.selected_features_)
        assert cols_f == FITUR_M3_TERPILIH, f"Fold {f+1} fitur berbeda: {cols_f}"
        FOLDS_M4_7D[f] = {
            "i_tr": i_tr, "i_va": i_va, "cols": cols_f,
            "Xtr": Xtr_11[cols_f].copy(),
            "Xva": Xva_11[cols_f].copy(),
        }

    # Data latih penuh 7 fitur terpilih (hanya dari N_train = 3.450; untuk stabilitas ARI, AMI, & profil centroid)
    pp_m4_tr = PraprosesSampahM3(mode_fe=False).fit(X_pre.loc[idx_train], meta)
    X_train_7D_imp = pp_m4_tr.impute_dan_fe(X_pre.loc[idx_train], meta)[FITUR_M3_TERPILIH].copy()
    X_train_7D_s   = pp_m4_tr.transform(X_pre.loc[idx_train], meta)[FITUR_M3_TERPILIH].copy()

    # Verifikasi reproduksi Experiment A (Previous Best M3: K-Means k=2 & pembanding k=3 pada Selected 7D)
    REPRO_M4 = {}
    for k_cek in K_UJI_M4:
        nama_cek = f"K-Means (k={k_cek})"
        baris_cek = []
        for f in range(N_FOLD):
            Xtr, Xva = FOLDS_M4_7D[f]["Xtr"], FOLDS_M4_7D[f]["Xva"]
            m = KMeansKontrol(k=k_cek).fit(Xtr)
            lab_tr, lab_va = np.asarray(m.labels_), np.asarray(m.predict(Xva))
            met = metrik_kandidat(Xva, lab_va, Xtr, lab_tr)
            baris_cek.append({"fold": f, **met})
        df_cek = pd.DataFrame(baris_cek).set_index("fold")
        REPRO_M4[nama_cek] = df_cek
        assert abs(df_cek["silhouette"].mean() - REF_M3_EXPC[nama_cek]["sil"]) <= 0.0005 + 1e-12, (
            f"Inkonsistensi Sil CV {nama_cek}: {df_cek['silhouette'].mean():.6f} vs {REF_M3_EXPC[nama_cek]['sil']:.6f}"
        )
        assert abs(df_cek["davies_bouldin"].mean() - REF_M3_EXPC[nama_cek]["db"]) <= 0.001 + 1e-12, (
            f"Inkonsistensi DB CV {nama_cek}"
        )
        print(f"OK Reproduksi M3 {nama_cek:15s} @ Exp C (7D) | Sil CV {mean_sd(df_cek['silhouette'])} "
              f"| DB {mean_sd(df_cek['davies_bouldin'])} | %sil<0 {mean_sd(df_cek['% sampel silhouette < 0'])}")

    catat_m4(
        "EXP-27",
        "Pemeriksaan reproduksi acuan Milestone 3 (Previous Best Model P09–P10)",
        "Cache 5-fold anti-leakage (Exp C 7 fitur identik 5/5 fold) + verifikasi K-Means k=2 & k=3",
        f"Reproduksi M3 LULUS 100%: KM2 Sil CV {REPRO_M4['K-Means (k=2)']['silhouette'].mean():.3f} (DB {REPRO_M4['K-Means (k=2)']['davies_bouldin'].mean():.3f}); "
        f"KM3 Sil CV {REPRO_M4['K-Means (k=3)']['silhouette'].mean():.3f} (DB {REPRO_M4['K-Means (k=3)']['davies_bouldin'].mean():.3f})",
        "19.2"
    )
    if "FOLDS_M4_7D" in locals(): ctx["FOLDS_M4_7D"] = FOLDS_M4_7D
    if "REPRO_M4" in locals(): ctx["REPRO_M4"] = REPRO_M4
    if "X_train_7D_imp" in locals(): ctx["X_train_7D_imp"] = X_train_7D_imp
    if "X_train_7D_s" in locals(): ctx["X_train_7D_s"] = X_train_7D_s
    if "Xtr" in locals(): ctx["Xtr"] = Xtr
    if "Xtr_11" in locals(): ctx["Xtr_11"] = Xtr_11
    if "Xva" in locals(): ctx["Xva"] = Xva
    if "Xva_11" in locals(): ctx["Xva_11"] = Xva_11
    if "baris_cek" in locals(): ctx["baris_cek"] = baris_cek
    if "cols_f" in locals(): ctx["cols_f"] = cols_f
    if "df_cek" in locals(): ctx["df_cek"] = df_cek
    if "f" in locals(): ctx["f"] = f
    if "i_tr" in locals(): ctx["i_tr"] = i_tr
    if "i_va" in locals(): ctx["i_va"] = i_va
    if "k_cek" in locals(): ctx["k_cek"] = k_cek
    if "lab_tr" in locals(): ctx["lab_tr"] = lab_tr
    if "lab_va" in locals(): ctx["lab_va"] = lab_va
    if "m" in locals(): ctx["m"] = m
    if "met" in locals(): ctx["met"] = met
    if "nama_cek" in locals(): ctx["nama_cek"] = nama_cek
    if "pp_f" in locals(): ctx["pp_f"] = pp_f
    if "pp_m4_tr" in locals(): ctx["pp_m4_tr"] = pp_m4_tr
    if "sel_f" in locals(): ctx["sel_f"] = sel_f
    return ctx


def m4_diagnosa_model(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M4 20.1: diagnosis model saat ini & pola kota perbatasan (EXP-28)."""
    OUT_DIR_M4 = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR_M4"])
    OUT_DIR_M4.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR_M4"] = OUT_DIR_M4
    FOLDS_M4_7D = ctx["FOLDS_M4_7D"]
    REPRO_M4 = ctx["REPRO_M4"]
    X_train_7D_imp = ctx["X_train_7D_imp"]
    X_train_7D_s = ctx["X_train_7D_s"]
    catat_m4 = ctx["catat_m4"]
    idx_train = ctx["idx_train"]
    profil_tr = ctx["profil_tr"]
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

    # 1) Ringkasan kuantitatif 5 poin Diagnose Your Current Model
    km2_best_tr = KMeansKontrol(k=2).fit(X_train_7D_s)
    lab_km2_tr  = urut_ukuran(pd.Series(np.asarray(km2_best_tr.labels_), index=idx_train))
    km3_ref_tr  = KMeansKontrol(k=3).fit(X_train_7D_s)
    lab_km3_tr  = urut_ukuran(pd.Series(np.asarray(km3_ref_tr.labels_), index=idx_train))

    # Kumpulkan skor silhouette out-of-fold (fold validasi) untuk analisis pola kesalahan berulang (sil < 0)
    oof_rows = []
    for f in range(N_FOLD):
        Xtr, Xva = FOLDS_M4_7D[f]["Xtr"], FOLDS_M4_7D[f]["Xva"]
        i_va = FOLDS_M4_7D[f]["i_va"]
        m2 = KMeansKontrol(k=2).fit(Xtr)
        m3 = KMeansKontrol(k=3).fit(Xtr)
        lv2, lv3 = m2.predict(Xva), m3.predict(Xva)
        s2, s3 = silhouette_samples(Xva.values, lv2), silhouette_samples(Xva.values, lv3)
        for idx_i, istat_id in enumerate(i_va):
            oof_rows.append({
                "istat": istat_id,
                "fold": f + 1,
                "sil_km2": float(s2[idx_i]),
                "sil_km3": float(s3[idx_i]),
                "border_km2": int(s2[idx_i] < 0),
                "border_km3": int(s3[idx_i] < 0),
            })
    df_oof_diag = pd.DataFrame(oof_rows).set_index("istat").reindex(idx_train)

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

    catat_m4(
        "EXP-28",
        "Diagnose Your Current Model (M2–M3) & Pola Kesalahan Berulang",
        "Riwayat M1–M3 + audit OOF 5-fold KM2 & KM3 pada Exp C (7D), pola kota perbatasan sil<0, VIF & spektrum PCA",
        f"Kota perbatasan OOF: KM2={n_b2} ({pct_b2:.2f}%), KM3={n_b3} ({pct_b3:.2f}%), irisan={n_overlap_b}; "
        f"VIF maks 7D={vif_7d_max:.2f}; {n_pc_80} PC jelaskan {100*cum_var_7d[n_pc_80-1]:.1f}% varians",
        "20.1"
    )
    if "Xtr" in locals(): ctx["Xtr"] = Xtr
    if "Xva" in locals(): ctx["Xva"] = Xva
    if "ami_geo_km2" in locals(): ctx["ami_geo_km2"] = ami_geo_km2
    if "ami_geo_km3" in locals(): ctx["ami_geo_km3"] = ami_geo_km3
    if "col" in locals(): ctx["col"] = col
    if "corr_7d" in locals(): ctx["corr_7d"] = corr_7d
    if "cum_var_7d" in locals(): ctx["cum_var_7d"] = cum_var_7d
    if "df_oof_diag" in locals(): ctx["df_oof_diag"] = df_oof_diag
    if "dz_kontras_b" in locals(): ctx["dz_kontras_b"] = dz_kontras_b
    if "f" in locals(): ctx["f"] = f
    if "fitur_kontras_b" in locals(): ctx["fitur_kontras_b"] = fitur_kontras_b
    if "geo_b" in locals(): ctx["geo_b"] = geo_b
    if "i_va" in locals(): ctx["i_va"] = i_va
    if "idx_i" in locals(): ctx["idx_i"] = idx_i
    if "istat_id" in locals(): ctx["istat_id"] = istat_id
    if "km2_best_tr" in locals(): ctx["km2_best_tr"] = km2_best_tr
    if "km3_ref_tr" in locals(): ctx["km3_ref_tr"] = km3_ref_tr
    if "lab_km2_tr" in locals(): ctx["lab_km2_tr"] = lab_km2_tr
    if "lab_km3_tr" in locals(): ctx["lab_km3_tr"] = lab_km3_tr
    if "lv2" in locals(): ctx["lv2"] = lv2
    if "lv3" in locals(): ctx["lv3"] = lv3
    if "m2" in locals(): ctx["m2"] = m2
    if "m3" in locals(): ctx["m3"] = m3
    if "m_border" in locals(): ctx["m_border"] = m_border
    if "m_inti" in locals(): ctx["m_inti"] = m_inti
    if "mask_b2" in locals(): ctx["mask_b2"] = mask_b2
    if "med_b_asli" in locals(): ctx["med_b_asli"] = med_b_asli
    if "med_i_asli" in locals(): ctx["med_i_asli"] = med_i_asli
    if "n_b2" in locals(): ctx["n_b2"] = n_b2
    if "n_b3" in locals(): ctx["n_b3"] = n_b3
    if "n_overlap_b" in locals(): ctx["n_overlap_b"] = n_overlap_b
    if "n_pc_80" in locals(): ctx["n_pc_80"] = n_pc_80
    if "oof_rows" in locals(): ctx["oof_rows"] = oof_rows
    if "pca_diag" in locals(): ctx["pca_diag"] = pca_diag
    if "pct_b2" in locals(): ctx["pct_b2"] = pct_b2
    if "pct_b3" in locals(): ctx["pct_b3"] = pct_b3
    if "pola_rows" in locals(): ctx["pola_rows"] = pola_rows
    if "s2" in locals(): ctx["s2"] = s2
    if "s3" in locals(): ctx["s3"] = s3
    if "sd_border" in locals(): ctx["sd_border"] = sd_border
    if "sd_inti" in locals(): ctx["sd_inti"] = sd_inti
    if "tabel_diagnosa_m4" in locals(): ctx["tabel_diagnosa_m4"] = tabel_diagnosa_m4
    if "tabel_pola_perbatasan" in locals(): ctx["tabel_pola_perbatasan"] = tabel_pola_perbatasan
    if "tabel_riwayat_m123" in locals(): ctx["tabel_riwayat_m123"] = tabel_riwayat_m123
    if "vif_7d_max" in locals(): ctx["vif_7d_max"] = vif_7d_max
    return ctx


def m4_uji_antarmuka_dan_dok(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M4 21.1: uji antarmuka 4 representasi x 4 model & dokumentasi."""
    OUT_DIR_M4 = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR_M4"])
    OUT_DIR_M4.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR_M4"] = OUT_DIR_M4
    FOLDS_M4_7D = ctx["FOLDS_M4_7D"]
    K_UJI_M4 = ctx["K_UJI_M4"]
    # Uji antarmuka cepat pada Fold 1 untuk memastikan seluruh kelas & representasi berjalan bersih
    uji_m4 = []
    Xtr_f0, Xva_f0 = FOLDS_M4_7D[0]["Xtr"], FOLDS_M4_7D[0]["Xva"]
    for r_nama, r_mode in REPRESENTASI_M4.items():
        rep = RepresentasiM4(mode=r_mode).fit(Xtr_f0)
        Ztr, Zva = rep.transform(Xtr_f0), rep.transform(Xva_f0)
        assert Ztr.isna().sum().sum() == 0 and Zva.isna().sum().sum() == 0
        for m_nama, m_cls in [("K-Means", KMeansKontrol), *MODEL_LANJUTAN_M4.items()]:
            t0 = time.perf_counter()
            m = m_cls(k=2).fit(Ztr)
            lv = m.predict(Zva)
            dt = time.perf_counter() - t0
            assert len(m.labels_) == len(Ztr) and len(lv) == len(Zva)
            uji_m4.append({
                "Representasi": r_nama, "Model (k=2)": m_nama, "Dimensi": Ztr.shape[1],
                "n_cluster_val": len(np.unique(lv[lv != -1])), "Params": hitung_n_params_m4(m, Ztr.shape[1]),
                "Waktu fold-1 (dtk)": round(dt, 3), "Status": "OK"
            })
    df_uji_m4 = pd.DataFrame(uji_m4)
    print("=== Uji Antarmuka 4 Representasi x 4 Model pada Fold 1 ===")
    print(df_uji_m4.to_string(index=False))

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
    if "Xtr_f0" in locals(): ctx["Xtr_f0"] = Xtr_f0
    if "Xva_f0" in locals(): ctx["Xva_f0"] = Xva_f0
    if "Ztr" in locals(): ctx["Ztr"] = Ztr
    if "Zva" in locals(): ctx["Zva"] = Zva
    if "df_uji_m4" in locals(): ctx["df_uji_m4"] = df_uji_m4
    if "dok_m4" in locals(): ctx["dok_m4"] = dok_m4
    if "dt" in locals(): ctx["dt"] = dt
    if "lv" in locals(): ctx["lv"] = lv
    if "m" in locals(): ctx["m"] = m
    if "m_cls" in locals(): ctx["m_cls"] = m_cls
    if "m_nama" in locals(): ctx["m_nama"] = m_nama
    if "r_mode" in locals(): ctx["r_mode"] = r_mode
    if "r_nama" in locals(): ctx["r_nama"] = r_nama
    if "rep" in locals(): ctx["rep"] = rep
    if "t0" in locals(): ctx["t0"] = t0
    if "uji_m4" in locals(): ctx["uji_m4"] = uji_m4
    return ctx


def m4_inspeksi_representasi(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M4 21.2 (bagian 1): muatan PCA Ortogonal & 4 faktor domain NMF."""
    OUT_DIR_M4 = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR_M4"])
    OUT_DIR_M4.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR_M4"] = OUT_DIR_M4
    X_train_7D_s = ctx["X_train_7D_s"]
    rep_pca_tr = RepresentasiM4(mode="pca_80").fit(X_train_7D_s)
    rep_nmf_tr = RepresentasiM4(mode="nmf_4d").fit(X_train_7D_s)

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
    if "nmf_comp_m4" in locals(): ctx["nmf_comp_m4"] = nmf_comp_m4
    if "pca_load_m4" in locals(): ctx["pca_load_m4"] = pca_load_m4
    if "rep_nmf_tr" in locals(): ctx["rep_nmf_tr"] = rep_nmf_tr
    if "rep_pca_tr" in locals(): ctx["rep_pca_tr"] = rep_pca_tr
    return ctx


def m4_catat_exp29(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M4 21.2 (bagian 2): catat log EXP-29."""
    OUT_DIR_M4 = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR_M4"])
    OUT_DIR_M4.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR_M4"] = OUT_DIR_M4
    catat_m4 = ctx["catat_m4"]
    rep_nmf_tr = ctx["rep_nmf_tr"]
    rep_pca_tr = ctx["rep_pca_tr"]
    catat_m4(
        "EXP-29",
        "Implementasi 3 representasi baru & 3 model clustering lanjutan",
        "Rep B1 (PCA>=80%), Rep B2 (L2-Norm), Rep B3 (NMF 4D); Model: Bisecting K-Means, BIRCH, Bayesian GMM diag",
        f"Uji antarmuka 16 kombinasi fold-1 LULUS 100%; PCA pakai {rep_pca_tr.pca_.n_components_} PC "
        f"({100*rep_pca_tr.pca_.explained_variance_ratio_.sum():.1f}% var); NMF 4D err={rep_nmf_tr.nmf_.reconstruction_err_:.3f}",
        "21.1–21.2"
    )
    return ctx


def m4_comparative_experiments(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M4 22.1: Experiment A, B1, B2, C pada 5-fold CV (EXP-30)."""
    OUT_DIR_M4 = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR_M4"])
    OUT_DIR_M4.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR_M4"] = OUT_DIR_M4
    FOLDS_M4_7D = ctx["FOLDS_M4_7D"]
    K_UJI_M4 = ctx["K_UJI_M4"]
    catat_m4 = ctx["catat_m4"]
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


    # Susun daftar eksperimen A & B terlebih dahulu
    EKSPERIMEN_AB = []

    # Experiment A — Previous Best Model (P09–P10)
    for k_ in K_UJI_M4:
        EKSPERIMEN_AB.append(("Exp A: Previous Best", "K-Means", KMeansKontrol, k_, "Rep A: Selected 7D (M3)", "orig_7d"))

    # Experiment B1 — Improved Representations pada K-Means
    for r_nama, r_mode in list(REPRESENTASI_M4.items())[1:]:
        for k_ in K_UJI_M4:
            EKSPERIMEN_AB.append(("Exp B1: Rep Baru + KM", "K-Means", KMeansKontrol, k_, r_nama, r_mode))

    # Experiment B2 — Advanced Models pada Rep A (Selected 7D)
    for m_nama, m_cls in MODEL_LANJUTAN_M4.items():
        for k_ in K_UJI_M4:
            EKSPERIMEN_AB.append(("Exp B2: Model Baru @ 7D", m_nama, m_cls, k_, "Rep A: Selected 7D (M3)", "orig_7d"))

    CV_M4     = {}
    CV_M4_1NN = {}
    SPEC_M4   = {}

    print("Menjalankan Experiment A dan Experiment B (B1 & B2) pada 5-fold CV ...")
    for grup, m_nama, m_cls, k_, r_nama, r_mode in EKSPERIMEN_AB:
        key = (grup, f"{m_nama} (k={k_})", r_nama)
        CV_M4[key]     = cv_m4(m_cls, k=k_, rep_mode=r_mode, pakai_1nn=False)
        CV_M4_1NN[key] = cv_m4(m_cls, k=k_, rep_mode=r_mode, pakai_1nn=True)
        SPEC_M4[key]   = {"grup": grup, "model_nama": m_nama, "model_cls": m_cls, "k": k_, "rep_nama": r_nama, "rep_mode": r_mode}

    # Pilih secara objektif representasi baru terbaik dari Exp B1 (untuk Experiment C)
    # Kriteria: memenuhi klaster terkecil >= 5% pada k=2 & k=3, lalu peringkat Sil_ref_7D tertinggi (rata-rata k=2 & k=3)
    skor_b1 = []
    for r_nama, r_mode in list(REPRESENTASI_M4.items())[1:]:
        cv2 = CV_M4[("Exp B1: Rep Baru + KM", "K-Means (k=2)", r_nama)]
        cv3 = CV_M4[("Exp B1: Rep Baru + KM", "K-Means (k=3)", r_nama)]
        layak = bool(cv2["% cluster terkecil"].mean() >= SYARAT_UKURAN_MIN and cv3["% cluster terkecil"].mean() >= SYARAT_UKURAN_MIN)
        skor_b1.append({
            "rep_nama": r_nama, "rep_mode": r_mode, "layak": layak,
            "sil_ref7_avg": float(np.mean([cv2["sil_ref_7d"].mean(), cv3["sil_ref_7d"].mean()])),
            "sil_aktif_avg": float(np.mean([cv2["silhouette"].mean(), cv3["silhouette"].mean()])),
        })
    df_skor_b1 = pd.DataFrame(skor_b1)
    cand_b1 = df_skor_b1[df_skor_b1["layak"]] if df_skor_b1["layak"].any() else df_skor_b1
    best_rep_row = cand_b1.sort_values(["sil_ref7_avg", "sil_aktif_avg"], ascending=False).iloc[0]
    BEST_REP_B1_NAMA = best_rep_row["rep_nama"]
    BEST_REP_B1_MODE = best_rep_row["rep_mode"]

    print(f"\nRepresentasi baru terbaik dari Exp B1 (berdasarkan Sil_ref_7D & kelayakan): "
          f"{BEST_REP_B1_NAMA} (Sil_ref_7D avg={best_rep_row['sil_ref7_avg']:.3f}, Sil aktif avg={best_rep_row['sil_aktif_avg']:.3f})")
    print(f"Menjalankan Experiment C: 3 Model Lanjutan pada {BEST_REP_B1_NAMA} ...")

    for m_nama, m_cls in MODEL_LANJUTAN_M4.items():
        for k_ in K_UJI_M4:
            key = ("Exp C: Model+Rep Terbaik", f"{m_nama} (k={k_})", BEST_REP_B1_NAMA)
            CV_M4[key]     = cv_m4(m_cls, k=k_, rep_mode=BEST_REP_B1_MODE, pakai_1nn=False)
            CV_M4_1NN[key] = cv_m4(m_cls, k=k_, rep_mode=BEST_REP_B1_MODE, pakai_1nn=True)
            SPEC_M4[key]   = {
                "grup": "Exp C: Model+Rep Terbaik", "model_nama": m_nama, "model_cls": m_cls,
                "k": k_, "rep_nama": BEST_REP_B1_NAMA, "rep_mode": BEST_REP_B1_MODE
            }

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

    catat_m4(
        "EXP-30",
        "Comparative Experimentation: Experiment A, B (B1 & B2), dan C",
        f"{len(CV_M4)} konfigurasi x 5-fold CV + 1-NN seragam + Sil_ref_7D; Rep terbaik Exp B1: {BEST_REP_B1_NAMA}",
        f"Selesai ({len(CV_M4)*N_FOLD} pelatihan CV + {len(CV_M4)*N_FOLD} evaluasi 1-NN); "
        f"Sil CV maks={tabel_m4_angka['sil_mean'].max():.3f}, Sil_ref_7D maks={tabel_m4_angka['sil_ref7_mean'].max():.3f}",
        "22.1"
    )
    if "BEST_REP_B1_MODE" in locals(): ctx["BEST_REP_B1_MODE"] = BEST_REP_B1_MODE
    if "BEST_REP_B1_NAMA" in locals(): ctx["BEST_REP_B1_NAMA"] = BEST_REP_B1_NAMA
    if "CV_M4" in locals(): ctx["CV_M4"] = CV_M4
    if "CV_M4_1NN" in locals(): ctx["CV_M4_1NN"] = CV_M4_1NN
    if "EKSPERIMEN_AB" in locals(): ctx["EKSPERIMEN_AB"] = EKSPERIMEN_AB
    if "SPEC_M4" in locals(): ctx["SPEC_M4"] = SPEC_M4
    if "best_rep_row" in locals(): ctx["best_rep_row"] = best_rep_row
    if "cand_b1" in locals(): ctx["cand_b1"] = cand_b1
    if "cv" in locals(): ctx["cv"] = cv
    if "cv1" in locals(): ctx["cv1"] = cv1
    if "cv2" in locals(): ctx["cv2"] = cv2
    if "cv3" in locals(): ctx["cv3"] = cv3
    if "cv_a" in locals(): ctx["cv_a"] = cv_a
    if "cv_a_1" in locals(): ctx["cv_a_1"] = cv_a_1
    if "cv_bgmm2_7d" in locals(): ctx["cv_bgmm2_7d"] = cv_bgmm2_7d
    if "cv_m4" in locals(): ctx["cv_m4"] = cv_m4
    if "d_db" in locals(): ctx["d_db"] = d_db
    if "d_neg" in locals(): ctx["d_neg"] = d_neg
    if "d_ref7" in locals(): ctx["d_ref7"] = d_ref7
    if "d_sil" in locals(): ctx["d_sil"] = d_sil
    if "df_skor_b1" in locals(): ctx["df_skor_b1"] = df_skor_b1
    if "diff_m4" in locals(): ctx["diff_m4"] = diff_m4
    if "grup" in locals(): ctx["grup"] = grup
    if "i" in locals(): ctx["i"] = i
    if "is_expA" in locals(): ctx["is_expA"] = is_expA
    if "k_" in locals(): ctx["k_"] = k_
    if "key" in locals(): ctx["key"] = key
    if "layak" in locals(): ctx["layak"] = layak
    if "m_cls" in locals(): ctx["m_cls"] = m_cls
    if "m_nama" in locals(): ctx["m_nama"] = m_nama
    if "n_pos" in locals(): ctx["n_pos"] = n_pos
    if "n_pos7" in locals(): ctx["n_pos7"] = n_pos7
    if "pf_m4" in locals(): ctx["pf_m4"] = pf_m4
    if "r_df" in locals(): ctx["r_df"] = r_df
    if "r_mode" in locals(): ctx["r_mode"] = r_mode
    if "r_nama" in locals(): ctx["r_nama"] = r_nama
    if "r_pf" in locals(): ctx["r_pf"] = r_pf
    if "row_num" in locals(): ctx["row_num"] = row_num
    if "rows_angka_m4" in locals(): ctx["rows_angka_m4"] = rows_angka_m4
    if "rows_tampil_m4" in locals(): ctx["rows_tampil_m4"] = rows_tampil_m4
    if "skor_b1" in locals(): ctx["skor_b1"] = skor_b1
    if "sp" in locals(): ctx["sp"] = sp
    if "tabel_m4_angka" in locals(): ctx["tabel_m4_angka"] = tabel_m4_angka
    if "tabel_m4_tampil" in locals(): ctx["tabel_m4_tampil"] = tabel_m4_tampil
    return ctx


def m4_stabilitas_dan_ami(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M4 22.2: stabilitas ARI, ARI vs Exp A, & AMI (EXP-31)."""
    OUT_DIR_M4 = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR_M4"])
    OUT_DIR_M4.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR_M4"] = OUT_DIR_M4
    K_UJI_M4 = ctx["K_UJI_M4"]
    SPEC_M4 = ctx["SPEC_M4"]
    X_train_7D_s = ctx["X_train_7D_s"]
    catat_m4 = ctx["catat_m4"]
    idx_train = ctx["idx_train"]
    profil_tr = ctx["profil_tr"]
    stab_m4_rows = []
    LAB_M4_TRAIN = {}
    Z_M4_TRAIN   = {}

    # Siapkan matriks representasi pada data latih penuh (N = 3.450)
    for r_nama, r_mode in REPRESENTASI_M4.items():
        rep_full = RepresentasiM4(mode=r_mode).fit(X_train_7D_s)
        Z_M4_TRAIN[r_nama] = rep_full.transform(X_train_7D_s)

    # Latih & simpan label acuan Experiment A terlebih dahulu untuk perhitungan ARI_vs_ExpA
    for k_ in K_UJI_M4:
        key_a = ("Exp A: Previous Best", f"K-Means (k={k_})", "Rep A: Selected 7D (M3)")
        m_a = KMeansKontrol(k=k_).fit(Z_M4_TRAIN["Rep A: Selected 7D (M3)"])
        LAB_M4_TRAIN[key_a] = urut_ukuran(pd.Series(np.asarray(m_a.labels_), index=idx_train))

    print(f"Menghitung stabilitas ARI (20 seed & 20 subsampel 80%) dan AMI untuk {len(SPEC_M4)} konfigurasi ...")
    for key, sp in SPEC_M4.items():
        Z_full = Z_M4_TRAIN[sp["rep_nama"]]
        cls, k_ = sp["model_cls"], sp["k"]

        ref_m = cls(k=k_).fit(Z_full)
        lab_ref = urut_ukuran(pd.Series(np.asarray(ref_m.labels_), index=idx_train))
        LAB_M4_TRAIN[key] = lab_ref

        # 20 seed (khusus model stokastik; deterministik seperti BIRCH -> 1.000)
        if cls in SEED_MODEL_M4:
            ari_sd = []
            for s in range(1000, 1020):
                ms = cls(k=k_, seed=s).fit(Z_full)
                ari_sd.append(adjusted_rand_score(lab_ref.values, np.asarray(ms.labels_)))
            ari_sd_mean, ari_sd_min = float(np.mean(ari_sd)), float(np.min(ari_sd))
        else:
            ari_sd_mean, ari_sd_min = 1.0, 1.0

        # 20 subsampel 80%
        rng_ = np.random.default_rng(SEED)
        ari_sb, min_pct_sb = [], []
        for _ in range(20):
            pilih = rng_.choice(len(Z_full), size=int(0.8 * len(Z_full)), replace=False)
            msub = cls(k=k_).fit(Z_full.iloc[pilih])
            ari_sb.append(adjusted_rand_score(lab_ref.values, np.asarray(msub.predict(Z_full))))
            lb_s = np.asarray(msub.labels_)
            lb_s = lb_s[lb_s != -1]
            if len(lb_s) > 0:
                _, cnt = np.unique(lb_s, return_counts=True)
                min_pct_sb.append(100.0 * cnt.min() / len(lb_s))
            else:
                min_pct_sb.append(0.0)

        # ARI terhadap Experiment A pada k yang sama
        lab_expA = LAB_M4_TRAIN[("Exp A: Previous Best", f"K-Means (k={k_})", "Rep A: Selected 7D (M3)")]
        ari_vs_A = float(adjusted_rand_score(lab_expA.values, lab_ref.values))

        # AMI eksternal & artefak
        ami_d = {}
        for v in ["geo", "region_impute", "d_fee", "urb_rev", "size_class", "gap_flag", "flag_imputasi"]:
            ada = profil_tr[v].notna()
            ami_d[f"AMI_{v}"] = float(adjusted_mutual_info_score(profil_tr.loc[ada, v].astype(str), lab_ref[ada]))

        stab_m4_rows.append({
            "Grup": sp["grup"],
            "Model": f"{sp['model_nama']} (k={k_})",
            "Representasi": sp["rep_nama"],
            "k": k_,
            "ARI_seed_mean": ari_sd_mean,
            "ARI_seed_min": ari_sd_min,
            "ARI_sub_mean": float(np.mean(ari_sb)),
            "ARI_sub_min": float(np.min(ari_sb)),
            "Pct_terkecil_min": float(np.min(min_pct_sb)),
            "ARI_vs_ExpA": ari_vs_A,
            **ami_d,
        })

    tabel_stab_ami_m4 = pd.DataFrame(stab_m4_rows)
    tabel_stab_ami_m4.to_csv(OUT_DIR_M4 / "m4_stabilitas_dan_ami.csv", index=False)

    kol_ringkas_stab = [
        "Grup", "Model", "Representasi", "ARI_seed_mean", "ARI_sub_mean", "ARI_sub_min",
        "ARI_vs_ExpA", "AMI_geo", "AMI_d_fee", "AMI_gap_flag", "AMI_flag_imputasi"
    ]
    print("=== Stabilitas ARI (20 Seed & 20 Subsampel 80%), ARI vs Exp A, dan AMI Eksternal/Artefak ===")
    print(tabel_stab_ami_m4[kol_ringkas_stab].round(3).to_string(index=False))

    catat_m4(
        "EXP-31",
        "Stabilitas ARI dan pemeriksaan eksternal/artefak AMI lintas Experiment A–C",
        "20 seed + 20 subsampel 80% + ARI vs Exp A + AMI eksternal/artefak pada seluruh konfigurasi M4",
        f"ARI subsampel rentang [{tabel_stab_ami_m4['ARI_sub_mean'].min():.3f}, {tabel_stab_ami_m4['ARI_sub_mean'].max():.3f}]; "
        f"AMI gap_flag maks={tabel_stab_ami_m4['AMI_gap_flag'].max():.3f}; "
        f"AMI flag_imputasi maks={tabel_stab_ami_m4['AMI_flag_imputasi'].max():.3f}",
        "22.2"
    )
    if "LAB_M4_TRAIN" in locals(): ctx["LAB_M4_TRAIN"] = LAB_M4_TRAIN
    if "Z_M4_TRAIN" in locals(): ctx["Z_M4_TRAIN"] = Z_M4_TRAIN
    if "Z_full" in locals(): ctx["Z_full"] = Z_full
    if "ada" in locals(): ctx["ada"] = ada
    if "ami_d" in locals(): ctx["ami_d"] = ami_d
    if "ari_sb" in locals(): ctx["ari_sb"] = ari_sb
    if "ari_sd" in locals(): ctx["ari_sd"] = ari_sd
    if "ari_sd_mean" in locals(): ctx["ari_sd_mean"] = ari_sd_mean
    if "ari_sd_min" in locals(): ctx["ari_sd_min"] = ari_sd_min
    if "ari_vs_A" in locals(): ctx["ari_vs_A"] = ari_vs_A
    if "cls" in locals(): ctx["cls"] = cls
    if "cnt" in locals(): ctx["cnt"] = cnt
    if "k_" in locals(): ctx["k_"] = k_
    if "key" in locals(): ctx["key"] = key
    if "key_a" in locals(): ctx["key_a"] = key_a
    if "kol_ringkas_stab" in locals(): ctx["kol_ringkas_stab"] = kol_ringkas_stab
    if "lab_expA" in locals(): ctx["lab_expA"] = lab_expA
    if "lab_ref" in locals(): ctx["lab_ref"] = lab_ref
    if "lb_s" in locals(): ctx["lb_s"] = lb_s
    if "m_a" in locals(): ctx["m_a"] = m_a
    if "min_pct_sb" in locals(): ctx["min_pct_sb"] = min_pct_sb
    if "ms" in locals(): ctx["ms"] = ms
    if "msub" in locals(): ctx["msub"] = msub
    if "pilih" in locals(): ctx["pilih"] = pilih
    if "r_mode" in locals(): ctx["r_mode"] = r_mode
    if "r_nama" in locals(): ctx["r_nama"] = r_nama
    if "ref_m" in locals(): ctx["ref_m"] = ref_m
    if "rep_full" in locals(): ctx["rep_full"] = rep_full
    if "rng_" in locals(): ctx["rng_"] = rng_
    if "s" in locals(): ctx["s"] = s
    if "sp" in locals(): ctx["sp"] = sp
    if "stab_m4_rows" in locals(): ctx["stab_m4_rows"] = stab_m4_rows
    if "tabel_stab_ami_m4" in locals(): ctx["tabel_stab_ami_m4"] = tabel_stab_ami_m4
    if "v" in locals(): ctx["v"] = v
    return ctx


def m4_analisis_dan_profil_finalis(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M4 23.1 (bagian 1): keputusan M4, H7-H9, 6Q, & profil finalis P12."""
    OUT_DIR_M4 = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR_M4"])
    OUT_DIR_M4.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR_M4"] = OUT_DIR_M4
    AMBANG_AMI_ARTEFAK = ctx["AMBANG_AMI_ARTEFAK"]
    AMBANG_ARI_SUBSAMPEL = ctx["AMBANG_ARI_SUBSAMPEL"]
    AMBANG_SELISIH_SIL = ctx["AMBANG_SELISIH_SIL"]
    BEST_REP_B1_NAMA = ctx["BEST_REP_B1_NAMA"]
    HIPOTESIS_M4 = ctx["HIPOTESIS_M4"]
    LAB_M4_TRAIN = ctx["LAB_M4_TRAIN"]
    X_train_7D_imp = ctx["X_train_7D_imp"]
    X_train_7D_s = ctx["X_train_7D_s"]
    catat_m4 = ctx["catat_m4"]
    gabung_m4 = ctx["gabung_m4"]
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

    catat_m4(
        "EXP-32",
        "Evaluasi aturan keputusan M4, verdik hipotesis H7–H9, dan 6 pertanyaan wajib",
        "4 syarat pra-registrasi vs Exp A; H7, H8, H9; ringkasan kuantitatif 6 pertanyaan Slide 5",
        f"Lulus 4/4 syarat={konsisten_m4}/{len(tabel_keputusan_m4)}; H7={HIPOTESIS_M4['H7']['verdik']}, "
        f"H8={HIPOTESIS_M4['H8']['verdik']}, H9={HIPOTESIS_M4['H9']['verdik']}; "
        f"Finalis P12: {finalis_utama['Model']} @ {finalis_utama['Representasi']}",
        "23.1"
    )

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

    cen_fin_z, med_fin_asli = simpan_profil_m4(finalis_utama, "finalis")
    cen_k3_z, med_k3_asli   = simpan_profil_m4(finalis_k3, "pembanding_k3")

    print(f"\n=== Profil Finalis Rekomendasi P12: {finalis_utama['Model']} @ {finalis_utama['Representasi']} ===")
    print("Centroid (z-score pada 7 fitur Exp C):")
    print(cen_fin_z.round(2).to_string())
    print("\nMedian Satuan Asli (EUR/jiwa, kg/jiwa, %):")
    print(med_fin_asli.round(2).to_string())

    print(f"\n=== Profil Pembanding k=3 untuk P12: {finalis_k3['Model']} @ {finalis_k3['Representasi']} ===")
    print(med_k3_asli.round(2).to_string())
    if "best_B1" in locals(): ctx["best_B1"] = best_B1
    if "best_B2" in locals(): ctx["best_B2"] = best_B2
    if "best_C" in locals(): ctx["best_C"] = best_C
    if "cen_fin_z" in locals(): ctx["cen_fin_z"] = cen_fin_z
    if "cen_k3_z" in locals(): ctx["cen_k3_z"] = cen_k3_z
    if "finalis_k2" in locals(): ctx["finalis_k2"] = finalis_k2
    if "finalis_k3" in locals(): ctx["finalis_k3"] = finalis_k3
    if "finalis_utama" in locals(): ctx["finalis_utama"] = finalis_utama
    if "h" in locals(): ctx["h"] = h
    if "h7_full" in locals(): ctx["h7_full"] = h7_full
    if "h7_part" in locals(): ctx["h7_part"] = h7_part
    if "h8_full" in locals(): ctx["h8_full"] = h8_full
    if "h8_part" in locals(): ctx["h8_part"] = h8_part
    if "h9_all" in locals(): ctx["h9_all"] = h9_all
    if "h9_ok" in locals(): ctx["h9_ok"] = h9_ok
    if "k_" in locals(): ctx["k_"] = k_
    if "keputusan_m4_rows" in locals(): ctx["keputusan_m4_rows"] = keputusan_m4_rows
    if "konsisten_m4" in locals(): ctx["konsisten_m4"] = konsisten_m4
    if "layak_m4" in locals(): ctx["layak_m4"] = layak_m4
    if "med_fin_asli" in locals(): ctx["med_fin_asli"] = med_fin_asli
    if "med_k3_asli" in locals(): ctx["med_k3_asli"] = med_k3_asli
    if "n_ok" in locals(): ctx["n_ok"] = n_ok
    if "par_B1_avg" in locals(): ctx["par_B1_avg"] = par_B1_avg
    if "par_B2_avg" in locals(): ctx["par_B2_avg"] = par_B2_avg
    if "par_expA_avg" in locals(): ctx["par_expA_avg"] = par_expA_avg
    if "r" in locals(): ctx["r"] = r
    if "ref_a" in locals(): ctx["ref_a"] = ref_a
    if "sa" in locals(): ctx["sa"] = sa
    if "sb" in locals(): ctx["sb"] = sb
    if "sc" in locals(): ctx["sc"] = sc
    if "sd" in locals(): ctx["sd"] = sd
    if "simpan_profil_m4" in locals(): ctx["simpan_profil_m4"] = simpan_profil_m4
    if "status" in locals(): ctx["status"] = status
    if "sub_B1" in locals(): ctx["sub_B1"] = sub_B1
    if "sub_B2" in locals(): ctx["sub_B2"] = sub_B2
    if "sub_C" in locals(): ctx["sub_C"] = sub_C
    if "sub_l_k2" in locals(): ctx["sub_l_k2"] = sub_l_k2
    if "sub_l_k3" in locals(): ctx["sub_l_k3"] = sub_l_k3
    if "tabel_6q_m4" in locals(): ctx["tabel_6q_m4"] = tabel_6q_m4
    if "tabel_hip_m4" in locals(): ctx["tabel_hip_m4"] = tabel_hip_m4
    if "tabel_keputusan_m4" in locals(): ctx["tabel_keputusan_m4"] = tabel_keputusan_m4
    return ctx


def m4_catat_exp33(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M4 23.1 (bagian 2): catat log EXP-33."""
    OUT_DIR_M4 = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR_M4"])
    OUT_DIR_M4.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR_M4"] = OUT_DIR_M4
    catat_m4 = ctx["catat_m4"]
    finalis_utama = ctx["finalis_utama"]
    catat_m4(
        "EXP-33",
        "Profiling Centroid & Satuan Asli Kandidat Finalis Rekomendasi P12",
        f"Finalis utama: {finalis_utama['Model']} @ {finalis_utama['Representasi']} + pembanding k=3 pada N_train=3.450",
        f"Profil z-score & median satuan asli tersimpan; Sil CV={finalis_utama['sil_mean']:.3f}, "
        f"Sil_ref_7D={finalis_utama['sil_ref7_mean']:.3f}, ARI sub={finalis_utama['ARI_sub_mean']:.3f}",
        "23.1"
    )
    return ctx


def m4_dokumentasi_dan_arsip(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M4 24.1: m4_konfigurasi.json, log M4, & arsip (EXP-34)."""
    OUT_DIR_M4 = Path(save_dir) if save_dir is not None else Path(ctx["OUT_DIR_M4"])
    OUT_DIR_M4.mkdir(parents=True, exist_ok=True)
    ctx["OUT_DIR_M4"] = OUT_DIR_M4
    AMBANG_AMI_ARTEFAK = ctx["AMBANG_AMI_ARTEFAK"]
    AMBANG_ARI_SUBSAMPEL = ctx["AMBANG_ARI_SUBSAMPEL"]
    AMBANG_SELISIH_SIL = ctx["AMBANG_SELISIH_SIL"]
    BEST_REP_B1_MODE = ctx["BEST_REP_B1_MODE"]
    BEST_REP_B1_NAMA = ctx["BEST_REP_B1_NAMA"]
    DEVIASI_M4 = ctx["DEVIASI_M4"]
    HIPOTESIS_M4 = ctx["HIPOTESIS_M4"]
    K_UJI_M4 = ctx["K_UJI_M4"]
    LOG_M4 = ctx["LOG_M4"]
    VERSI = ctx["VERSI"]
    catat_m4 = ctx["catat_m4"]
    df = ctx["df"]
    dfp = ctx["dfp"]
    finalis_k3 = ctx["finalis_k3"]
    finalis_utama = ctx["finalis_utama"]
    idx_test = ctx["idx_test"]
    idx_train = ctx["idx_train"]
    konfig_m4 = {
        "milestone": "Milestone 4 (Pertemuan 11) — Advanced Model Development and Domain-Specific Representation",
        "catatan_non_text": "Dataset tabular numerik (bukan teks); NLP konvensional tidak diterapkan. Konsep Pertemuan 11 diadaptasi melalui PCA Ortogonal, L2-Normalized (Cosine), dan NMF non-negatif.",
        "versi_pustaka": VERSI,
        "data": {
            "baris_mentah": int(df.shape[0]),
            "baris_bersih": int(len(dfp)),
            "n_train": int(len(idx_train)),
            "n_test_tidak_dipakai": int(len(idx_test)),
            "split_beku": "baseline_split_istat.csv (run_ML.zip)",
            "fold_beku": "baseline_folds_istat.csv (run_ML.zip)",
        },
        "basis_fitur_m3": FITUR_M3_TERPILIH,
        "representasi_diuji": REPRESENTASI_M4,
        "representasi_terbaik_exp_B1": {"nama": BEST_REP_B1_NAMA, "mode": BEST_REP_B1_MODE},
        "model_diuji": ["K-Means (Acuan M3)", *list(MODEL_LANJUTAN_M4.keys())],
        "rentang_k": K_UJI_M4,
        "parameter_m4": {
            "pca_var_target": PCA_VAR_TARGET_M4,
            "nmf_n_komponen": NMF_N_KOMPONEN_M4,
            "birch_rel_threshold": BIRCH_REL_THRESH_M4,
            "birch_branching_factor": BIRCH_BRANCHING_M4,
            "bgmm_n_init": BGMM_N_INIT_M4,
            "bgmm_max_iter": BGMM_MAX_ITER_M4,
        },
        "aturan_keputusan": {
            "ambang_selisih_silhouette": AMBANG_SELISIH_SIL,
            "ambang_ARI_subsampel": AMBANG_ARI_SUBSAMPEL,
            "syarat_ukuran_min_persen": SYARAT_UKURAN_MIN,
            "ambang_AMI_artefak": AMBANG_AMI_ARTEFAK,
        },
        "hipotesis_m4": {h: v["verdik"] for h, v in HIPOTESIS_M4.items()},
        "rekomendasi_finalis_P12": {
            "grup": str(finalis_utama["Grup"]),
            "model": str(finalis_utama["Model"]),
            "representasi": str(finalis_utama["Representasi"]),
            "n_dimensi": float(finalis_utama["n_dimensi"]),
            "n_params": int(round(finalis_utama["n_params"])),
            "silhouette_cv": round(float(finalis_utama["sil_mean"]), 4),
            "sil_ref_7d_cv": round(float(finalis_utama["sil_ref7_mean"]), 4),
            "davies_bouldin_cv": round(float(finalis_utama["db_mean"]), 4),
            "ari_subsampel": round(float(finalis_utama["ARI_sub_mean"]), 4),
        },
        "pembanding_k3_P12": {
            "grup": str(finalis_k3["Grup"]),
            "model": str(finalis_k3["Model"]),
            "representasi": str(finalis_k3["Representasi"]),
            "silhouette_cv": round(float(finalis_k3["sil_mean"]), 4),
            "sil_ref_7d_cv": round(float(finalis_k3["sil_ref7_mean"]), 4),
            "ari_subsampel": round(float(finalis_k3["ARI_sub_mean"]), 4),
        },
    }
    (OUT_DIR_M4 / "m4_konfigurasi.json").write_text(json.dumps(konfig_m4, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR_M4 / "m4_deviasi.txt").write_text(
        "DEVIASI MILESTONE 4:\n" + ("\n".join(DEVIASI_M4) if DEVIASI_M4 else "- tidak ada"),
        encoding="utf-8"
    )

    req_lines_m4 = [
        "# Dihasilkan otomatis oleh ML_final_M2_M3_M4.ipynb (Bagian 24.1)",
        f"# Python {VERSI['python']} | scikit-learn >= 1.3 diperlukan untuk HDBSCAN & BisectingKMeans",
        f"numpy=={VERSI['numpy']}",
        f"pandas=={VERSI['pandas']}",
        f"scipy=={VERSI['scipy']}",
        f"scikit-learn=={VERSI['scikit-learn']}",
        f"matplotlib=={VERSI['matplotlib']}",
        f"seaborn=={VERSI['seaborn']}",
    ]
    Path("requirements.txt").write_text("\n".join(req_lines_m4) + "\n", encoding="utf-8")
    (OUT_DIR_M4 / "requirements.txt").write_text("\n".join(req_lines_m4) + "\n", encoding="utf-8")

    catat_m4(
        "EXP-34",
        "Dokumentasi konfigurasi, log eksperimen, dan arsip keluaran M4",
        "m4_konfigurasi.json, m4_log_eksperimen.csv, requirements.txt, hasil_output_m4.zip",
        f"{len(list(OUT_DIR_M4.rglob('*')))} artefak keluaran tersimpan di {OUT_DIR_M4}/",
        "24.1"
    )

    RENCANA_M4 = {
        "EXP-27": ("Pemeriksaan reproduksi acuan Milestone 3", "19.2"),
        "EXP-28": ("Diagnose Your Current Model & pola kota perbatasan", "20.1"),
        "EXP-29": ("Implementasi 3 representasi baru & 3 model lanjutan", "21.1–21.2"),
        "EXP-30": ("Comparative Experimentation: Experiment A, B, dan C", "22.1"),
        "EXP-31": ("Stabilitas ARI dan pemeriksaan eksternal/artefak AMI", "22.2"),
        "EXP-32": ("Evaluasi keputusan M4, verdik H7–H9, & 6 pertanyaan wajib", "23.1"),
        "EXP-33": ("Profiling Centroid & Satuan Asli Finalis P12", "23.1"),
        "EXP-34": ("Dokumentasi konfigurasi dan arsip keluaran M4", "24.1"),
    }
    baris_log_m4 = [
        LOG_M4.get(id_, {"ID": id_, "Eksperimen": nm, "Konfigurasi utama": "-", "Hasil utama": "-",
                         "Bagian notebook": bg, "Status": "Belum dijalankan", "Catatan": ""})
        for id_, (nm, bg) in RENCANA_M4.items()
    ]
    log_m4_df = pd.DataFrame(baris_log_m4).set_index("ID")
    log_m4_df.to_csv(OUT_DIR_M4 / "m4_log_eksperimen.csv")
    assert (log_m4_df["Status"] == "Selesai").all(), "Ada eksperimen M4 yang belum dijalankan."

    print("=== Log Eksperimen Milestone 4 (EXP-27 sampai EXP-34) ===")
    print(log_m4_df[["Eksperimen", "Status", "Hasil utama", "Bagian notebook"]].to_string())

    print(f"\nDaftar berkas keluaran di {OUT_DIR_M4}/:")
    for p in sorted(OUT_DIR_M4.rglob("*")):
        if p.is_file():
            print(" ", p.as_posix())

    # Kemas seluruh hasil Milestone 4 (+ M3, M2, ref_M1 bila ada) ke ZIP agar mudah diunduh dari Colab
    zip_out_m4 = OUT_DIR_M4 / "hasil_output_m4.zip"
    with zipfile.ZipFile(zip_out_m4, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder in [OUT_DIR_M4, Path("m3_output"), Path("m2_output"), Path("ref_M1")]:
            if folder.exists():
                for p in sorted(folder.rglob("*")):
                    if p.is_file():
                        zf.write(p, p.as_posix())
        if Path("requirements.txt").exists():
            zf.write("requirements.txt", "requirements.txt")

    print(f"\nArsip lengkap berhasil dibuat: {zip_out_m4.resolve()}")
    print("Tips unduh di Colab: jalankan `from google.colab import files; files.download('hasil_output_m4.zip')` atau klik kanan di panel Files.")
    if "RENCANA_M4" in locals(): ctx["RENCANA_M4"] = RENCANA_M4
    if "baris_log_m4" in locals(): ctx["baris_log_m4"] = baris_log_m4
    if "folder" in locals(): ctx["folder"] = folder
    if "konfig_m4" in locals(): ctx["konfig_m4"] = konfig_m4
    if "log_m4_df" in locals(): ctx["log_m4_df"] = log_m4_df
    if "p" in locals(): ctx["p"] = p
    if "req_lines_m4" in locals(): ctx["req_lines_m4"] = req_lines_m4
    if "zf" in locals(): ctx["zf"] = zf
    if "zip_out_m4" in locals(): ctx["zip_out_m4"] = zip_out_m4
    return ctx


def m5_model_penuh_dan_oof(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M5.3: model data latih penuh, subsampel 80%, & skor out-of-fold."""
    OUT = Path(save_dir) if save_dir is not None else Path(ctx["OUT"])
    OUT.mkdir(parents=True, exist_ok=True)
    ctx["OUT"] = OUT
    AMBANG_PINDAH = ctx["AMBANG_PINDAH"]
    KONFIG = ctx["KONFIG"]
    N = ctx["N"]
    N_SUB = ctx["N_SUB"]
    PrepM5 = ctx["PrepM5"]
    X_pre = ctx["X_pre"]
    Z = ctx["Z"]
    fold_id = ctx["fold_id"]
    idx_train = ctx["idx_train"]
    pct = ctx["pct"]
    samakan = ctx["samakan"]
    PENUH = {}
    for f, k in KONFIG:
        mdl = Finalis(f, k).fit(Z)
        mentah = mdl.label(Z)
        if f == "F1":                                                 # F1: klaster 0 = terbesar
            urut = np.argsort(-np.bincount(mentah, minlength=k))      # urut[baru] = lama
            peta = np.argsort(urut)                                   # peta[lama] = baru
        else:                                                         # finalis lain: ikuti nomor klaster F1
            M = np.zeros((k, k)); np.add.at(M, (mentah, PENUH["F1", k]["lab"]), 1)
            a, b = linear_sum_assignment(-M)
            peta = b[np.argsort(a)]
            urut = np.argsort(peta)
        lab, X, C = peta[mentah], mdl.ruang(Z), mdl.pusat()[urut]
        D = np.linalg.norm(X[:, None, :] - C[None, :, :], axis=2)
        jarak = D[np.arange(N), lab]
        if mdl.jenis == "kmeans":
            ds = np.sort(D, axis=1); yakin = (ds[:, 1] - ds[:, 0]) / ds[:, 1]
        else:
            yakin = mdl.m.predict_proba(X).max(axis=1)
        p95 = pd.Series(jarak).groupby(lab).quantile(0.95)
        outlier = jarak > p95.reindex(lab).values

        rng = np.random.default_rng(SEED)
        pindah, ari_sub = np.zeros(N), []
        for _ in range(N_SUB):
            pilih = rng.choice(N, size=int(0.8 * N), replace=False)
            if mdl.jenis == "kmeans":
                ms = KMeans(n_clusters=k, n_init=N_INIT, random_state=SEED).fit(X[pilih])
            else:
                ms = GaussianMixture(n_components=k, covariance_type="diag", n_init=N_INIT, random_state=SEED).fit(X[pilih])
            ls = ms.predict(X)
            ari_sub.append(adjusted_rand_score(lab, ls))
            pindah += samakan(lab, ls, k) != lab
        PENUH[f, k] = dict(model=mdl, peta=peta, lab=lab, X=X, pusat=C, jarak=jarak, yakin=yakin, outlier=outlier,
                           frek_pindah=pindah / N_SUB, takkonsisten=pindah / N_SUB > AMBANG_PINDAH,
                           ari_sub=float(np.mean(ari_sub)))
        print(f"{f} k={k}: ukuran {np.bincount(lab).tolist()}, ARI subsampel {np.mean(ari_sub):.3f}")

    OOF = {kk: {r: np.full(N, np.nan) for r in ["sendiri", "r11", "r7"]} for kk in KONFIG}
    LAB_OOF = {kk: np.full(N, -1) for kk in KONFIG}
    per_fold = []
    for i in range(N_FOLD):
        tr, va = idx_train[fold_id.values != i], idx_train[fold_id.values == i]
        pos_tr, pos_va = idx_train.get_indexer(tr), idx_train.get_indexer(va)
        pp = PrepM5().fit(X_pre.loc[tr])
        Ztr, Zva = pp.transform(X_pre.loc[tr]), pp.transform(X_pre.loc[va])
        for f, k in KONFIG:
            mdl = Finalis(f, k).fit(Ztr)
            ltr, lva = mdl.label(Ztr), mdl.label(Zva)
            full = PENUH[f, k]["lab"][pos_tr]
            C = np.zeros((k, k)); np.add.at(C, (ltr, full), 1)        # sejajarkan memakai baris latih fold
            a, b = linear_sum_assignment(-C); peta = np.empty(k, dtype=int); peta[a] = b
            lva = peta[lva]
            LAB_OOF[f, k][pos_va] = lva
            ruang = {"sendiri": mdl.ruang(Zva), "r11": Zva.values, "r7": Zva[FITUR7].values}
            baris = dict(finalis=f, k=k, fold=i, db=davies_bouldin_score(ruang["sendiri"], lva))
            for r, Xr in ruang.items():
                s = silhouette_samples(Xr, lva)
                OOF[f, k][r][pos_va] = s
                baris[f"sil_{r}"], baris[f"neg_{r}"] = s.mean(), pct(s < 0)
            per_fold.append(baris)
    per_fold = pd.DataFrame(per_fold)
    per_fold.to_csv(OUT / "m5_skor_per_fold.csv", index=False)
    assert all((v >= 0).all() for v in LAB_OOF.values())
    pd.DataFrame({f"{f}_k{k}": LAB_OOF[f, k] for f, k in KONFIG}, index=idx_train).to_csv(OUT / "m5_label_klaster_oof.csv")
    for kk in KONFIG:
        PENUH[kk]["bermasalah"] = OOF[kk]["sendiri"] < 0
    print("Skor out-of-fold selesai.")
    if "C" in locals(): ctx["C"] = C
    if "D" in locals(): ctx["D"] = D
    if "LAB_OOF" in locals(): ctx["LAB_OOF"] = LAB_OOF
    if "M" in locals(): ctx["M"] = M
    if "OOF" in locals(): ctx["OOF"] = OOF
    if "PENUH" in locals(): ctx["PENUH"] = PENUH
    if "X" in locals(): ctx["X"] = X
    if "Xr" in locals(): ctx["Xr"] = Xr
    if "Ztr" in locals(): ctx["Ztr"] = Ztr
    if "Zva" in locals(): ctx["Zva"] = Zva
    if "a" in locals(): ctx["a"] = a
    if "ari_sub" in locals(): ctx["ari_sub"] = ari_sub
    if "b" in locals(): ctx["b"] = b
    if "baris" in locals(): ctx["baris"] = baris
    if "ds" in locals(): ctx["ds"] = ds
    if "f" in locals(): ctx["f"] = f
    if "full" in locals(): ctx["full"] = full
    if "i" in locals(): ctx["i"] = i
    if "jarak" in locals(): ctx["jarak"] = jarak
    if "k" in locals(): ctx["k"] = k
    if "kk" in locals(): ctx["kk"] = kk
    if "lab" in locals(): ctx["lab"] = lab
    if "ls" in locals(): ctx["ls"] = ls
    if "ltr" in locals(): ctx["ltr"] = ltr
    if "lva" in locals(): ctx["lva"] = lva
    if "mdl" in locals(): ctx["mdl"] = mdl
    if "mentah" in locals(): ctx["mentah"] = mentah
    if "ms" in locals(): ctx["ms"] = ms
    if "outlier" in locals(): ctx["outlier"] = outlier
    if "p95" in locals(): ctx["p95"] = p95
    if "per_fold" in locals(): ctx["per_fold"] = per_fold
    if "peta" in locals(): ctx["peta"] = peta
    if "pilih" in locals(): ctx["pilih"] = pilih
    if "pindah" in locals(): ctx["pindah"] = pindah
    if "pos_tr" in locals(): ctx["pos_tr"] = pos_tr
    if "pos_va" in locals(): ctx["pos_va"] = pos_va
    if "pp" in locals(): ctx["pp"] = pp
    if "r" in locals(): ctx["r"] = r
    if "rng" in locals(): ctx["rng"] = rng
    if "ruang" in locals(): ctx["ruang"] = ruang
    if "s" in locals(): ctx["s"] = s
    if "tr" in locals(): ctx["tr"] = tr
    if "urut" in locals(): ctx["urut"] = urut
    if "va" in locals(): ctx["va"] = va
    if "yakin" in locals(): ctx["yakin"] = yakin
    return ctx


def m5_gerbang_reproduksi(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M5.4: gerbang reproduksi Tabel 1.2 (EXP-35)."""
    OUT = Path(save_dir) if save_dir is not None else Path(ctx["OUT"])
    OUT.mkdir(parents=True, exist_ok=True)
    ctx["OUT"] = OUT
    K_UJI = ctx["K_UJI"]
    PENUH = ctx["PENUH"]
    catat = ctx["catat"]
    per_fold = ctx["per_fold"]
    simpan = ctx["simpan"]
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
    catat("EXP-35", "Gerbang reproduksi", "8 konfigurasi finalis", f"{int(repro.lulus.sum())}/{len(repro)} angka acuan cocok", "m5_1_reproduksi.csv")
    if not repro["lulus"].all():
        raise RuntimeError("Reproduksi GAGAL. Berhenti di sini; periksa versi pustaka dan berkas split/fold.")
    print("LULUS: semua angka acuan tereproduksi.")
    print("Jumlah komponen PCA F4:", {k: int(PENUH["F4", k]["model"].pca.n_components_) for k in K_UJI})
    if "ACUAN" in locals(): ctx["ACUAN"] = ACUAN
    if "a" in locals(): ctx["a"] = a
    if "a_" in locals(): ctx["a_"] = a_
    if "acu" in locals(): ctx["acu"] = acu
    if "b_" in locals(): ctx["b_"] = b_
    if "baris" in locals(): ctx["baris"] = baris
    if "f" in locals(): ctx["f"] = f
    if "h" in locals(): ctx["h"] = h
    if "hasil" in locals(): ctx["hasil"] = hasil
    if "k" in locals(): ctx["k"] = k
    if "nama" in locals(): ctx["nama"] = nama
    if "repro" in locals(): ctx["repro"] = repro
    if "rg" in locals(): ctx["rg"] = rg
    if "tol" in locals(): ctx["tol"] = tol
    if "v" in locals(): ctx["v"] = v
    return ctx


def m5_error_distribution_tabel(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M5.5 (2.2): distribusi silhouette, margin/posterior, jarak & vs F1."""
    OUT = Path(save_dir) if save_dir is not None else Path(ctx["OUT"])
    OUT.mkdir(parents=True, exist_ok=True)
    ctx["OUT"] = OUT
    KONFIG = ctx["KONFIG"]
    K_UJI = ctx["K_UJI"]
    OOF = ctx["OOF"]
    PENUH = ctx["PENUH"]
    pct = ctx["pct"]
    per_fold = ctx["per_fold"]
    simpan = ctx["simpan"]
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
    if "arah" in locals(): ctx["arah"] = arah
    if "baris" in locals(): ctx["baris"] = baris
    if "base" in locals(): ctx["base"] = base
    if "d" in locals(): ctx["d"] = d
    if "f" in locals(): ctx["f"] = f
    if "k" in locals(): ctx["k"] = k
    if "metrik" in locals(): ctx["metrik"] = metrik
    if "p" in locals(): ctx["p"] = p
    if "r" in locals(): ctx["r"] = r
    if "ringkas" in locals(): ctx["ringkas"] = ringkas
    if "s" in locals(): ctx["s"] = s
    if "v" in locals(): ctx["v"] = v
    if "x" in locals(): ctx["x"] = x
    return ctx


def m5_perbatasan_outlier_inkonsisten(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M5.5 (2.3): kota perbatasan, outlier, & penugasan tidak konsisten."""
    OUT = Path(save_dir) if save_dir is not None else Path(ctx["OUT"])
    OUT.mkdir(parents=True, exist_ok=True)
    ctx["OUT"] = OUT
    KONFIG = ctx["KONFIG"]
    PENUH = ctx["PENUH"]
    PERBATASAN_MARGIN = ctx["PERBATASAN_MARGIN"]
    PERBATASAN_POSTERIOR = ctx["PERBATASAN_POSTERIOR"]
    simpan = ctx["simpan"]
    def perbatasan(f, k):
        return PENUH[f, k]["yakin"] < (PERBATASAN_POSTERIOR if f == "F2" else PERBATASAN_MARGIN)
    baris = []
    for f, k in KONFIG:
        p = PENUH[f, k]; b, o, t, q = p["bermasalah"], p["outlier"], p["takkonsisten"], perbatasan(f, k)
        baris.append(dict(finalis=f, k=k, n_bermasalah=b.sum(), n_perbatasan=q.sum(), n_outlier=o.sum(), n_takkonsisten=t.sum(),
                          bermasalah_dan_perbatasan=(b & q).sum(), bermasalah_dan_outlier=(b & o).sum(),
                          bermasalah_dan_takkonsisten=(b & t).sum()))
    simpan(pd.DataFrame(baris).set_index(["finalis", "k"]), "m5_2_3_perbatasan_outlier", "Perbatasan, outlier, tidak konsisten")
    if "b" in locals(): ctx["b"] = b
    if "baris" in locals(): ctx["baris"] = baris
    if "f" in locals(): ctx["f"] = f
    if "k" in locals(): ctx["k"] = k
    if "o" in locals(): ctx["o"] = o
    if "p" in locals(): ctx["p"] = p
    if "perbatasan" in locals(): ctx["perbatasan"] = perbatasan
    if "q" in locals(): ctx["q"] = q
    if "t" in locals(): ctx["t"] = t
    return ctx


def m5_bermasalah_dan_contoh(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M5.5 (2.4-2.5): kota bermasalah bersama/khas & contoh kasus."""
    OUT = Path(save_dir) if save_dir is not None else Path(ctx["OUT"])
    OUT.mkdir(parents=True, exist_ok=True)
    ctx["OUT"] = OUT
    K_UJI = ctx["K_UJI"]
    LAB_OOF = ctx["LAB_OOF"]
    OOF = ctx["OOF"]
    PENUH = ctx["PENUH"]
    X_asli = ctx["X_asli"]
    idx_train = ctx["idx_train"]
    info = ctx["info"]
    simpan = ctx["simpan"]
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
    if "B" in locals(): ctx["B"] = B
    if "baris" in locals(): ctx["baris"] = baris
    if "contoh" in locals(): ctx["contoh"] = contoh
    if "d" in locals(): ctx["d"] = d
    if "f" in locals(): ctx["f"] = f
    if "i" in locals(): ctx["i"] = i
    if "j" in locals(): ctx["j"] = j
    if "jenis" in locals(): ctx["jenis"] = jenis
    if "jml" in locals(): ctx["jml"] = jml
    if "k" in locals(): ctx["k"] = k
    if "m" in locals(): ctx["m"] = m
    if "peringkat" in locals(): ctx["peringkat"] = peringkat
    if "pilih" in locals(): ctx["pilih"] = pilih
    return ctx


def m5_karakteristik_dan_dugaan(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M5.5 (2.6): karakteristik kota bermasalah & uji dugaan (EXP-36)."""
    OUT = Path(save_dir) if save_dir is not None else Path(ctx["OUT"])
    OUT.mkdir(parents=True, exist_ok=True)
    ctx["OUT"] = OUT
    FINALIS = ctx["FINALIS"]
    KONFIG = ctx["KONFIG"]
    N = ctx["N"]
    PENUH = ctx["PENUH"]
    RASIO_LEMBAH_JELAS = ctx["RASIO_LEMBAH_JELAS"]
    SEED_ACUAN = ctx["SEED_ACUAN"]
    X_asli = ctx["X_asli"]
    Z = ctx["Z"]
    catat = ctx["catat"]
    simpan = ctx["simpan"]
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

    baris = []
    for f, k in KONFIG:
        kol = FINALIS[f]["fitur"]; A = Z[kol].values
        mu, cov = A.mean(0), np.cov(A, rowvar=False)
        asli = silhouette_score(PENUH[f, k]["X"], PENUH[f, k]["lab"])
        acu = []
        for s in SEED_ACUAN:
            G = pd.DataFrame(np.random.default_rng(s).multivariate_normal(mu, cov, size=N), columns=kol)
            m = Finalis(f, k).fit(G)
            acu.append(silhouette_score(m.ruang(G), m.label(G)))
        baris.append(dict(finalis=f, k=k, sil_asli_dalam_sampel=asli, acuan_mean=np.mean(acu), acuan_min=min(acu), acuan_maks=max(acu),
                          asli_minus_maks=asli - max(acu), dugaan_melemah=bool(asli - max(acu) >= 0.05)))
    tab_gauss = pd.DataFrame(baris).set_index(["finalis", "k"])
    simpan(tab_gauss, "m5_2_6_acuan_gaussian", "Data asli vs Gaussian tanpa klaster (dalam-sampel)")
    catat("EXP-36", "E1 Error Distribution + uji dugaan", "8 konfigurasi; 20 data acuan", f"Kota bermasalah {min(PENUH[c]['bermasalah'].sum() for c in KONFIG)}-{max(PENUH[c]['bermasalah'].sum() for c in KONFIG)} per konfigurasi", "m5_2_*.csv", "42; 4000-4019")
    if "A" in locals(): ctx["A"] = A
    if "G" in locals(): ctx["G"] = G
    if "S" in locals(): ctx["S"] = S
    if "SKOR_PC" in locals(): ctx["SKOR_PC"] = SKOR_PC
    if "a" in locals(): ctx["a"] = a
    if "acu" in locals(): ctx["acu"] = acu
    if "asli" in locals(): ctx["asli"] = asli
    if "auc" in locals(): ctx["auc"] = auc
    if "b" in locals(): ctx["b"] = b
    if "baris" in locals(): ctx["baris"] = baris
    if "c" in locals(): ctx["c"] = c
    if "cov" in locals(): ctx["cov"] = cov
    if "d" in locals(): ctx["d"] = d
    if "dens" in locals(): ctx["dens"] = dens
    if "f" in locals(): ctx["f"] = f
    if "j" in locals(): ctx["j"] = j
    if "k" in locals(): ctx["k"] = k
    if "kde" in locals(): ctx["kde"] = kde
    if "kol" in locals(): ctx["kol"] = kol
    if "lab" in locals(): ctx["lab"] = lab
    if "m" in locals(): ctx["m"] = m
    if "ma" in locals(): ctx["ma"] = ma
    if "mb" in locals(): ctx["mb"] = mb
    if "mu" in locals(): ctx["mu"] = mu
    if "s" in locals(): ctx["s"] = s
    if "tab_auc" in locals(): ctx["tab_auc"] = tab_auc
    if "tab_gauss" in locals(): ctx["tab_gauss"] = tab_gauss
    if "y" in locals(): ctx["y"] = y
    return ctx


def m5_segment_analysis(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M5.6: Segment-Based Performance Analysis (EXP-37)."""
    OUT = Path(save_dir) if save_dir is not None else Path(ctx["OUT"])
    OUT.mkdir(parents=True, exist_ok=True)
    ctx["OUT"] = OUT
    FAKTOR_SEGMEN = ctx["FAKTOR_SEGMEN"]
    KONFIG = ctx["KONFIG"]
    N_MIN_SEGMEN = ctx["N_MIN_SEGMEN"]
    PENUH = ctx["PENUH"]
    X_asli = ctx["X_asli"]
    catat = ctx["catat"]
    idx_train = ctx["idx_train"]
    info = ctx["info"]
    pct = ctx["pct"]
    simpan = ctx["simpan"]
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
    catat("EXP-37", "E2 Segment Analysis", "8 konfigurasi x 7 kelompok segmen", f"{int(tab_seg.sulit.sum())} baris segmen sulit, {int(tab_seg.tidak_stabil.sum())} tidak stabil", "m5_3_*.csv")
    if "SEGMEN" in locals(): ctx["SEGMEN"] = SEGMEN
    if "b" in locals(): ctx["b"] = b
    if "baris" in locals(): ctx["baris"] = baris
    if "c" in locals(): ctx["c"] = c
    if "d" in locals(): ctx["d"] = d
    if "f" in locals(): ctx["f"] = f
    if "geo" in locals(): ctx["geo"] = geo
    if "grup" in locals(): ctx["grup"] = grup
    if "judul" in locals(): ctx["judul"] = judul
    if "k" in locals(): ctx["k"] = k
    if "m" in locals(): ctx["m"] = m
    if "nama" in locals(): ctx["nama"] = nama
    if "nilai" in locals(): ctx["nilai"] = nilai
    if "organik" in locals(): ctx["organik"] = organik
    if "p" in locals(): ctx["p"] = p
    if "payt" in locals(): ctx["payt"] = payt
    if "seg" in locals(): ctx["seg"] = seg
    if "t" in locals(): ctx["t"] = t
    if "tab_seg" in locals(): ctx["tab_seg"] = tab_seg
    if "teks" in locals(): ctx["teks"] = teks
    return ctx


def m5_ambang_margin_posterior(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M5.7 (4.2 & 4.4): sensitivitas ambang margin & posterior."""
    OUT = Path(save_dir) if save_dir is not None else Path(ctx["OUT"])
    OUT.mkdir(parents=True, exist_ok=True)
    ctx["OUT"] = OUT
    AMBANG_MARGIN = ctx["AMBANG_MARGIN"]
    AMBANG_POSTERIOR = ctx["AMBANG_POSTERIOR"]
    KONFIG = ctx["KONFIG"]
    K_UJI = ctx["K_UJI"]
    PENUH = ctx["PENUH"]
    X_asli = ctx["X_asli"]
    pct = ctx["pct"]
    simpan = ctx["simpan"]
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
    if "a" in locals(): ctx["a"] = a
    if "baris" in locals(): ctx["baris"] = baris
    if "d" in locals(): ctx["d"] = d
    if "f" in locals(): ctx["f"] = f
    if "k" in locals(): ctx["k"] = k
    if "p" in locals(): ctx["p"] = p
    if "profil" in locals(): ctx["profil"] = profil
    if "q" in locals(): ctx["q"] = q
    if "r" in locals(): ctx["r"] = r
    if "tab_amb" in locals(): ctx["tab_amb"] = tab_amb
    if "y" in locals(): ctx["y"] = y
    return ctx


def m5_k2_vs_k3_saringan(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M5.7 (4.3): k=2 vs k=3 & saringan 'lebih informatif'."""
    OUT = Path(save_dir) if save_dir is not None else Path(ctx["OUT"])
    OUT.mkdir(parents=True, exist_ok=True)
    ctx["OUT"] = OUT
    ARI_STABIL = ctx["ARI_STABIL"]
    FINALIS = ctx["FINALIS"]
    K_UJI = ctx["K_UJI"]
    PENUH = ctx["PENUH"]
    X_asli = ctx["X_asli"]
    Z = ctx["Z"]
    info = ctx["info"]
    pct = ctx["pct"]
    per_fold = ctx["per_fold"]
    simpan = ctx["simpan"]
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
    if "A" in locals(): ctx["A"] = A
    if "B" in locals(): ctx["B"] = B
    if "C" in locals(): ctx["C"] = C
    if "a" in locals(): ctx["a"] = a
    if "ada" in locals(): ctx["ada"] = ada
    if "ag" in locals(): ctx["ag"] = ag
    if "baris" in locals(): ctx["baris"] = baris
    if "beda" in locals(): ctx["beda"] = beda
    if "bg" in locals(): ctx["bg"] = bg
    if "c" in locals(): ctx["c"] = c
    if "ct" in locals(): ctx["ct"] = ct
    if "d" in locals(): ctx["d"] = d
    if "dg" in locals(): ctx["dg"] = dg
    if "dinilai" in locals(): ctx["dinilai"] = dinilai
    if "dz" in locals(): ctx["dz"] = dz
    if "f" in locals(): ctx["f"] = f
    if "g" in locals(): ctx["g"] = g
    if "jumlah" in locals(): ctx["jumlah"] = jumlah
    if "k" in locals(): ctx["k"] = k
    if "komposisi" in locals(): ctx["komposisi"] = komposisi
    if "l2" in locals(): ctx["l2"] = l2
    if "l3" in locals(): ctx["l3"] = l3
    if "lab" in locals(): ctx["lab"] = lab
    if "lolos" in locals(): ctx["lolos"] = lolos
    if "luar" in locals(): ctx["luar"] = luar
    if "n_ok" in locals(): ctx["n_ok"] = n_ok
    if "ok" in locals(): ctx["ok"] = ok
    if "per_geo" in locals(): ctx["per_geo"] = per_geo
    if "qa" in locals(): ctx["qa"] = qa
    if "qb" in locals(): ctx["qb"] = qb
    if "rincian" in locals(): ctx["rincian"] = rincian
    if "s1" in locals(): ctx["s1"] = s1
    if "s2" in locals(): ctx["s2"] = s2
    if "s3" in locals(): ctx["s3"] = s3
    if "saring" in locals(): ctx["saring"] = saring
    if "selisih" in locals(): ctx["selisih"] = selisih
    if "sk" in locals(): ctx["sk"] = sk
    if "tambah" in locals(): ctx["tambah"] = tambah
    if "tet" in locals(): ctx["tet"] = tet
    return ctx


def m5_winsor_dan_pca_sensitivitas(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M5.7 (4.5): sensitivitas batas winsorizing & PCA (EXP-38)."""
    OUT = Path(save_dir) if save_dir is not None else Path(ctx["OUT"])
    OUT.mkdir(parents=True, exist_ok=True)
    ctx["OUT"] = OUT
    KONFIG = ctx["KONFIG"]
    K_UJI = ctx["K_UJI"]
    PENUH = ctx["PENUH"]
    PrepM5 = ctx["PrepM5"]
    X_pre = ctx["X_pre"]
    Z = ctx["Z"]
    catat = ctx["catat"]
    pct = ctx["pct"]
    samakan = ctx["samakan"]
    simpan = ctx["simpan"]
    baris = []
    for nama, q in [("tanpa", None), ("P0,5-P99,5", (0.005, 0.995)), ("P1-P99 (acuan)", (0.01, 0.99)), ("P2,5-P97,5", (0.025, 0.975))]:
        Zw = PrepM5(q=q).fit(X_pre).transform(X_pre)
        for f, k in KONFIG:
            l = Finalis(f, k).fit(Zw).label(Zw)
            ref = PENUH[f, k]["lab"]
            baris.append(dict(uji="winsorizing", variasi=nama, finalis=f, k=k, ARI=adjusted_rand_score(ref, l), pct_pindah=pct(samakan(ref, l, k) != ref)))
    for n in [4, 5, 6]:
        for k in K_UJI:
            l = Finalis("F4", k, pca=n).fit(Z).label(Z)
            ref = PENUH["F4", k]["lab"]
            baris.append(dict(uji="komponen PCA", variasi=str(n), finalis="F4", k=k, ARI=adjusted_rand_score(ref, l), pct_pindah=pct(samakan(ref, l, k) != ref)))
    tab_par = pd.DataFrame(baris).set_index(["uji", "variasi", "finalis", "k"])
    simpan(tab_par, "m5_4_5_winsor_pca", "4.5 Sensitivitas winsorizing dan komponen PCA")
    catat("EXP-38", "E3 Threshold and Decision Sensitivity", "margin, posterior, k, winsorizing, PCA", f"ARI terendah winsorizing/PCA {tab_par.ARI.min():.3f}", "m5_4_*.csv")
    if "Zw" in locals(): ctx["Zw"] = Zw
    if "baris" in locals(): ctx["baris"] = baris
    if "f" in locals(): ctx["f"] = f
    if "k" in locals(): ctx["k"] = k
    if "l" in locals(): ctx["l"] = l
    if "n" in locals(): ctx["n"] = n
    if "nama" in locals(): ctx["nama"] = nama
    if "q" in locals(): ctx["q"] = q
    if "ref" in locals(): ctx["ref"] = ref
    if "tab_par" in locals(): ctx["tab_par"] = tab_par
    return ctx


def m5_catat_exp39(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M5.8: catat log EXP-39 setelah diagnostic curves."""
    OUT = Path(save_dir) if save_dir is not None else Path(ctx["OUT"])
    OUT.mkdir(parents=True, exist_ok=True)
    ctx["OUT"] = OUT
    catat = ctx["catat"]
    catat("EXP-39", "E4 Diagnostic Curve", "8 konfigurasi", "Gambar silhouette, margin/posterior, PC1, PCA 2D", "gambar/m5_5_*.png")
    return ctx


def m5_learning_curve_tabel(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M5.9 (bagian 1): hitung tabel learning curve (5 ukuran x 5 fold x 10)."""
    OUT = Path(save_dir) if save_dir is not None else Path(ctx["OUT"])
    OUT.mkdir(parents=True, exist_ok=True)
    ctx["OUT"] = OUT
    KONFIG = ctx["KONFIG"]
    PENUH = ctx["PENUH"]
    PrepM5 = ctx["PrepM5"]
    SEED_LC = ctx["SEED_LC"]
    UKURAN_LC = ctx["UKURAN_LC"]
    X_pre = ctx["X_pre"]
    fold_id = ctx["fold_id"]
    idx_train = ctx["idx_train"]
    simpan = ctx["simpan"]
    baris = []
    for i in range(N_FOLD):
        tr, va = idx_train[fold_id.values != i], idx_train[fold_id.values == i]
        for u in UKURAN_LC:
            for s in (SEED_LC if u < 1 else [SEED_LC[0]]):
                sub = tr if u == 1 else pd.Index(np.random.default_rng(s).choice(tr, size=int(u * len(tr)), replace=False), name="istat")
                pp = PrepM5().fit(X_pre.loc[sub])
                Zs, Zv, Za = pp.transform(X_pre.loc[sub]), pp.transform(X_pre.loc[va]), pp.transform(X_pre)
                for f, k in KONFIG:
                    m = Finalis(f, k).fit(Zs)
                    ls, lv = m.label(Zs), m.label(Zv)
                    baris.append(dict(finalis=f, k=k, fold=i, ukuran=u, seed=s, n_latih=len(sub),
                                      sil_latih=silhouette_score(m.ruang(Zs), ls) if len(np.unique(ls)) > 1 else np.nan,
                                      sil_validasi=silhouette_score(m.ruang(Zv), lv) if len(np.unique(lv)) > 1 else np.nan,
                                      ARI_vs_penuh=adjusted_rand_score(PENUH[f, k]["lab"], m.label(Za))))
        print(f"fold {i} selesai")
    lc = pd.DataFrame(baris)
    lc.to_csv(OUT / "m5_6_learning_curve_mentah.csv", index=False)
    tab_lc = lc.groupby(["finalis", "k", "ukuran"])[["n_latih", "sil_latih", "sil_validasi", "ARI_vs_penuh"]].mean()
    tab_lc["gap"] = tab_lc.sil_latih - tab_lc.sil_validasi
    tab_lc["sil_validasi_sd"] = lc.groupby(["finalis", "k", "ukuran"]).sil_validasi.std()
    tab_lc["ARI_sd"] = lc.groupby(["finalis", "k", "ukuran"]).ARI_vs_penuh.std()
    simpan(tab_lc, "m5_6_learning_curve", "Learning curve")
    if "Za" in locals(): ctx["Za"] = Za
    if "Zs" in locals(): ctx["Zs"] = Zs
    if "Zv" in locals(): ctx["Zv"] = Zv
    if "baris" in locals(): ctx["baris"] = baris
    if "f" in locals(): ctx["f"] = f
    if "i" in locals(): ctx["i"] = i
    if "k" in locals(): ctx["k"] = k
    if "lc" in locals(): ctx["lc"] = lc
    if "ls" in locals(): ctx["ls"] = ls
    if "lv" in locals(): ctx["lv"] = lv
    if "m" in locals(): ctx["m"] = m
    if "pp" in locals(): ctx["pp"] = pp
    if "s" in locals(): ctx["s"] = s
    if "sub" in locals(): ctx["sub"] = sub
    if "tab_lc" in locals(): ctx["tab_lc"] = tab_lc
    if "tr" in locals(): ctx["tr"] = tr
    if "u" in locals(): ctx["u"] = u
    if "va" in locals(): ctx["va"] = va
    return ctx


def m5_catat_exp40(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M5.9 (bagian 2): catat log EXP-40."""
    OUT = Path(save_dir) if save_dir is not None else Path(ctx["OUT"])
    OUT.mkdir(parents=True, exist_ok=True)
    ctx["OUT"] = OUT
    catat = ctx["catat"]
    tab_lc = ctx["tab_lc"]
    catat("EXP-40", "E5 Learning Curve", "5 ukuran x 5 fold x 10 ulangan", f"ARI rata-rata pada 100% data fold: {tab_lc.xs(1.0, level='ukuran').ARI_vs_penuh.min():.3f}-{tab_lc.xs(1.0, level='ukuran').ARI_vs_penuh.max():.3f}", "m5_6_*.csv", "3000-3009")
    return ctx


def m5_robustness_noise(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M5.10 (7.2): robustness terhadap noise Gaussian."""
    OUT = Path(save_dir) if save_dir is not None else Path(ctx["OUT"])
    OUT.mkdir(parents=True, exist_ok=True)
    ctx["OUT"] = OUT
    KONFIG = ctx["KONFIG"]
    N = ctx["N"]
    PENUH = ctx["PENUH"]
    SEED_NOISE = ctx["SEED_NOISE"]
    SIGMA_NOISE = ctx["SIGMA_NOISE"]
    Z = ctx["Z"]
    pct = ctx["pct"]
    samakan = ctx["samakan"]
    simpan = ctx["simpan"]
    def banding(f, k, lab_baru, pos=None):
        ref = PENUH[f, k]["lab"] if pos is None else PENUH[f, k]["lab"][pos]
        return adjusted_rand_score(ref, lab_baru), pct(samakan(ref, lab_baru, k) != ref)
    baris = []
    for s in SEED_NOISE:
        E = np.random.default_rng(s).standard_normal((N, len(FITUR11)))
        for sig in SIGMA_NOISE:
            Zn = Z + sig * E
            for f, k in KONFIG:
                ari, pp_ = banding(f, k, Finalis(f, k).fit(Zn).label(Zn))
                baris.append(dict(finalis=f, k=k, sigma=sig, seed=s, ARI=ari, pct_pindah=pp_))
    tab_noise = pd.DataFrame(baris).groupby(["finalis", "k", "sigma"]).agg(
        ARI_mean=("ARI", "mean"), ARI_min=("ARI", "min"), pindah_mean=("pct_pindah", "mean"), pindah_maks=("pct_pindah", "max"))
    simpan(tab_noise, "m5_7_2_noise", "7.2 Noise (20 ulangan)")
    if "E" in locals(): ctx["E"] = E
    if "Zn" in locals(): ctx["Zn"] = Zn
    if "ari" in locals(): ctx["ari"] = ari
    if "banding" in locals(): ctx["banding"] = banding
    if "baris" in locals(): ctx["baris"] = baris
    if "f" in locals(): ctx["f"] = f
    if "k" in locals(): ctx["k"] = k
    if "pp_" in locals(): ctx["pp_"] = pp_
    if "s" in locals(): ctx["s"] = s
    if "sig" in locals(): ctx["sig"] = sig
    if "tab_noise" in locals(): ctx["tab_noise"] = tab_noise
    return ctx


def m5_robustness_loro(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M5.10 (7.3): leave-one-region-out (LORO)."""
    OUT = Path(save_dir) if save_dir is not None else Path(ctx["OUT"])
    OUT.mkdir(parents=True, exist_ok=True)
    ctx["OUT"] = OUT
    KONFIG = ctx["KONFIG"]
    N_MIN_SEGMEN = ctx["N_MIN_SEGMEN"]
    PENUH = ctx["PENUH"]
    PrepM5 = ctx["PrepM5"]
    X_pre = ctx["X_pre"]
    info = ctx["info"]
    pct = ctx["pct"]
    samakan = ctx["samakan"]
    simpan = ctx["simpan"]
    baris = []
    for reg in sorted(info["region_impute"].unique()):
        tahan = (info["region_impute"] == reg).values
        pp = PrepM5().fit(X_pre[~tahan])
        Ztr, Za = pp.transform(X_pre[~tahan]), pp.transform(X_pre)
        for f, k in KONFIG:
            ref = PENUH[f, k]["lab"]
            l = samakan(ref, Finalis(f, k).fit(Ztr).label(Za), k, pakai=~tahan)
            prop = np.bincount(ref[tahan], minlength=k) / tahan.sum()
            nilai = tahan.sum() >= N_MIN_SEGMEN and prop.min() >= 0.05
            prop_sisa = np.bincount(ref[~tahan], minlength=k) / (~tahan).sum()
            baris.append(dict(finalis=f, k=k, region=reg, n_tahan=int(tahan.sum()), proporsi_acuan="/".join(f"{100*x:.0f}" for x in prop),
                              n_sisa=int((~tahan).sum()), proporsi_acuan_sisa="/".join(f"{100*x:.0f}" for x in prop_sisa),
                              pindah_tahan=pct(l[tahan] != ref[tahan]), pindah_sisa=pct(l[~tahan] != ref[~tahan]),
                              ARI_tahan=adjusted_rand_score(ref[tahan], l[tahan]) if nilai else np.nan,
                              ARI_sisa=adjusted_rand_score(ref[~tahan], l[~tahan]), dinilai="ya" if nilai else "tidak dinilai"))
    tab_loro = pd.DataFrame(baris).set_index(["finalis", "k", "region"]).sort_index()
    simpan(tab_loro, "m5_7_3_loro", "7.3 Leave-one-region-out")
    if "Za" in locals(): ctx["Za"] = Za
    if "Ztr" in locals(): ctx["Ztr"] = Ztr
    if "baris" in locals(): ctx["baris"] = baris
    if "f" in locals(): ctx["f"] = f
    if "k" in locals(): ctx["k"] = k
    if "l" in locals(): ctx["l"] = l
    if "nilai" in locals(): ctx["nilai"] = nilai
    if "pp" in locals(): ctx["pp"] = pp
    if "prop" in locals(): ctx["prop"] = prop
    if "prop_sisa" in locals(): ctx["prop_sisa"] = prop_sisa
    if "ref" in locals(): ctx["ref"] = ref
    if "reg" in locals(): ctx["reg"] = reg
    if "tab_loro" in locals(): ctx["tab_loro"] = tab_loro
    if "tahan" in locals(): ctx["tahan"] = tahan
    return ctx


def m5_robustness_imputasi_ekstrem(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M5.10 (7.4): imputasi organic & nilai ekstrem."""
    OUT = Path(save_dir) if save_dir is not None else Path(ctx["OUT"])
    OUT.mkdir(parents=True, exist_ok=True)
    ctx["OUT"] = OUT
    ARI_M3_H6 = ctx["ARI_M3_H6"]
    ARI_STABIL = ctx["ARI_STABIL"]
    KONFIG = ctx["KONFIG"]
    N = ctx["N"]
    PrepM5 = ctx["PrepM5"]
    X_pre = ctx["X_pre"]
    Z = ctx["Z"]
    banding = ctx["banding"]
    idx_train = ctx["idx_train"]
    info = ctx["info"]
    simpan = ctx["simpan"]
    baris = []
    noimp = (info["flag_imputasi"] == 0).values
    norma11 = np.linalg.norm(Z.values, axis=1); norma7 = np.linalg.norm(Z[FITUR7].values, axis=1)
    ekstrem = np.argsort(-norma11)[:35]
    print("Irisan 35 kota ekstrem (11 fitur) dengan 35 kota ekstrem 7 fitur:", len(set(ekstrem) & set(np.argsort(-norma7)[:35])))
    pd.DataFrame({"istat": idx_train[ekstrem], "nama": info["name"].iloc[ekstrem].values, "norma": norma11[ekstrem],
                  "juga_35_teratas_7_fitur": np.isin(ekstrem, np.argsort(-norma7)[:35])}).to_csv(OUT / "m5_7_4_kota_ekstrem.csv", index=False)
    biasa = np.ones(N, bool); biasa[ekstrem] = False
    for uji, mask in [("tanpa imputasi organic", noimp), ("tanpa 35 kota ekstrem", biasa)]:
        Zs = PrepM5().fit(X_pre[mask]).transform(X_pre[mask])
        for f, k in KONFIG:
            ari, pp_ = banding(f, k, Finalis(f, k).fit(Zs).label(Zs), pos=mask)
            baris.append(dict(uji=uji, finalis=f, k=k, n=int(mask.sum()), ARI=ari, pct_pindah=pp_, stabil_080=ari >= ARI_STABIL,
                              lolos_085_M3=(ari >= ARI_M3_H6) if "imputasi" in uji else np.nan))
    tab_imp = pd.DataFrame(baris).set_index(["uji", "finalis", "k"])
    simpan(tab_imp, "m5_7_4_imputasi_ekstrem", "7.4 Imputasi dan nilai ekstrem")
    cek = pd.DataFrame([dict(finalis=f, k=k, hasil=tab_imp.loc[("tanpa imputasi organic", f, k), "ARI"], acuan_M3=acu)
                        for (f, k), acu in {("F1", 2): 0.843, ("F1", 3): 0.923, ("F2", 2): 0.923}.items()]).set_index(["finalis", "k"])
    cek["cocok"] = (cek.hasil - cek.acuan_M3).abs() <= 0.002
    simpan(cek, "m5_7_4_cek_M3_imputasi", "Cek reproduksi imputasi terhadap Milestone 3")
    if not cek.cocok.all():
        raise RuntimeError("Angka imputasi Milestone 3 tidak tereproduksi; periksa sebelum melanjutkan.")
    if "Zs" in locals(): ctx["Zs"] = Zs
    if "ari" in locals(): ctx["ari"] = ari
    if "baris" in locals(): ctx["baris"] = baris
    if "biasa" in locals(): ctx["biasa"] = biasa
    if "cek" in locals(): ctx["cek"] = cek
    if "ekstrem" in locals(): ctx["ekstrem"] = ekstrem
    if "f" in locals(): ctx["f"] = f
    if "k" in locals(): ctx["k"] = k
    if "mask" in locals(): ctx["mask"] = mask
    if "noimp" in locals(): ctx["noimp"] = noimp
    if "norma11" in locals(): ctx["norma11"] = norma11
    if "norma7" in locals(): ctx["norma7"] = norma7
    if "pp_" in locals(): ctx["pp_"] = pp_
    if "tab_imp" in locals(): ctx["tab_imp"] = tab_imp
    if "uji" in locals(): ctx["uji"] = uji
    return ctx


def m5_robustness_ablasi_fitur(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M5.10 (7.5): ablasi satu fitur."""
    OUT = Path(save_dir) if save_dir is not None else Path(ctx["OUT"])
    OUT.mkdir(parents=True, exist_ok=True)
    ctx["OUT"] = OUT
    FINALIS = ctx["FINALIS"]
    KONFIG = ctx["KONFIG"]
    Z = ctx["Z"]
    banding = ctx["banding"]
    simpan = ctx["simpan"]
    baris = []
    for f, k in KONFIG:
        for c in FINALIS[f]["fitur"]:
            m = Finalis(f, k, fitur=[x for x in FINALIS[f]["fitur"] if x != c]).fit(Z)
            l = m.label(Z); ari, pp_ = banding(f, k, l)
            baris.append(dict(finalis=f, k=k, fitur_dibuang=c, fitur_bersama=c in FITUR7, ARI=ari, pct_pindah=pp_,
                              n_pca=np.nan if m.pca is None else m.pca.n_components_,
                              sil_r11_dalam_sampel=silhouette_score(Z.values, l), sil_r7_dalam_sampel=silhouette_score(Z[FITUR7].values, l)))
    tab_abl = pd.DataFrame(baris).set_index(["finalis", "k", "fitur_dibuang"]).sort_index()
    simpan(tab_abl, "m5_7_5_ablasi", "7.5 Ablasi satu fitur")
    cek = pd.DataFrame([dict(finalis="F1", k=k, fitur_dibuang="other", hasil=tab_abl.loc[("F1", k, "other"), "ARI"], acuan_M3=acu)
                        for k, acu in {2: 0.893, 3: 0.294}.items()]).set_index(["finalis", "k"])
    cek["cocok"] = (cek.hasil - cek.acuan_M3).abs() <= 0.002
    simpan(cek, "m5_7_5_cek_M3_lofo", "Cek reproduksi LOFO terhadap Milestone 3")
    if not cek.cocok.all():
        raise RuntimeError("Angka LOFO Milestone 3 tidak tereproduksi; periksa sebelum melanjutkan.")
    if "ari" in locals(): ctx["ari"] = ari
    if "baris" in locals(): ctx["baris"] = baris
    if "c" in locals(): ctx["c"] = c
    if "cek" in locals(): ctx["cek"] = cek
    if "f" in locals(): ctx["f"] = f
    if "k" in locals(): ctx["k"] = k
    if "l" in locals(): ctx["l"] = l
    if "m" in locals(): ctx["m"] = m
    if "pp_" in locals(): ctx["pp_"] = pp_
    if "tab_abl" in locals(): ctx["tab_abl"] = tab_abl
    return ctx


def m5_robustness_perbandingan(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M5.10 (7.6): perbandingan robustness antarfinalis (EXP-41)."""
    OUT = Path(save_dir) if save_dir is not None else Path(ctx["OUT"])
    OUT.mkdir(parents=True, exist_ok=True)
    ctx["OUT"] = OUT
    FINALIS = ctx["FINALIS"]
    KONFIG = ctx["KONFIG"]
    K_UJI = ctx["K_UJI"]
    PENUH = ctx["PENUH"]
    catat = ctx["catat"]
    simpan = ctx["simpan"]
    tab_abl = ctx["tab_abl"]
    tab_imp = ctx["tab_imp"]
    tab_loro = ctx["tab_loro"]
    tab_noise = ctx["tab_noise"]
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
    catat("EXP-41", "E6 Robustness and Stability", "noise, LORO, imputasi, ekstrem, ablasi", f"ARI ablasi terendah {tab_abl.ARI.min():.3f}", "m5_7_*.csv", "42; noise 2000-2019")
    if "a_" in locals(): ctx["a_"] = a_
    if "ab" in locals(): ctx["ab"] = ab
    if "ab7" in locals(): ctx["ab7"] = ab7
    if "b_" in locals(): ctx["b_"] = b_
    if "baris" in locals(): ctx["baris"] = baris
    if "f" in locals(): ctx["f"] = f
    if "k" in locals(): ctx["k"] = k
    if "lo" in locals(): ctx["lo"] = lo
    if "tab_rob" in locals(): ctx["tab_rob"] = tab_rob
    return ctx


def m5_ringkasan_dan_arsip(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M5.11: ringkasan uji dugaan, log, konfigurasi, & arsip (EXP-42)."""
    OUT = Path(save_dir) if save_dir is not None else Path(ctx["OUT"])
    OUT.mkdir(parents=True, exist_ok=True)
    ctx["OUT"] = OUT
    AMBANG_MARGIN = ctx["AMBANG_MARGIN"]
    AMBANG_PINDAH = ctx["AMBANG_PINDAH"]
    AMBANG_POSTERIOR = ctx["AMBANG_POSTERIOR"]
    ARI_M3_H6 = ctx["ARI_M3_H6"]
    ARI_STABIL = ctx["ARI_STABIL"]
    FAKTOR_SEGMEN = ctx["FAKTOR_SEGMEN"]
    FINALIS = ctx["FINALIS"]
    KONFIG = ctx["KONFIG"]
    K_UJI = ctx["K_UJI"]
    LOG_M5 = ctx["LOG_M5"]
    N_MIN_SEGMEN = ctx["N_MIN_SEGMEN"]
    N_SUB = ctx["N_SUB"]
    PENUH = ctx["PENUH"]
    PERBATASAN_MARGIN = ctx["PERBATASAN_MARGIN"]
    PERBATASAN_POSTERIOR = ctx["PERBATASAN_POSTERIOR"]
    RASIO_LEMBAH_JELAS = ctx["RASIO_LEMBAH_JELAS"]
    SEED_ACUAN = ctx["SEED_ACUAN"]
    SEED_LC = ctx["SEED_LC"]
    SEED_NOISE = ctx["SEED_NOISE"]
    SIGMA_NOISE = ctx["SIGMA_NOISE"]
    UKURAN_LC = ctx["UKURAN_LC"]
    catat = ctx["catat"]
    idx_train = ctx["idx_train"]
    pct = ctx["pct"]
    simpan = ctx["simpan"]
    tab_auc = ctx["tab_auc"]
    tab_gauss = ctx["tab_gauss"]
    tab_loro = ctx["tab_loro"]
    tab_rob = ctx["tab_rob"]
    tab_seg = ctx["tab_seg"]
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
    catat("EXP-42", "Ringkasan uji dugaan", "aturan Bab I, Tabel 1.6", "Status per finalis dan k", "m5_8_uji_dugaan.csv")

    simpan(pd.DataFrame(LOG_M5).set_index("ID"), "m5_9_log_eksperimen", "Log eksperimen Milestone 5")
    konfig = dict(versi=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__),
                  seed=SEED, n_init=N_INIT, finalis={f: {**v, "fitur": v["fitur"]} for f, v in FINALIS.items()}, k=K_UJI,
                  ambang_margin=AMBANG_MARGIN, ambang_posterior=AMBANG_POSTERIOR, ambang_pindah=AMBANG_PINDAH,
                  perbatasan_margin=PERBATASAN_MARGIN, perbatasan_posterior=PERBATASAN_POSTERIOR, rasio_lembah_jelas=RASIO_LEMBAH_JELAS,
                  seed_noise=list(SEED_NOISE), seed_learning_curve=list(SEED_LC), seed_data_acuan=list(SEED_ACUAN), seed_subsampel=SEED,
                  berkas_masukan=["public_data_waste_fee.csv", "run_ML.zip"],
                  faktor_segmen=FAKTOR_SEGMEN, n_min_segmen=N_MIN_SEGMEN, ari_stabil=ARI_STABIL, n_subsampel=N_SUB,
                  sigma_noise=SIGMA_NOISE, ukuran_learning_curve=UKURAN_LC, data_uji="tidak dipakai")
    (OUT / "m5_konfigurasi.json").write_text(json.dumps(konfig, indent=2))
    pd.DataFrame({f"{f}_k{k}": PENUH[f, k]["lab"] for f, k in KONFIG}, index=idx_train).to_csv(OUT / "m5_label_klaster_latih.csv")
    with zipfile.ZipFile(OUT / "hasil_output_m5.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():
                z.write(p)
    print(f"Selesai. Arsip: {OUT / 'hasil_output_m5.zip'}")
    if "google.colab" in sys.modules:
        from google.colab import files
        files.download("hasil_output_m5.zip")
    if "all_rate" in locals(): ctx["all_rate"] = all_rate
    if "auc" in locals(): ctx["auc"] = auc
    if "baris" in locals(): ctx["baris"] = baris
    if "f" in locals(): ctx["f"] = f
    if "files" in locals(): ctx["files"] = files
    if "imp_setara" in locals(): ctx["imp_setara"] = imp_setara
    if "k" in locals(): ctx["k"] = k
    if "konfig" in locals(): ctx["konfig"] = konfig
    if "lemah" in locals(): ctx["lemah"] = lemah
    if "lo" in locals(): ctx["lo"] = lo
    if "out_rate" in locals(): ctx["out_rate"] = out_rate
    if "p" in locals(): ctx["p"] = p
    if "r" in locals(): ctx["r"] = r
    if "seg" in locals(): ctx["seg"] = seg
    if "status" in locals(): ctx["status"] = status
    if "wil_setara" in locals(): ctx["wil_setara"] = wil_setara
    if "wil_stabil" in locals(): ctx["wil_stabil"] = wil_stabil
    if "z" in locals(): ctx["z"] = z
    return ctx
