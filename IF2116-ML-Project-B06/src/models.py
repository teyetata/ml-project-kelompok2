"""Modul definisi dan inisialisasi model eksperimen (Bagian 5 dari ML_final_UTS.ipynb).

Menyediakan konstanta dan fungsi inisialisasi model clustering untuk eksperimen.
Saat ini berisi definisi awal model baseline: K-Means dengan jumlah cluster
tetap ``k = 3`` dan parameter default scikit-learn kecuali ``n_init`` dan
``random_state`` yang dikunci demi keterulangan hasil.
"""

from typing import Any, Dict

import numpy as np
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

try:
    from .data_preprocessing import FITUR, SEED
except ImportError:
    from data_preprocessing import FITUR, SEED

# Konstanta model baseline sesuai Bagian 5 ML_final_UTS.ipynb
K_BASELINE = 3  # k tetap, TIDAK disapu pada baseline
N_INIT = 10  # nilai default lama; dikunci agar tidak bergantung versi scikit-learn

BASELINE_CONFIG: Dict[str, Any] = {
    "n_clusters": K_BASELINE,
    "n_init": N_INIT,
    "random_state": SEED,
}


def buat_model_baseline(
    n_clusters: int = K_BASELINE,
    n_init: int = N_INIT,
    random_state: int = SEED,
    **kwargs: Any,
) -> KMeans:
    """Inisialisasi model baseline K-Means (belum di-fit).

    Seluruh parameter lain mengikuti nilai default scikit-learn
    (``init='k-means++'``, ``max_iter=300``, ``tol=1e-4``, ``algorithm='lloyd'``).

    Parameters
    ----------
    n_clusters : int, default=K_BASELINE (3)
        Jumlah cluster tetap untuk model baseline.
    n_init : int, default=N_INIT (10)
        Jumlah inisialisasi centroid berbeda; dikunci agar konsisten antarversi scikit-learn.
    random_state : int, default=SEED (42)
        Seed pengacakan untuk keterulangan hasil.
    **kwargs : Any
        Parameter tambahan opsional yang diteruskan ke ``sklearn.cluster.KMeans``.

    Returns
    -------
    KMeans
        Instance estimator ``KMeans`` yang siap dilatih dengan ``.fit()``.
    """
    return KMeans(
        n_clusters=n_clusters,
        n_init=n_init,
        random_state=random_state,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Bagian 6 dan 7 ML_final_UTS.ipynb: kandidat model dan sapuan
# (isi kelas dan konstanta dipindahkan apa adanya dari notebook)
# ---------------------------------------------------------------------------

# Hyperparameter dasar (dijustifikasi di tabel keputusan desain; TIDAK ada sapuan)
K_KANDIDAT = K_BASELINE            # jumlah cluster sama dengan baseline (k = 3), bukan hasil pencarian
D_FITUR = len(FITUR)               # jumlah dimensi = 11
MIN_SAMPLES_DBSCAN = 2 * D_FITUR   # aturan umum DBSCAN: min_samples = 2 x jumlah dimensi

# Rentang dan syarat sapuan (ditetapkan sebelum menjalankan; lihat tabel keputusan di atas)
K_RENTANG = list(range(2, 9))                              # k = 2..8, sama untuk semua model
EPS_PERSENTIL = [20, 40, 60, 80]                           # eps DBSCAN = persentil ke-q dari k-distance data latih
MIN_SAMPLES_GRID = [5, D_FITUR, 2 * D_FITUR, 4 * D_FITUR]  # 5 (bawaan sklearn), 11, 22, 44 (1x, 2x, 4x jumlah dimensi)
SYARAT_UKURAN_MIN = 5.0                                    # % cluster terkecil minimal
SYARAT_NOISE_MAKS = 20.0                                   # % noise maksimal (DBSCAN)


# Setiap kandidat dibungkus dengan antarmuka yang sama: fit(X), labels_ (label train), predict(X) (label titik baru).
# Label -1 = noise (hanya mungkin pada DBSCAN).
# Argumen k / seed bersifat opsional: tanpa argumen, kelas berperilaku persis seperti di bagian 6 (k = 3, seed = 42).
# Argumen itu hanya dipakai oleh sapuan di bagian 7.

class KMeansKontrol:
    """K-Means lewat antarmuka bagian 6. Tanpa argumen = baseline (k = 3), dipakai untuk memeriksa bahwa fungsi
    evaluasi bagian 6 menghasilkan angka yang sama dengan bagian 5. Dengan k lain dipakai pada sapuan (bagian 7)."""
    def __init__(self, k=None, seed=None):
        self.k = K_BASELINE if k is None else k
        self.seed = SEED if seed is None else seed
    def fit(self, X):
        self.model = KMeans(n_clusters=self.k, n_init=N_INIT, random_state=self.seed).fit(np.asarray(X))
        self.labels_ = self.model.labels_
        return self
    def predict(self, X):
        return self.model.predict(np.asarray(X))


class GMMKandidat:
    """Gaussian Mixture: n_components = k, covariance_type='full' (default), parameter lain default."""
    def __init__(self, k=None, seed=None):
        self.k = K_KANDIDAT if k is None else k
        self.seed = SEED if seed is None else seed
    def fit(self, X):
        # n_init dan random_state disamakan dengan baseline (jumlah restart dan keterulangan), bukan tuning
        self.model = GaussianMixture(n_components=self.k, covariance_type="full",
                                     n_init=N_INIT, random_state=self.seed).fit(np.asarray(X))
        self.labels_ = self.model.predict(np.asarray(X))     # penugasan keras: komponen dengan probabilitas posterior tertinggi
        return self
    def predict(self, X):
        return self.model.predict(np.asarray(X))
    def ekstra(self, X_latih, X_val):
        """Pembanding bawaan GMM untuk sapuan k: BIC (data latih) dan log-likelihood per sampel (fold validasi)."""
        X_latih, X_val = np.asarray(X_latih), np.asarray(X_val)
        return {"BIC (latih, per sampel)": self.model.bic(X_latih) / len(X_latih),
                "log-likelihood validasi (per sampel)": self.model.score(X_val)}


class AgglomerativeKandidat:
    """Hierarchical agglomerative: n_clusters = k, linkage='ward', jarak Euclidean (semua default).
    Tidak punya predict(), sehingga titik baru diberi label titik latih terdekat (1-NN)."""
    def __init__(self, k=None):
        self.k = K_KANDIDAT if k is None else k
    def fit(self, X):
        X = np.asarray(X)
        self.labels_ = AgglomerativeClustering(n_clusters=self.k, linkage="ward").fit_predict(X)
        self.nn_ = NearestNeighbors(n_neighbors=1).fit(X)
        return self
    def predict(self, X):
        _, idx = self.nn_.kneighbors(np.asarray(X))
        return self.labels_[idx[:, 0]]


def eps_dari_knn(X, k):
    """Aturan eps DBSCAN tanpa sapuan: 'lutut' kurva k-distance (jarak ke tetangga ke-k, diurutkan naik).
    Lutut = titik yang paling jauh di bawah garis lurus dari ujung ke ujung kurva (kedua sumbu dinormalisasi).
    Dihitung hanya dari data latih, satu kali, tanpa melihat metrik evaluasi apa pun."""
    d, _ = NearestNeighbors(n_neighbors=k).fit(X).kneighbors(X)     # tetangga ke-1 = titik itu sendiri, sesuai definisi min_samples sklearn
    kd = np.sort(d[:, -1])
    x = np.linspace(0, 1, len(kd))
    y = (kd - kd[0]) / (kd[-1] - kd[0])
    return float(kd[np.argmax(x - y)])


def eps_persentil(X, k, q):
    """eps = persentil ke-q dari jarak ke tetangga ke-k pada data latih (dipakai pada grid kecil bagian 7).
    Dihitung ulang dari data latih tiap fold, jadi tidak ada kebocoran."""
    d, _ = NearestNeighbors(n_neighbors=k).fit(X).kneighbors(X)
    return float(np.percentile(d[:, -1], q))


class DBSCANKandidat:
    """DBSCAN: parameter lain default (metric Euclidean).
    Tanpa argumen: min_samples = 2 x dimensi, eps = lutut kurva k-distance (bagian 6).
    Dengan eps_pct / min_samples: eps = persentil ke-eps_pct dari k-distance (grid kecil bagian 7).
    Titik baru: label inti terdekat bila jaraknya <= eps, selain itu noise (-1), sesuai definisi DBSCAN."""
    def __init__(self, eps_pct=None, min_samples=None):
        self.eps_pct, self.min_samples = eps_pct, min_samples
    def fit(self, X):
        X = np.asarray(X)
        self.min_samples_ = MIN_SAMPLES_DBSCAN if self.min_samples is None else self.min_samples
        self.eps_ = eps_dari_knn(X, self.min_samples_) if self.eps_pct is None else eps_persentil(X, self.min_samples_, self.eps_pct)
        self.model = DBSCAN(eps=self.eps_, min_samples=self.min_samples_).fit(X)
        self.labels_ = self.model.labels_
        self.label_inti_ = self.labels_[self.model.core_sample_indices_]
        self.nn_ = NearestNeighbors(n_neighbors=1).fit(self.model.components_) if len(self.label_inti_) else None
        return self
    def predict(self, X):
        X = np.asarray(X)
        if self.nn_ is None:
            return np.full(len(X), -1)
        d, idx = self.nn_.kneighbors(X)
        return np.where(d[:, 0] <= self.eps_, self.label_inti_[idx[:, 0]], -1)
    def ekstra(self, X_latih, X_val):
        """Silhouette fold validasi bila noise dihitung sebagai kelompok sendiri (tidak dibuang).
        Silhouette biasa membuang noise, sehingga bisa terlalu menguntungkan DBSCAN."""
        lab = self.predict(X_val)
        ok = len(np.unique(lab)) >= 2
        return {"silhouette (noise = kelompok sendiri)": silhouette_score(np.asarray(X_val), lab) if ok else np.nan}


# Daftar kandidat bagian 6 (6.4) dan model yang disapu k-nya di bagian 7 (7.2)
KANDIDAT = {
    "Kandidat 1: GMM":                  GMMKandidat,
    "Kandidat 2: Agglomerative (Ward)": AgglomerativeKandidat,
    "Kandidat 3: DBSCAN":               DBSCANKandidat,
}

MODEL_K = {"K-Means": KMeansKontrol, "GMM": GMMKandidat, "Agglomerative (Ward)": AgglomerativeKandidat}

# Model dengan inisialisasi acak (dipakai pada pemeriksaan stabilitas seed, 7.9)
SEED_MODEL = (KMeansKontrol, GMMKandidat)
