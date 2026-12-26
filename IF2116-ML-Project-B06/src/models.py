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


# ---------------------------------------------------------------------------
# Milestone 2: Kandidat model tambahan (GMMTerkendala dan HDBSCANKandidat)
# (disalin dari Bagian 8.2–8.3 ML_final_M2_M3_M4_M5_rev_run.ipynb tanpa mengubah inti kode)
# ---------------------------------------------------------------------------

import warnings
import sklearn
from sklearn.cluster import BisectingKMeans, Birch
from sklearn.decomposition import PCA
from sklearn.mixture import BayesianGaussianMixture

try:
    from sklearn.cluster import HDBSCAN
except ImportError as e:
    raise ImportError(
        "sklearn.cluster.HDBSCAN membutuhkan scikit-learn >= 1.3. "
        f"Versi terpasang: {sklearn.__version__}. Jalankan: pip install -U scikit-learn"
    ) from e

# Konstanta Milestone 2 (Tabel 3.4, 4.2, 4.4; ditetapkan sebelum eksekusi)
TIPE_KOV = ["tied", "diag", "spherical"]                  # Kandidat 4
MAX_ITER_BAWAAN = 100                                     # bawaan sklearn, dipertahankan
MAX_ITER_SENSITIVITAS = 500                               # hanya bila EM tidak konvergen (Tabel 3.4 butir 8)
HDB_MIN_CLUSTER = [70, 140, 280]                          # ~2,5%, 5%, 10% dari 2.760 baris latih per fold
HDB_MIN_SAMPLES = [D_FITUR, 2 * D_FITUR, 4 * D_FITUR]     # 11, 22, 44
HDB_METODE = ["eom", "leaf"]
HDB_ACUAN = {"min_cluster_size": 140, "min_samples": 22, "metode": "eom"}   # konfigurasi acuan (T1)


class GMMTerkendala:
    """Kandidat 4. covariance_type: 'tied', 'diag', 'spherical' (dan 'full' untuk pembanding pada k yang sama).
    Parameter lain disamakan dengan GMM full Milestone 1."""
    def __init__(self, k=None, covariance_type="tied", seed=None, max_iter=MAX_ITER_BAWAAN):
        self.k = K_BASELINE if k is None else k
        self.covariance_type = covariance_type
        self.seed = SEED if seed is None else seed
        self.max_iter = max_iter
    def fit(self, X):
        self.model = GaussianMixture(n_components=self.k, covariance_type=self.covariance_type, n_init=N_INIT,
                                     max_iter=self.max_iter, random_state=self.seed).fit(np.asarray(X))
        self.labels_ = self.model.predict(np.asarray(X))
        return self
    def predict(self, X):
        return self.model.predict(np.asarray(X))
    def predict_proba(self, X):
        return self.model.predict_proba(np.asarray(X))
    def ekstra(self, X_latih, X_val):
        X_latih, X_val = np.asarray(X_latih), np.asarray(X_val)
        p = self.model.predict_proba(X_val).max(axis=1)
        return {"BIC (latih, per sampel)": self.model.bic(X_latih) / len(X_latih),
                "log-likelihood validasi (per sampel)": self.model.score(X_val),
                "konvergen (EM)": float(self.model.converged_),
                "iterasi EM": float(self.model.n_iter_),
                "posterior maks (median)": float(np.median(p)),
                "posterior maks (P10)": float(np.percentile(p, 10))}


class HDBSCANKandidat:
    """Kandidat 5. Parameter bawaan kecuali min_cluster_size, min_samples, dan cluster_selection_method.
    Titik baru: label titik latih terdekat (1-NN), termasuk noise (-1). Deterministik."""
    def __init__(self, min_cluster_size=None, min_samples=None, metode="eom"):
        self.min_cluster_size = HDB_ACUAN["min_cluster_size"] if min_cluster_size is None else min_cluster_size
        self.min_samples = HDB_ACUAN["min_samples"] if min_samples is None else min_samples
        self.metode = metode
    def fit(self, X):
        X = np.asarray(X)
        self.model = HDBSCAN(min_cluster_size=self.min_cluster_size, min_samples=self.min_samples,
                             cluster_selection_method=self.metode, metric="euclidean",
                             cluster_selection_epsilon=0.0, allow_single_cluster=False).fit(X)
        self.labels_ = np.asarray(self.model.labels_)
        self.nn_ = NearestNeighbors(n_neighbors=1).fit(X)
        return self
    def predict(self, X):
        _, idx = self.nn_.kneighbors(np.asarray(X))
        return self.labels_[idx[:, 0]]
    def ekstra(self, X_latih, X_val):
        lab = self.predict(X_val)
        ok = len(np.unique(lab)) >= 2
        return {"silhouette (noise = kelompok sendiri)": silhouette_score(np.asarray(X_val), lab) if ok else np.nan}


SEED_MODEL_M2 = SEED_MODEL + (GMMTerkendala,)

# Model kandidat terpilih dari Milestone 1 & Milestone 2 untuk eksperimen P10 (Milestone 3)
MODEL_P10 = {
    "Baseline: K-Means (k=3)":     (KMeansKontrol,  {"k": K_BASELINE}),
    "K-Means (k=2)":               (KMeansKontrol,  {"k": 2}),
    "Kandidat 4b: GMM diag (k=2)": (GMMTerkendala,  {"k": 2, "covariance_type": "diag"}),
}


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


# ---------------------------------------------------------------------------
# Milestone 4: Tiga kelas model clustering lanjutan (P11)
# (disalin dari Bagian 21.1 ML_final_M2_M3_M4_M5_rev_run.ipynb tanpa mengubah inti kode)
# ---------------------------------------------------------------------------

BIRCH_REL_THRESH_M4 = 0.20           # threshold relatif BIRCH (proporsional terhadap skala median jarak fold latih)
BIRCH_BRANCHING_M4  = 50
BGMM_N_INIT_M4      = 5
BGMM_MAX_ITER_M4    = 300


class BisectingKMeansKandidat:
    '''Model Lanjutan 1: Bisecting K-Means (divisive hierarchical-centroid clustering).'''
    def __init__(self, k=2, seed=None, n_init=N_INIT):
        self.k = k
        self.seed = SEED if seed is None else seed
        self.n_init = n_init
    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.model = BisectingKMeans(
            n_clusters=self.k, n_init=self.n_init, bisecting_strategy="biggest_inertia", random_state=self.seed
        ).fit(X)
        self.labels_ = np.asarray(self.model.labels_)
        return self
    def predict(self, X):
        return np.asarray(self.model.predict(np.asarray(X, dtype=float)))


class BirchKandidat:
    '''Model Lanjutan 2: BIRCH (CF-Tree Hierarchical Clustering) dengan threshold adaptif skala data latih
    dan pengaman otomatis anti-kolaps agar jumlah subcluster selalu >= k pada ruang bernorma kecil (L2/NMF).'''
    def __init__(self, k=2, rel_threshold=BIRCH_REL_THRESH_M4, branching_factor=BIRCH_BRANCHING_M4):
        self.k = k
        self.rel_threshold = rel_threshold
        self.branching_factor = branching_factor
    def fit(self, X):
        X = np.asarray(X, dtype=float)
        med_r = float(np.median(np.linalg.norm(X - X.mean(axis=0), axis=1)))
        thr = float(np.clip(self.rel_threshold * med_r, 0.005, 0.80))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(4):
                mdl = Birch(n_clusters=self.k, threshold=thr, branching_factor=self.branching_factor).fit(X)
                if len(mdl.subcluster_centers_) >= self.k and len(np.unique(mdl.labels_)) >= self.k:
                    break
                thr *= 0.5
        self.threshold_ = thr
        self.model = mdl
        self.labels_ = np.asarray(self.model.labels_)
        self.n_subclusters_ = int(len(self.model.subcluster_centers_))
        return self
    def predict(self, X):
        return np.asarray(self.model.predict(np.asarray(X, dtype=float)))


class BayesianGMMKandidat:
    '''Model Lanjutan 3: Variational Bayesian GMM (covariance_type='diag', Dirichlet Process prior).'''
    def __init__(self, k=2, covariance_type="diag", seed=None, n_init=BGMM_N_INIT_M4, max_iter=BGMM_MAX_ITER_M4):
        self.k = k
        self.covariance_type = covariance_type
        self.seed = SEED if seed is None else seed
        self.n_init = n_init
        self.max_iter = max_iter
    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.model = BayesianGaussianMixture(
            n_components=self.k,
            covariance_type=self.covariance_type,
            weight_concentration_prior_type="dirichlet_process",
            weight_concentration_prior=1.0,
            n_init=self.n_init,
            max_iter=self.max_iter,
            random_state=self.seed,
        ).fit(X)
        self.labels_ = np.asarray(self.model.predict(X))
        return self
    def predict(self, X):
        return np.asarray(self.model.predict(np.asarray(X, dtype=float)))
    def predict_proba(self, X):
        return self.model.predict_proba(np.asarray(X, dtype=float))
    def ekstra(self, X_latih, X_val):
        X_val = np.asarray(X_val, dtype=float)
        p = self.model.predict_proba(X_val).max(axis=1)
        return {
            "log-likelihood validasi (per sampel)": float(self.model.score(X_val)),
            "konvergen (VI)": float(self.model.converged_),
            "iterasi VI": float(self.model.n_iter_),
            "posterior maks (median)": float(np.median(p)),
            "posterior maks (P10)": float(np.percentile(p, 10)),
            "bobot komponen min": float(self.model.weights_.min()),
        }


SEED_MODEL_M4 = (KMeansKontrol, BisectingKMeansKandidat, BayesianGMMKandidat)

MODEL_LANJUTAN_M4 = {
    "Bisecting K-Means": BisectingKMeansKandidat,
    "BIRCH":             BirchKandidat,
    "Bayesian GMM diag": BayesianGMMKandidat,
}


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


# ---------------------------------------------------------------------------
# Milestone 5: Kelas Finalis (F1-F4)
# (disalin dari Bagian M5.2 ML_final_M2_M3_M4_M5_rev_run.ipynb tanpa mengubah inti kode)
# ---------------------------------------------------------------------------

FITUR11 = ["tc", "cres", "csor", "msw_pc", "sor", "organic", "paper", "glass", "plastic", "metal", "other"]
FITUR7 = ["tc", "msw_pc", "sor", "organic", "paper", "glass", "other"]
FINALIS_M5 = {
    "F1": dict(nama="K-Means, 11 fitur (M1)", jenis="kmeans", fitur=FITUR11, pca=None),
    "F2": dict(nama="GMM diag, 11 fitur (M2)", jenis="gmm", fitur=FITUR11, pca=None),
    "F3": dict(nama="K-Means, 7 fitur (M3)", jenis="kmeans", fitur=FITUR7, pca=None),
    "F4": dict(nama="K-Means, PCA dari 7 fitur (M4)", jenis="kmeans", fitur=FITUR7, pca=0.80),
}


class Finalis:
    """Satu kelas untuk finalis F1-F4 pada Milestone 5."""
    def __init__(self, kode, k, fitur=None, pca=None, finalis_cfg=None):
        s = (FINALIS_M5 if finalis_cfg is None else finalis_cfg)[kode]
        self.kode, self.k, self.jenis = kode, k, s["jenis"]
        self.fitur = list(fitur or s["fitur"])
        self.n_pca = s["pca"] if pca is None else pca
    def ruang(self, Z11):
        X = np.asarray(Z11[self.fitur], dtype=float)
        return X if self.pca is None else self.pca.transform(X)
    def fit(self, Z11):
        X = np.asarray(Z11[self.fitur], dtype=float)
        self.pca = None if self.n_pca is None else PCA(n_components=self.n_pca, svd_solver="full", random_state=SEED).fit(X)
        X = self.ruang(Z11)
        if self.jenis == "kmeans":
            self.m = KMeans(n_clusters=self.k, n_init=N_INIT, random_state=SEED).fit(X)
        else:
            self.m = GaussianMixture(n_components=self.k, covariance_type="diag", n_init=N_INIT, random_state=SEED).fit(X)
        return self
    def label(self, Z11):
        return self.m.predict(self.ruang(Z11))
    def pusat(self):
        return self.m.cluster_centers_ if self.jenis == "kmeans" else self.m.means_
