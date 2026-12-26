"""Modul definisi dan inisialisasi model eksperimen (Bagian 5 dari ML_final_UTS.ipynb).

Menyediakan konstanta dan fungsi inisialisasi model clustering untuk eksperimen.
Saat ini berisi definisi awal model baseline: K-Means dengan jumlah cluster
tetap ``k = 3`` dan parameter default scikit-learn kecuali ``n_init`` dan
``random_state`` yang dikunci demi keterulangan hasil.
"""

from typing import Any, Dict

from sklearn.cluster import KMeans

try:
    from .data_preprocessing import SEED
except ImportError:
    from data_preprocessing import SEED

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
