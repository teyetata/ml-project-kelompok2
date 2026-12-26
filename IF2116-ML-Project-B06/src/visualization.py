"""Modul visualisasi model clustering baseline (Bagian 5 dari ML_final_UTS.ipynb).

Berisi logika visualisasi asli dari notebook yang dibungkus menjadi fungsi agar
dapat dipanggil dari notebook maupun skrip lain, sekaligus mendukung penyimpanan
otomatis gambar hasil visualisasi ke ``results/figures/``.
"""

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA

try:
    from .data_preprocessing import SEED
except ImportError:
    from data_preprocessing import SEED

PathLike = Union[str, Path]


def _simpan_gambar(
    fig: plt.Figure,
    save_dir: Optional[PathLike],
    filename: str,
) -> Optional[Path]:
    """Simpan figure matplotlib ke ``save_dir/filename`` bila ``save_dir`` diberikan."""
    if save_dir is None:
        return None
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return out_path


def plot_karakteristik_cluster(
    pusat: pd.DataFrame,
    X_train_s: pd.DataFrame,
    lab_train: pd.Series,
    save_dir: Optional[PathLike] = None,
) -> None:
    """Bagian 5.6 (gambar): heatmap centroid dan boxplot sebaran fitur per cluster."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1.1, 1]})

    sns.heatmap(
        pusat.T,
        cmap="coolwarm",
        center=0,
        annot=True,
        fmt=".2f",
        ax=axes[0],
        cbar_kws={"label": "z-score"},
    )
    axes[0].set_xlabel("cluster")
    axes[0].set_title("Centroid tiap cluster (skala z-score)")

    # Boxplot sebaran tiap fitur per cluster (skala z-score, data train)
    panjang = X_train_s.assign(cluster=lab_train).melt(
        id_vars="cluster", var_name="fitur", value_name="z"
    )
    sns.boxplot(
        data=panjang,
        y="fitur",
        x="z",
        hue="cluster",
        palette="tab10",
        fliersize=1.5,
        linewidth=0.8,
        ax=axes[1],
    )
    axes[1].axvline(0, color="gray", lw=0.8)
    axes[1].set_title("Sebaran fitur per cluster (train)")
    axes[1].legend(title="cluster", loc="lower right")

    plt.tight_layout()
    _simpan_gambar(fig, save_dir, "baseline_centroid_dan_boxplot.png")
    plt.show()


def plot_komposisi_region(
    profil_tr: pd.DataFrame,
    lab_train: pd.Series,
    save_dir: Optional[PathLike] = None,
) -> pd.DataFrame:
    """Bagian 5.7 (gambar): heatmap komposisi cluster di tiap region (train)."""
    # Sebaran region di tiap cluster: persentase kota/kabupaten TIAP REGION yang masuk ke tiap cluster (baris = 100%)
    tab_region = pd.crosstab(profil_tr["region_impute"], lab_train, normalize="index") * 100
    tab_region = tab_region.loc[tab_region.max(axis=1).sort_values(ascending=False).index]

    fig = plt.figure(figsize=(6, 7))
    sns.heatmap(
        tab_region,
        annot=True,
        fmt=".0f",
        cmap="Blues",
        cbar_kws={"label": "% kota/kabupaten region itu"},
    )
    plt.xlabel("cluster")
    plt.title("Komposisi cluster di tiap region (train)")
    plt.tight_layout()
    _simpan_gambar(fig, save_dir, "baseline_komposisi_region.png")
    plt.show()
    return tab_region


def plot_proyeksi_pca(
    X_train_s: pd.DataFrame,
    pusat: pd.DataFrame,
    lab_train: pd.Series,
    k: int,
    seed: int = SEED,
    save_dir: Optional[PathLike] = None,
) -> Tuple[PCA, pd.DataFrame, pd.DataFrame, np.ndarray, Sequence]:
    """Bagian 5.8 (gambar 1): proyeksi PCA 2D dengan warna cluster dan centroid."""
    pca = PCA(n_components=2, random_state=seed).fit(X_train_s)
    P_train = pd.DataFrame(pca.transform(X_train_s), index=X_train_s.index, columns=["PC1", "PC2"])
    P_pusat = pd.DataFrame(pca.transform(pusat), columns=["PC1", "PC2"])
    ve = pca.explained_variance_ratio_
    print(f"Varians yang dijelaskan: PC1 {ve[0]:.1%}, PC2 {ve[1]:.1%}, total {ve.sum():.1%}")

    pal = sns.color_palette("tab10", k)
    fig, ax = plt.subplots(figsize=(8, 6))
    for c in range(k):
        m_ = lab_train == c
        ax.scatter(
            P_train.loc[m_, "PC1"],
            P_train.loc[m_, "PC2"],
            s=9,
            alpha=0.55,
            color=pal[c],
            label=f"cluster {c} (n={m_.sum()})",
        )
    ax.scatter(
        P_pusat["PC1"],
        P_pusat["PC2"],
        marker="X",
        s=130,
        c="black",
        edgecolor="white",
        linewidth=1.5,
        label="centroid",
        zorder=5,
    )
    ax.set_title("Train: proyeksi PCA, warna = cluster K-Means")
    ax.set_xlabel(f"PC1 ({ve[0]:.1%})")
    ax.set_ylabel(f"PC2 ({ve[1]:.1%})")
    ax.legend(markerscale=1.5, fontsize=9)
    plt.tight_layout()
    _simpan_gambar(fig, save_dir, "baseline_pca_2d.png")
    plt.show()
    return pca, P_train, P_pusat, ve, pal


def plot_silhouette_dan_ukuran(
    s_train: np.ndarray,
    lab_train: pd.Series,
    m_train: Dict[str, float],
    k: int,
    pal: Optional[Sequence] = None,
    save_dir: Optional[PathLike] = None,
) -> None:
    """Bagian 5.8 (gambar 2): diagram silhouette dan proporsi ukuran cluster (train)."""
    if pal is None:
        pal = sns.color_palette("tab10", k)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={"width_ratios": [1.4, 1]})

    # Diagram silhouette (train): lebar = jumlah titik, panjang = nilai silhouette tiap titik
    ax = axes[0]
    batas_bawah = 10
    for c in range(k):
        sc = np.sort(s_train[lab_train.values == c])
        ax.fill_betweenx(
            np.arange(batas_bawah, batas_bawah + len(sc)),
            0,
            sc,
            color=pal[c],
            alpha=0.8,
        )
        ax.text(-0.04, batas_bawah + len(sc) / 2, f"cluster {c}", ha="right", va="center", fontsize=9)
        batas_bawah += len(sc) + 10
    ax.axvline(
        m_train["silhouette"],
        color="red",
        ls="--",
        label=f"rata-rata = {m_train['silhouette']:.3f}",
    )
    ax.set_yticks([])
    ax.set_xlabel("nilai silhouette")
    ax.set_title("Diagram silhouette (train)")
    ax.legend()

    # Proporsi ukuran cluster (train)
    (lab_train.value_counts(normalize=True).sort_index() * 100).plot.bar(
        ax=axes[1], rot=0, color="#4C78A8"
    )
    axes[1].set_xlabel("cluster")
    axes[1].set_ylabel("% baris")
    axes[1].set_title("Proporsi ukuran cluster (train)")

    plt.tight_layout()
    _simpan_gambar(fig, save_dir, "baseline_silhouette_dan_ukuran.png")
    plt.show()
