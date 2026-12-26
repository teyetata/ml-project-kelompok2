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


# ===========================================================================
# Bagian 6 dan 7 ML_final_UTS.ipynb: visualisasi kandidat model dan sapuan
# (isi dipindahkan dari sel notebook; gambar disimpan ke results/figures/candidate_models/)
# ===========================================================================

try:
    from .models import K_BASELINE, MODEL_K
except ImportError:
    from models import K_BASELINE, MODEL_K


def plot_proyeksi_kandidat(
    lab_train: pd.Series,
    hasil_kand: Dict,
    P_train: pd.DataFrame,
    ve: np.ndarray,
    pal: Sequence,
    save_dir: Optional[PathLike] = None,
) -> None:
    """Bagian 6.7: proyeksi PCA 2D baseline dan tiap kandidat (warna = label model)."""
    # Proyeksi PCA 2D (PCA dari 5.8, di-fit pada train). Hanya untuk menggambar.
    panel = [("Baseline: K-Means (k=3)", lab_train)] + [(n, h["lab_train"]) for n, h in hasil_kand.items()]
    fig, axes = plt.subplots(1, 4, figsize=(21, 5), sharex=True, sharey=True)
    for ax, (nama, lab) in zip(axes, panel):
        noise = lab.values == -1
        if noise.any():
            ax.scatter(P_train.loc[noise, "PC1"], P_train.loc[noise, "PC2"], s=22, color="black", marker="x",
                       linewidths=0.9, label=f"noise (n={noise.sum()})", zorder=4)
        for c in sorted(set(lab.values) - {-1}):
            m_ = lab.values == c
            ax.scatter(P_train.loc[m_, "PC1"], P_train.loc[m_, "PC2"], s=8, alpha=0.55, color=pal[c % len(pal)],
                       label=f"cluster {c} (n={m_.sum()})")
        ax.set_title(nama, fontsize=10)
        ax.set_xlabel(f"PC1 ({ve[0]:.1%})")
        ax.legend(markerscale=1.8, fontsize=8)
    axes[0].set_ylabel(f"PC2 ({ve[1]:.1%})")
    plt.tight_layout()
    _simpan_gambar(fig, save_dir, "kandidat_proyeksi_pca_2d.png")
    plt.show()


def plot_sapuan_k(sapuan: Dict, save_dir: Optional[PathLike] = None) -> None:
    """Bagian 7.3: grafik sapuan k dan elbow."""
    gaya = {"K-Means": ("o", "-"), "GMM": ("s", "--"), "Agglomerative (Ward)": ("^", ":")}

    def garis(ax, kol, kol_sd, judul):
        for nama in MODEL_K:
            t = sapuan[nama]
            ax.errorbar(t.index, t[kol], yerr=t[kol_sd] if kol_sd else None, marker=gaya[nama][0], ls=gaya[nama][1],
                        capsize=3, label=nama)
        ax.axvline(K_BASELINE, color="gray", lw=0.8, ls=":")
        ax.set_xlabel("k")
        ax.set_title(judul)
        ax.legend(fontsize=8)

    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    garis(axes[0, 0], "sil_rata2", "sil_std", "Silhouette CV (tinggi = baik)")
    garis(axes[0, 1], "db_rata2", "db_std", "Davies-Bouldin CV (rendah = baik)")
    garis(axes[0, 2], "bw_rata2", "bw_std", "Rasio B/W CV (tinggi = baik)")
    garis(axes[1, 0], "sse_rata2", None, "Elbow: SSE per sampel (fold validasi)")
    tg = sapuan["GMM"]
    axes[1, 1].plot(tg.index, tg["bic"], marker="s", ls="--", color="tab:orange")
    axes[1, 1].axvline(K_BASELINE, color="gray", lw=0.8, ls=":")
    axes[1, 1].set_xlabel("k")
    axes[1, 1].set_title("GMM: BIC per sampel pada data latih (rendah = baik)")
    axes[1, 2].plot(tg.index, tg["ll_val"], marker="s", ls="--", color="tab:orange")
    axes[1, 2].axvline(K_BASELINE, color="gray", lw=0.8, ls=":")
    axes[1, 2].set_xlabel("k")
    axes[1, 2].set_title("GMM: log-likelihood per sampel, fold validasi (tinggi = baik)")
    plt.tight_layout()
    _simpan_gambar(fig, save_dir, "sapuan_k_metrik_dan_elbow.png")
    plt.show()


def plot_profil_terpilih(
    lab_pilih: Dict,
    X_train_s: pd.DataFrame,
    P_train: pd.DataFrame,
    ve: np.ndarray,
    save_dir: Optional[PathLike] = None,
) -> None:
    """Bagian 7.10 (gambar): heatmap centroid dan proyeksi PCA konfigurasi terpilih."""
    n_model = len(lab_pilih)
    fig, axes = plt.subplots(1, n_model, figsize=(5.2 * n_model, 5), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (nama, lab) in zip(axes, lab_pilih.items()):
        ada = lab != -1
        cen = X_train_s[ada].groupby(lab[ada]).mean()
        sns.heatmap(cen.T, cmap="coolwarm", center=0, annot=True, fmt=".1f", ax=ax, cbar=False, annot_kws={"fontsize": 7})
        ax.set_title(nama, fontsize=9)
        ax.set_xlabel("cluster")
    plt.suptitle("Centroid (z-score) tiap cluster pada konfigurasi terpilih", y=1.02)
    plt.tight_layout()
    _simpan_gambar(fig, save_dir, "terpilih_centroid_heatmap.png")
    plt.show()

    fig, axes = plt.subplots(1, n_model, figsize=(5.2 * n_model, 4.6), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (nama, lab) in zip(axes, lab_pilih.items()):
        noise = lab.values == -1
        if noise.any():
            ax.scatter(P_train.loc[noise, "PC1"], P_train.loc[noise, "PC2"], s=18, color="black", marker="x", linewidths=0.8, label=f"noise (n={noise.sum()})", zorder=4)
        for c in sorted(set(lab.values) - {-1}):
            m_ = lab.values == c
            ax.scatter(P_train.loc[m_, "PC1"], P_train.loc[m_, "PC2"], s=7, alpha=0.5, color=sns.color_palette("tab10")[c % 10], label=f"cluster {c} (n={m_.sum()})")
        ax.set_title(nama, fontsize=9)
        ax.set_xlabel(f"PC1 ({ve[0]:.1%})")
        ax.legend(markerscale=1.8, fontsize=7)
    axes[0].set_ylabel(f"PC2 ({ve[1]:.1%})")
    plt.suptitle("Proyeksi PCA train (hanya untuk menggambar), warna = cluster", y=1.02)
    plt.tight_layout()
    _simpan_gambar(fig, save_dir, "terpilih_proyeksi_pca_2d.png")
    plt.show()
