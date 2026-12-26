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




# ===========================================================================
# Milestone 2 sampai 5 (ML_final_M2_M3_M4_M5_rev_run.ipynb): visualisasi
# (isi kode visualisasi dipindahkan apa adanya dari notebook; gambar disimpan
# ke ``save_dir``, mis. ``results/figures/milestone_2/`` s.d. ``milestone_5/``)
# ===========================================================================

from typing import Any
from scipy.stats import gaussian_kde

try:
    from .evaluation import layak_dbscan
    from .feature_engineering import FITUR_ENG_BARU, FITUR_M3_TERPILIH
    from .models import K_BASELINE, MODEL_P10, SYARAT_NOISE_MAKS, SYARAT_UKURAN_MIN, TIPE_KOV
except ImportError:
    from evaluation import layak_dbscan
    from feature_engineering import FITUR_ENG_BARU, FITUR_M3_TERPILIH
    from models import K_BASELINE, MODEL_P10, SYARAT_NOISE_MAKS, SYARAT_UKURAN_MIN, TIPE_KOV

K_UJI_M4 = [2, 3]



def plot_m2_sapuan_gmm(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 Bagian 9.2: grafik sapuan GMM terkendala."""
    _fig_dir = Path(save_dir) if save_dir is not None else None
    if _fig_dir is not None:
        _fig_dir.mkdir(parents=True, exist_ok=True)
    def simpan_gambar(nama):
        if _fig_dir is not None:
            plt.savefig(_fig_dir / f"m2_{nama}.png", dpi=150, bbox_inches="tight")
    CACHE = ctx["CACHE"]
    SAPUAN = ctx["SAPUAN"]
    warna = {"tied": "tab:blue", "diag": "tab:green", "spherical": "tab:red"}
    gaya_t = {"tied": ("o", "-"), "diag": ("s", "--"), "spherical": ("^", ":")}

    def titik_full(kol_cv, fn=lambda x: x.mean()):
        ks = sorted(k for (fam, k) in CACHE if fam == "GMM full")
        return ks, [fn(CACHE[("GMM full", k)][kol_cv]) for k in ks]

    def garis_sapuan(ax, kol, kol_sd, judul, kol_full=None):
        for tipe in TIPE_KOV:
            t = SAPUAN[tipe]
            ax.errorbar(t.index, t[kol], yerr=t[kol_sd] if kol_sd else None, marker=gaya_t[tipe][0], ls=gaya_t[tipe][1],
                        color=warna[tipe], capsize=3, label=tipe)
        if kol_full:
            ks, v = titik_full(kol_full)
            ax.plot(ks, v, "kx", ms=9, mew=2, ls="none", label="full (M1)")
        ax.axvline(K_BASELINE, color="gray", lw=0.8, ls=":")
        ax.set_xlabel("k")
        ax.set_title(judul, fontsize=10)
        ax.legend(fontsize=8)

    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    garis_sapuan(axes[0, 0], "sil_rata2", "sil_std", "Silhouette CV (tinggi = baik)", "silhouette")
    garis_sapuan(axes[0, 1], "db_rata2", "db_std", "Davies-Bouldin CV (rendah = baik)", "davies_bouldin")
    garis_sapuan(axes[0, 2], "neg_rata2", "neg_std", "% sampel silhouette < 0 (rendah = baik)", "% sampel silhouette < 0")
    garis_sapuan(axes[1, 0], "bic", None, "BIC latih per sampel (rendah = baik)", "BIC (latih, per sampel)")
    garis_sapuan(axes[1, 1], "ll_val", None, "Log-likelihood validasi per sampel (tinggi = baik)", "log-likelihood validasi (per sampel)")
    garis_sapuan(axes[1, 2], "pct_terkecil", None, "% cluster terkecil (fold validasi)", "% cluster terkecil")
    axes[1, 2].axhline(SYARAT_UKURAN_MIN, color="red", lw=1, ls="--")
    plt.tight_layout()
    simpan_gambar("sapuan_gmm_terkendala")
    plt.show()
    return ctx


def plot_m2_hdbscan_grid(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 Bagian 9.3: grafik % noise vs silhouette grid HDBSCAN."""
    _fig_dir = Path(save_dir) if save_dir is not None else None
    if _fig_dir is not None:
        _fig_dir.mkdir(parents=True, exist_ok=True)
    def simpan_gambar(nama):
        if _fig_dir is not None:
            plt.savefig(_fig_dir / f"m2_{nama}.png", dpi=150, bbox_inches="tight")
    CV_HDB = ctx["CV_HDB"]
    # Grafik: hubungan % noise dan silhouette (noise = kelompok sendiri) untuk 18 konfigurasi HDBSCAN
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for key, cv in CV_HDB.items():
        x = cv["% noise"].mean()
        y = cv["silhouette (noise = kelompok sendiri)"].mean()
        if np.isnan(y):
            continue
        ok = layak_dbscan(cv)
        ax.scatter(x, y, s=40 + 25 * cv["n_cluster"].mean(), color="tab:green" if ok else "tab:gray",
                   edgecolor="black", alpha=0.8, marker="o" if key[2] == "eom" else "s")
        ax.annotate(f"{key[0]}/{key[1]}", (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.axvline(SYARAT_NOISE_MAKS, color="red", ls="--", lw=1)
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("% noise (rata-rata fold validasi)")
    ax.set_ylabel("Silhouette (noise = kelompok sendiri)")
    ax.set_title("Grid HDBSCAN: bulat = eom, kotak = leaf; hijau = memenuhi syarat\nlabel = min_cluster_size/min_samples; ukuran titik ~ jumlah cluster")
    plt.tight_layout()
    simpan_gambar("hdbscan_grid")
    plt.show()
    return ctx


def plot_m2_perbandingan_terpilih(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 Bagian 10.1: grafik perbandingan konfigurasi terpilih."""
    _fig_dir = Path(save_dir) if save_dir is not None else None
    if _fig_dir is not None:
        _fig_dir.mkdir(parents=True, exist_ok=True)
    def simpan_gambar(nama):
        if _fig_dir is not None:
            plt.savefig(_fig_dir / f"m2_{nama}.png", dpi=150, bbox_inches="tight")
    CV_ALL = ctx["CV_ALL"]
    KONFIG_ANALISIS = ctx["KONFIG_ANALISIS"]
    KONFIG_M1 = ctx["KONFIG_M1"]
    NAMA_BASE = ctx["NAMA_BASE"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), sharey=True)
    nama_list = list(CV_ALL)[::-1]
    for ax, (kol, judul) in zip(axes, [("silhouette", "Silhouette CV (tinggi = baik)"), ("% sampel silhouette < 0", "% sampel silhouette < 0 (rendah = baik)"),
                                        ("davies_bouldin", "Davies-Bouldin CV (rendah = baik)")]):
        rata = [CV_ALL[n][kol].mean(skipna=False) for n in nama_list]
        sd = [CV_ALL[n][kol].std(ddof=1, skipna=False) for n in nama_list]
        warna_b = ["tab:gray" if n == NAMA_BASE else ("tab:orange" if n in KONFIG_M1 else ("tab:purple" if n in KONFIG_ANALISIS else "tab:blue")) for n in nama_list]
        ax.barh(range(len(nama_list)), np.nan_to_num(rata), xerr=np.nan_to_num(sd), color=warna_b, capsize=3)
        ax.set_yticks(range(len(nama_list)))
        ax.set_yticklabels(nama_list, fontsize=8)
        ax.set_title(judul, fontsize=10)
    plt.suptitle("Konfigurasi terpilih (abu-abu = baseline, oranye = Milestone 1, biru = Milestone 2, ungu = HDBSCAN analisis saja)", y=1.02)
    plt.tight_layout()
    simpan_gambar("perbandingan_terpilih")
    plt.show()
    return ctx


def plot_m2_ari_antarmodel(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 Bagian 10.2: heatmap ARI antar-partisi (train)."""
    _fig_dir = Path(save_dir) if save_dir is not None else None
    if _fig_dir is not None:
        _fig_dir.mkdir(parents=True, exist_ok=True)
    def simpan_gambar(nama):
        if _fig_dir is not None:
            plt.savefig(_fig_dir / f"m2_{nama}.png", dpi=150, bbox_inches="tight")
    ari_tab = ctx["ari_tab"]
    nama_ = ctx["nama_"]
    fig, ax = plt.subplots(figsize=(1.0 * len(nama_) + 4, 0.8 * len(nama_) + 3))
    sns.heatmap(ari_tab, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, ax=ax, cbar_kws={"label": "ARI"}, annot_kws={"fontsize": 8})
    ax.set_title("ARI antar-partisi (train)")
    plt.tight_layout()
    simpan_gambar("ari_antarmodel")
    plt.show()
    return ctx


def plot_m2_perbandingan_k234(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 Bagian 10.6: grafik perbandingan deskriptif k = 2, 3, 4."""
    _fig_dir = Path(save_dir) if save_dir is not None else None
    if _fig_dir is not None:
        _fig_dir.mkdir(parents=True, exist_ok=True)
    def simpan_gambar(nama):
        if _fig_dir is not None:
            plt.savefig(_fig_dir / f"m2_{nama}.png", dpi=150, bbox_inches="tight")
    AMBANG_ARI_SUBSAMPEL = ctx["AMBANG_ARI_SUBSAMPEL"]
    DESK = ctx["DESK"]
    KEL_DESK = ctx["KEL_DESK"]
    K_DESKRIPTIF = ctx["K_DESKRIPTIF"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for nama in KEL_DESK:
        d = DESK[DESK["Keluarga"] == nama]
        axes[0].errorbar(d["k"], d["sil_rata2"], yerr=d["sil_std"], marker="o", capsize=3, label=nama)
        axes[1].plot(d["k"], d["ari_sub"], marker="o", label=nama)
        axes[2].plot(d["k"], d["ami_geo"], marker="o", label=nama)
    for ax, jd in zip(axes, ["Silhouette CV (tinggi = baik)", "ARI subsampel 80% (tinggi = stabil)", "AMI terhadap geo (deskriptif)"]):
        ax.set_title(jd, fontsize=10); ax.set_xlabel("k"); ax.set_xticks(K_DESKRIPTIF)
    axes[1].axhline(AMBANG_ARI_SUBSAMPEL, color="red", lw=0.8, ls="--")
    axes[0].legend(fontsize=8)
    plt.suptitle("Perbandingan deskriptif pada k = 2, 3, 4 (tanpa pemilihan k)", y=1.02)
    plt.tight_layout()
    simpan_gambar("perbandingan_k234")
    plt.show()
    return ctx


def plot_m2_profil_klaster(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M2 Bagian 11.3: heatmap centroid dan proyeksi PCA 2D klaster."""
    _fig_dir = Path(save_dir) if save_dir is not None else None
    if _fig_dir is not None:
        _fig_dir.mkdir(parents=True, exist_ok=True)
    def simpan_gambar(nama):
        if _fig_dir is not None:
            plt.savefig(_fig_dir / f"m2_{nama}.png", dpi=150, bbox_inches="tight")
    NAMA_11 = ctx["NAMA_11"]
    PROFIL_KLASTER = ctx["PROFIL_KLASTER"]
    X_train_s = ctx["X_train_s"]
    lab_semua = ctx["lab_semua"]
    tampil = [n for n in NAMA_11 if n in PROFIL_KLASTER]
    if tampil:
        fig, axes = plt.subplots(1, len(tampil), figsize=(4.8 * len(tampil), 5), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, nama in zip(axes, tampil):
            sns.heatmap(PROFIL_KLASTER[nama]["centroid"].T, cmap="coolwarm", center=0, annot=True, fmt=".1f", ax=ax, cbar=False, annot_kws={"fontsize": 7})
            ax.set_title(nama, fontsize=8)
            ax.set_xlabel("cluster")
        plt.suptitle("Centroid (z-score) tiap cluster", y=1.02)
        plt.tight_layout()
        simpan_gambar("profil_centroid")
        plt.show()

    # Proyeksi PCA (di-fit pada train; hanya untuk menggambar)
    pca = PCA(n_components=3, random_state=SEED).fit(X_train_s)
    SKOR_PC = pd.DataFrame(pca.transform(X_train_s), index=X_train_s.index, columns=["PC1", "PC2", "PC3"])
    ve = pca.explained_variance_ratio_
    print(f"\nVarians dijelaskan PCA (train): PC1 {ve[0]:.1%}, PC2 {ve[1]:.1%}, PC3 {ve[2]:.1%}")
    if tampil:
        fig, axes = plt.subplots(1, len(tampil), figsize=(4.8 * len(tampil), 4.6), sharex=True, sharey=True)
        axes = np.atleast_1d(axes)
        for ax, nama in zip(axes, tampil):
            lab = lab_semua[nama]
            noise = lab.values == -1
            if noise.any():
                ax.scatter(SKOR_PC.loc[noise, "PC1"], SKOR_PC.loc[noise, "PC2"], s=14, color="black", marker="x", linewidths=0.8, label=f"noise (n={noise.sum()})", zorder=4)
            for c in sorted(set(lab.values) - {-1}):
                mm = lab.values == c
                ax.scatter(SKOR_PC.loc[mm, "PC1"], SKOR_PC.loc[mm, "PC2"], s=7, alpha=0.5, color=sns.color_palette("tab10")[c % 10], label=f"cluster {c} (n={mm.sum()})")
            ax.set_title(nama, fontsize=8)
            ax.set_xlabel(f"PC1 ({ve[0]:.1%})")
            ax.legend(markerscale=1.8, fontsize=7)
        axes[0].set_ylabel(f"PC2 ({ve[1]:.1%})")
        plt.suptitle("Proyeksi PCA train (hanya untuk menggambar), warna = cluster", y=1.02)
        plt.tight_layout()
        simpan_gambar("proyeksi_pca")
        plt.show()
    if "SKOR_PC" in locals(): ctx["SKOR_PC"] = SKOR_PC
    if "pca" in locals(): ctx["pca"] = pca
    if "ve" in locals(): ctx["ve"] = ve
    return ctx


def plot_m3_feature_analysis(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M3 Bagian 14.2: korelasi, VIF, dan distribusi 11 fitur original."""
    _fig_dir = Path(save_dir) if save_dir is not None else None
    if _fig_dir is not None:
        _fig_dir.mkdir(parents=True, exist_ok=True)
    def simpan_gambar_m3(nama):
        if _fig_dir is not None:
            plt.savefig(_fig_dir / f"m3_{nama}.png", dpi=150, bbox_inches="tight")
    X_train_s = ctx["X_train_s"]
    pr_tr_m3 = ctx["pr_tr_m3"]
    vif_orig = ctx["vif_orig"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2), gridspec_kw={"width_ratios": [1.35, 1]})
    sns.heatmap(pr_tr_m3, cmap="coolwarm", center=0, vmin=-1, vmax=1, annot=True, fmt=".2f",
                annot_kws={"size": 8}, ax=axes[0], cbar_kws={"label": "Korelasi Pearson"})
    axes[0].set_title("Matriks Korelasi 11 Fitur Original (Data Latih, z-score)", fontsize=11)

    vif_ord = vif_orig.sort_values(ascending=True)
    col_vif = ["#E45756" if v >= 3.0 else "#4C78A8" for v in vif_ord.values]
    axes[1].barh(vif_ord.index, vif_ord.values, color=col_vif, alpha=0.88)
    axes[1].axvline(3.0, color="crimson", ls="--", lw=1.1, label="Ambang perhatian VIF = 3,0")
    axes[1].set_xlabel("Variance Inflation Factor (VIF)")
    axes[1].set_title("Multikolinearitas (VIF) 11 Fitur Original (Data Latih)", fontsize=11)
    axes[1].legend(fontsize=8.5)
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    simpan_gambar_m3("feature_analysis_korelasi_vif")
    plt.show()

    # Distribusi 11 fitur original sesudah preprocessing (z-score)
    fig, ax = plt.subplots(figsize=(12, 4.8))
    sns.boxplot(data=X_train_s.melt(var_name="Fitur", value_name="z-score"),
                x="Fitur", y="z-score", color="#4C78A8", fliersize=1.5, ax=ax)
    ax.axhline(0, color="gray", ls="--", lw=0.8)
    ax.set_title("Sebaran 11 Fitur Original Setelah Preprocessing (Data Latih, Skala z-score)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    simpan_gambar_m3("feature_analysis_distribusi")
    plt.show()
    return ctx


def plot_m3_permutation_importance(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M3 Bagian 14.3: grafik Unsupervised Permutation Feature Importance."""
    _fig_dir = Path(save_dir) if save_dir is not None else None
    if _fig_dir is not None:
        _fig_dir.mkdir(parents=True, exist_ok=True)
    def simpan_gambar_m3(nama):
        if _fig_dir is not None:
            plt.savefig(_fig_dir / f"m3_{nama}.png", dpi=150, bbox_inches="tight")
    perm_ari_df = ctx["perm_ari_df"]
    perm_sil_df = ctx["perm_sil_df"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
    ord_s = perm_sil_df.sort_values("Rata-rata ΔSil", ascending=True).index
    perm_sil_df.loc[ord_s, list(MODEL_P10.keys())].plot.barh(ax=axes[0], width=0.75)
    axes[0].axvline(0, color="black", lw=0.8)
    axes[0].set_title("Permutation Importance: Penurunan Silhouette (ΔSil ↑ = lebih penting)")
    axes[0].set_xlabel("Rata-rata ΔSilhouette (5 fold validasi, 30 pengulangan)")
    axes[0].legend(fontsize=8); axes[0].grid(axis="x", alpha=0.3)

    ord_a = perm_ari_df.sort_values("Rata-rata (1-ARI)", ascending=True).index
    perm_ari_df.loc[ord_a, list(MODEL_P10.keys())].plot.barh(ax=axes[1], width=0.75)
    axes[1].set_title("Permutation Importance: Pergeseran Partisi (1 - ARI ↑ = lebih menentukan)")
    axes[1].set_xlabel("Rata-rata (1 - ARI) (5 fold validasi, 30 pengulangan)")
    axes[1].legend(fontsize=8); axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    simpan_gambar_m3("permutation_importance_orig")
    plt.show()
    return ctx


def plot_m3_feature_engineering(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M3 Bagian 15: distribusi 4 fitur rekayasa & korelasi 15 fitur."""
    _fig_dir = Path(save_dir) if save_dir is not None else None
    if _fig_dir is not None:
        _fig_dir.mkdir(parents=True, exist_ok=True)
    def simpan_gambar_m3(nama):
        if _fig_dir is not None:
            plt.savefig(_fig_dir / f"m3_{nama}.png", dpi=150, bbox_inches="tight")
    X_tr_eng_i = ctx["X_tr_eng_i"]
    X_tr_eng_s = ctx["X_tr_eng_s"]
    corr_15 = ctx["corr_15"]
    fig, axes = plt.subplots(2, 4, figsize=(17, 6.5))
    for j, col in enumerate(FITUR_ENG_BARU):
        sns.histplot(X_tr_eng_i[col], bins=35, ax=axes[0, j], color="#4C78A8")
        axes[0, j].set_title(f"{col} (asli; skew={X_tr_eng_i[col].skew():.2f})", fontsize=9.5)
        axes[0, j].set_xlabel("")
        sns.histplot(X_tr_eng_s[col], bins=35, ax=axes[1, j], color="#54A24B")
        axes[1, j].set_title(f"{col} (PP; skew={X_tr_eng_s[col].skew():.2f})", fontsize=9.5)
        axes[1, j].set_xlabel("z-score")
    plt.suptitle("Distribusi 4 Fitur Rekayasa Sebelum (Atas) dan Sesudah Preprocessing (Bawah)", y=1.01, fontsize=12)
    plt.tight_layout()
    simpan_gambar_m3("feature_engineering_distribusi")
    plt.show()

    plt.figure(figsize=(11, 9))
    sns.heatmap(corr_15, cmap="coolwarm", center=0, vmin=-1, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 7.5})
    plt.title("Matriks Korelasi 15 Fitur (Experiment B: Original + Engineered, Data Latih)")
    plt.tight_layout()
    simpan_gambar_m3("korelasi_15_fitur")
    plt.show()
    return ctx


def plot_m3_perbandingan_eksperimen(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M3 Bagian 17.3: grafik perbandingan Experiment A, B, C, dan D."""
    _fig_dir = Path(save_dir) if save_dir is not None else None
    if _fig_dir is not None:
        _fig_dir.mkdir(parents=True, exist_ok=True)
    def simpan_gambar_m3(nama):
        if _fig_dir is not None:
            plt.savefig(_fig_dir / f"m3_{nama}.png", dpi=150, bbox_inches="tight")
    AMBANG_ARI_SUBSAMPEL = ctx["AMBANG_ARI_SUBSAMPEL"]
    KONDISI_M3 = ctx["KONDISI_M3"]
    tabel_m3_angka = ctx["tabel_m3_angka"]
    tabel_stab_ami_m3 = ctx["tabel_stab_ami_m3"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    urutan_exp = list(KONDISI_M3.keys())
    label_pdk  = ["Exp A\nOriginal (11)", "Exp B\nEngineered (15)", "Exp C\nSelected", "Exp D\nEng + Selected"]
    x = np.arange(len(urutan_exp))
    width = 0.25
    warna_m = ["#4C78A8", "#F58518", "#54A24B"]

    for idx_m, (nama_mod, cw) in enumerate(zip(MODEL_P10.keys(), warna_m)):
        sub_c = tabel_m3_angka[tabel_m3_angka["Model"] == nama_mod].set_index("Kondisi Fitur").loc[urutan_exp]
        sub_s = tabel_stab_ami_m3[tabel_stab_ami_m3["Model"] == nama_mod].set_index("Kondisi Fitur").loc[urutan_exp]
        off = (idx_m - 1) * width
        axes[0].bar(x + off, sub_c["sil_mean"], width, yerr=sub_c["sil_std"], capsize=3, label=nama_mod, color=cw, alpha=0.88)
        axes[1].bar(x + off, sub_c["db_mean"],  width, yerr=sub_c["db_std"],  capsize=3, label=nama_mod, color=cw, alpha=0.88)
        axes[2].bar(x + off, sub_s["ARI_sub_mean"], width, label=nama_mod, color=cw, alpha=0.88)

    axes[0].axhline(0.25, color="crimson", ls="--", lw=1.0, label="Ambang struktur lemah (0,25)")
    axes[0].set_title("Silhouette CV (↑ lebih baik)", fontsize=11)
    axes[0].set_xticks(x); axes[0].set_xticklabels(label_pdk, fontsize=9)
    axes[0].set_ylabel("Silhouette (5-fold CV)")
    axes[0].legend(fontsize=7.5); axes[0].grid(axis="y", alpha=0.3)

    axes[1].set_title("Davies-Bouldin CV (↓ lebih baik)", fontsize=11)
    axes[1].set_xticks(x); axes[1].set_xticklabels(label_pdk, fontsize=9)
    axes[1].set_ylabel("Davies-Bouldin (5-fold CV)")
    axes[1].legend(fontsize=7.5); axes[1].grid(axis="y", alpha=0.3)

    axes[2].axhline(AMBANG_ARI_SUBSAMPEL, color="crimson", ls="--", lw=1.0, label=f"Ambang stabilitas ({AMBANG_ARI_SUBSAMPEL:.2f})")
    axes[2].set_title("Stabilitas Subsampel 80% — ARI (↑ lebih baik)", fontsize=11)
    axes[2].set_xticks(x); axes[2].set_xticklabels(label_pdk, fontsize=9)
    axes[2].set_ylabel("ARI rata-rata (20 subsampel)")
    axes[2].set_ylim(0, 1.08)
    axes[2].legend(fontsize=7.5); axes[2].grid(axis="y", alpha=0.3)

    plt.suptitle("Perbandingan Performa & Stabilitas Lintas Kondisi Fitur (Milestone 3)", y=1.02, fontsize=13)
    plt.tight_layout()
    simpan_gambar_m3("perbandingan_eksperimen_fitur")
    plt.show()
    return ctx


def plot_m3_profil_centroid_terbaik(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M3 Bagian 18.1: heatmap profil centroid model terbaik M3."""
    _fig_dir = Path(save_dir) if save_dir is not None else None
    if _fig_dir is not None:
        _fig_dir.mkdir(parents=True, exist_ok=True)
    def simpan_gambar_m3(nama):
        if _fig_dir is not None:
            plt.savefig(_fig_dir / f"m3_{nama}.png", dpi=150, bbox_inches="tight")
    X_best_s = ctx["X_best_s"]
    cen_best = ctx["cen_best"]
    exp_best = ctx["exp_best"]
    mod_best = ctx["mod_best"]
    fig, ax = plt.subplots(figsize=(6.5, max(4.2, 0.45 * len(X_best_s.columns) + 1.2)))
    sns.heatmap(cen_best.T, cmap="coolwarm", center=0, annot=True, fmt=".2f", ax=ax, cbar_kws={"label": "z-score"})
    ax.set_title(f"Centroid (z-score) Konfigurasi Terbaik M3:\n{mod_best} | {exp_best}", fontsize=10.5)
    ax.set_xlabel("cluster")
    plt.tight_layout()
    simpan_gambar_m3("profil_centroid_terbaik")
    plt.show()
    return ctx


def plot_m4_diagnosa_perbatasan(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M4 Bagian 20.2: sebaran silhouette OOF & profil kota perbatasan."""
    _fig_dir = Path(save_dir) if save_dir is not None else None
    if _fig_dir is not None:
        _fig_dir.mkdir(parents=True, exist_ok=True)
    def simpan_gambar_m4(nama):
        if _fig_dir is not None:
            plt.savefig(_fig_dir / f"m4_{nama}.png", dpi=150, bbox_inches="tight")
    df_oof_diag = ctx["df_oof_diag"]
    n_b2 = ctx["n_b2"]
    pct_b2 = ctx["pct_b2"]
    pct_b3 = ctx["pct_b3"]
    tabel_pola_perbatasan = ctx["tabel_pola_perbatasan"]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))

    # Panel kiri: distribusi skor silhouette out-of-fold KM2 vs KM3 pada Exp C 7D
    sns.histplot(df_oof_diag["sil_km2"], bins=40, kde=True, color="#2b6cb0", alpha=0.55, label=f"KM2 (sil<0: {pct_b2:.1f}%)", ax=axes[0])
    sns.histplot(df_oof_diag["sil_km3"], bins=40, kde=True, color="#dd6b20", alpha=0.45, label=f"KM3 (sil<0: {pct_b3:.1f}%)", ax=axes[0])
    axes[0].axvline(0.0, color="crimson", linestyle="--", linewidth=1.4, label="Batas kesalahan penugasan (sil = 0)")
    axes[0].set_title("Distribusi Skor Silhouette OOF (5-Fold Validasi, Exp C 7D)")
    axes[0].set_xlabel("Skor Silhouette per Kotamadya")
    axes[0].set_ylabel("Jumlah Kotamadya")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.3)

    # Panel kanan: rata-rata z-score fitur kota perbatasan vs kota inti (KM2)
    x_pos = np.arange(len(FITUR_M3_TERPILIH))
    w = 0.36
    axes[1].bar(x_pos - w/2, tabel_pola_perbatasan["Mean z Perbatasan (sil<0)"], width=w, color="#e53e3e", alpha=0.85, label=f"Kota Perbatasan (n={n_b2})")
    axes[1].bar(x_pos + w/2, tabel_pola_perbatasan["Mean z Kota Inti (sil>=0)"], width=w, color="#3182ce", alpha=0.85, label=f"Kota Inti (n={len(df_oof_diag)-n_b2})")
    axes[1].axhline(0.0, color="black", linewidth=0.8)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(FITUR_M3_TERPILIH, rotation=25)
    axes[1].set_ylabel("Rata-rata z-score")
    axes[1].set_title("Profil Fitur Kota Perbatasan (sil < 0) vs Kota Inti — KM2")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    simpan_gambar_m4("diagnosa_perbatasan")
    plt.show()
    return ctx


def plot_m4_nmf_dan_pca_beban(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M4 Bagian 21.2: heatmap muatan PCA Ortogonal & 4 faktor NMF."""
    _fig_dir = Path(save_dir) if save_dir is not None else None
    if _fig_dir is not None:
        _fig_dir.mkdir(parents=True, exist_ok=True)
    def simpan_gambar_m4(nama):
        if _fig_dir is not None:
            plt.savefig(_fig_dir / f"m4_{nama}.png", dpi=150, bbox_inches="tight")
    nmf_comp_m4 = ctx["nmf_comp_m4"]
    pca_load_m4 = ctx["pca_load_m4"]
    rep_pca_tr = ctx["rep_pca_tr"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    sns.heatmap(pca_load_m4, cmap="coolwarm", center=0, annot=True, fmt=".2f", ax=axes[0], cbar_kws={"label": "Loading"})
    axes[0].set_title(f"Muatan PCA Ortogonal (≥80% Varians: {rep_pca_tr.pca_.n_components_} PC)")
    sns.heatmap(nmf_comp_m4, cmap="YlGnBu", annot=True, fmt=".2f", ax=axes[1], cbar_kws={"label": "Bobot H (Non-Negatif)"})
    axes[1].set_title("Komposisi 4 Faktor Laten Domain NMF (Skala Non-Negatif)")
    plt.tight_layout()
    simpan_gambar_m4("nmf_dan_pca_beban")
    plt.show()
    return ctx


def plot_m4_perbandingan_eksperimen(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M4 Bagian 22.3: perbandingan Exp A, B, C & trade-off kompleksitas."""
    _fig_dir = Path(save_dir) if save_dir is not None else None
    if _fig_dir is not None:
        _fig_dir.mkdir(parents=True, exist_ok=True)
    def simpan_gambar_m4(nama):
        if _fig_dir is not None:
            plt.savefig(_fig_dir / f"m4_{nama}.png", dpi=150, bbox_inches="tight")
    AMBANG_ARI_SUBSAMPEL = ctx["AMBANG_ARI_SUBSAMPEL"]
    tabel_m4_angka = ctx["tabel_m4_angka"]
    tabel_stab_ami_m4 = ctx["tabel_stab_ami_m4"]
    gabung_m4 = tabel_m4_angka.merge(
        tabel_stab_ami_m4[[
            "Grup", "Model", "Representasi", "ARI_seed_mean", "ARI_sub_mean", "ARI_sub_min",
            "ARI_vs_ExpA", "AMI_geo", "AMI_d_fee", "AMI_gap_flag", "AMI_flag_imputasi"
        ]],
        on=["Grup", "Model", "Representasi"], how="left"
    )

    # 1) Grafik perbandingan utama (k=2 & k=3): Silhouette CV, Sil_ref_7D, dan ARI Subsampel 80%
    for k_plot in K_UJI_M4:
        sub_k = gabung_m4[gabung_m4["k"] == k_plot].copy()
        sub_k["Label"] = (
            sub_k["Grup"].str.split(":").str[0] + " | "
            + sub_k["Model_keluarga"] + " | "
            + sub_k["Representasi"].str.split(":").str[0]
        )
        sub_k = sub_k.sort_values("sil_mean", ascending=True)
        warna = [
            "#4a5568" if g.startswith("Exp A") else
            ("#2b6cb0" if g.startswith("Exp B1") else
             ("#dd6b20" if g.startswith("Exp B2") else "#2f855a"))
            for g in sub_k["Grup"]
        ]

        fig, axes = plt.subplots(1, 3, figsize=(18.5, max(4.8, 0.48 * len(sub_k) + 1.2)), sharey=True)
        y_pos = np.arange(len(sub_k))

        axes[0].barh(y_pos, sub_k["sil_mean"], xerr=sub_k["sil_std"], color=warna, alpha=0.88, capsize=3)
        axes[0].axvline(0.25, color="crimson", linestyle="--", linewidth=1.2, label="Ambang 0,25")
        ref_sil_k = float(sub_k[sub_k["Grup"] == "Exp A: Previous Best"]["sil_mean"].iloc[0])
        axes[0].axvline(ref_sil_k, color="black", linestyle=":", linewidth=1.2, label=f"Exp A ({ref_sil_k:.3f})")
        axes[0].set_yticks(y_pos)
        axes[0].set_yticklabels(sub_k["Label"], fontsize=8.5)
        axes[0].set_xlabel("Silhouette CV (Ruang Aktif) ↑")
        axes[0].set_title(f"Silhouette CV Ruang Aktif (k = {k_plot})")
        axes[0].legend(fontsize=8)
        axes[0].grid(axis="x", alpha=0.3)

        axes[1].barh(y_pos, sub_k["sil_ref7_mean"], xerr=sub_k["sil_ref7_std"], color=warna, alpha=0.88, capsize=3)
        axes[1].axvline(ref_sil_k, color="black", linestyle=":", linewidth=1.2, label=f"Exp A ({ref_sil_k:.3f})")
        axes[1].set_xlabel("Silhouette CV pada Ruang Acuan 7D ↑")
        axes[1].set_title(f"Perbandingan Adil pada Ruang 7D (k = {k_plot})")
        axes[1].legend(fontsize=8)
        axes[1].grid(axis="x", alpha=0.3)

        axes[2].barh(y_pos, sub_k["ARI_sub_mean"], color=warna, alpha=0.88)
        axes[2].axvline(AMBANG_ARI_SUBSAMPEL, color="crimson", linestyle="--", linewidth=1.2, label="Ambang ARI 0,80")
        axes[2].set_xlim(0, 1.08)
        axes[2].set_xlabel("ARI Subsampel 80% (20 ulangan) ↑")
        axes[2].set_title(f"Stabilitas Partisi Subsampel (k = {k_plot})")
        axes[2].legend(fontsize=8)
        axes[2].grid(axis="x", alpha=0.3)

        fig.suptitle(
            f"Perbandingan Milestone 4 (k = {k_plot}) — Abu: Exp A | Biru: Exp B1 (Rep) | Oranye: Exp B2 (Model) | Hijau: Exp C (Kombinasi)",
            fontsize=11.5, y=1.02
        )
        plt.tight_layout()
        simpan_gambar_m4(f"perbandingan_eksperimen_k{k_plot}")
        plt.show()

    # 2) Trade-off Kompleksitas (Params) vs Performa (Sil_ref_7D) & Stabilitas (ARI Subsampel)
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    palette_g = {
        "Exp A: Previous Best": "#4a5568",
        "Exp B1: Rep Baru + KM": "#2b6cb0",
        "Exp B2: Model Baru @ 7D": "#dd6b20",
        "Exp C: Model+Rep Terbaik": "#2f855a",
    }
    for g_nm, grp_df in gabung_m4.groupby("Grup"):
        for k_v, mk in [(2, "o"), (3, "s")]:
            sub_gk = grp_df[grp_df["k"] == k_v]
            ax.scatter(
                sub_gk["sil_ref7_mean"], sub_gk["ARI_sub_mean"],
                s=np.clip(np.log1p(sub_gk["n_params"]) * 42, 60, 280),
                color=palette_g[g_nm], marker=mk, alpha=0.84, edgecolors="white", linewidth=0.9,
                label=f"{g_nm} (k={k_v})"
            )
    # Beri anotasi pada Exp A dan 3 kandidat teratas pada Sil_ref_7D agar mudah dibaca di laporan PDF
    sorot = pd.concat([
        gabung_m4[gabung_m4["Grup"] == "Exp A: Previous Best"],
        gabung_m4.sort_values("sil_ref7_mean", ascending=False).head(3)
    ]).drop_duplicates(subset=["Grup", "Model", "Representasi"])
    for _, row_s in sorot.iterrows():
        lbl_s = f"{row_s['Model']} @ {row_s['Representasi'].split(':')[0]}"
        ax.annotate(lbl_s, (row_s["sil_ref7_mean"], row_s["ARI_sub_mean"]),
                    textcoords="offset points", xytext=(6, -4), fontsize=7.5, alpha=0.9)

    ax.axhline(AMBANG_ARI_SUBSAMPEL, color="crimson", linestyle="--", linewidth=1.1, label="Ambang ARI 0,80")
    ax.set_xlabel("Silhouette CV pada Ruang Acuan 7D (Adil Lintas Representasi) ↑")
    ax.set_ylabel("Stabilitas ARI Subsampel 80% ↑")
    ax.set_title("Trade-off Performa (Sil_ref_7D), Stabilitas (ARI), dan Kompleksitas (Ukuran Titik ~ log Params)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    simpan_gambar_m4("tradeoff_performa_kompleksitas")
    plt.show()
    if "gabung_m4" in locals(): ctx["gabung_m4"] = gabung_m4
    return ctx


def plot_m4_profil_finalis_p12(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M4 Bagian 23.1: heatmap profil centroid finalis rekomendasi P12."""
    _fig_dir = Path(save_dir) if save_dir is not None else None
    if _fig_dir is not None:
        _fig_dir.mkdir(parents=True, exist_ok=True)
    def simpan_gambar_m4(nama):
        if _fig_dir is not None:
            plt.savefig(_fig_dir / f"m4_{nama}.png", dpi=150, bbox_inches="tight")
    cen_fin_z = ctx["cen_fin_z"]
    finalis_utama = ctx["finalis_utama"]
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    sns.heatmap(cen_fin_z.T, cmap="coolwarm", center=0, annot=True, fmt=".2f", ax=ax, cbar_kws={"label": "z-score (7D)"})
    ax.set_title(f"Profil Centroid (z-score) Finalis Rekomendasi P12:\n{finalis_utama['Model']} | {finalis_utama['Representasi']}", fontsize=10.5)
    ax.set_xlabel("cluster")
    plt.tight_layout()
    simpan_gambar_m4("profil_finalis_p12")
    plt.show()
    return ctx


def plot_m5_error_distribution(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M5 Bagian 2.2: histogram silhouette OOF & jarak ke centroid."""
    _fig_dir = Path(save_dir) if save_dir is not None else None
    if _fig_dir is not None:
        _fig_dir.mkdir(parents=True, exist_ok=True)
    def gambar(nama):
        plt.tight_layout()
        if _fig_dir is not None:
            plt.savefig(_fig_dir / f"{nama}.png", dpi=150, bbox_inches="tight")
        plt.show()
    KONFIG = ctx["KONFIG"]
    OOF = ctx["OOF"]
    PENUH = ctx["PENUH"]
    pct = ctx["pct"]
    fig, ax = plt.subplots(2, 4, figsize=(16, 6), sharex=True)
    for a, (f, k) in zip(ax.ravel(), KONFIG):
        a.hist(OOF[f, k]["sendiri"], bins=40); a.axvline(0, color="red", lw=1)
        a.set_title(f"{f} k={k}: {pct(OOF[f,k]['sendiri']<0):.1f}% < 0"); a.set_xlabel("silhouette out-of-fold")
    gambar("m5_2_2_hist_silhouette")
    fig, ax = plt.subplots(2, 4, figsize=(16, 6))
    for a, (f, k) in zip(ax.ravel(), KONFIG):
        a.hist(PENUH[f, k]["jarak"], bins=40); a.axvline(np.quantile(PENUH[f, k]["jarak"], .95), color="red", lw=1)
        a.set_title(f"{f} k={k} (garis: P95)"); a.set_xlabel("jarak ke centroid (dalam-sampel)")
    gambar("m5_2_2_hist_jarak")
    return ctx


def plot_m5_diagnostic_curves(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M5 Bagian 5: kurva diagnostik silhouette, margin/posterior, PC1, PCA 2D."""
    _fig_dir = Path(save_dir) if save_dir is not None else None
    if _fig_dir is not None:
        _fig_dir.mkdir(parents=True, exist_ok=True)
    def gambar(nama):
        plt.tight_layout()
        if _fig_dir is not None:
            plt.savefig(_fig_dir / f"{nama}.png", dpi=150, bbox_inches="tight")
        plt.show()
    KONFIG = ctx["KONFIG"]
    LAB_OOF = ctx["LAB_OOF"]
    OOF = ctx["OOF"]
    PENUH = ctx["PENUH"]
    SKOR_PC = ctx["SKOR_PC"]
    fig, ax = plt.subplots(2, 4, figsize=(16, 9), sharex=True)
    for a, (f, k) in zip(ax.ravel(), KONFIG):
        y = 0
        for c in range(k):
            s = np.sort(OOF[f, k]["sendiri"][LAB_OOF[f, k] == c])
            a.fill_betweenx(np.arange(y, y + len(s)), 0, s); a.text(-0.3, y + len(s) / 2, f"K{c}"); y += len(s) + 50
        a.axvline(OOF[f, k]["sendiri"].mean(), color="red", ls="--"); a.set_title(f"{f} k={k}"); a.set_yticks([])
        a.set_xlabel("silhouette out-of-fold")
    gambar("m5_5_2_silhouette_plot")
    for jenis in ["sebaran", "hubungan"]:
        fig, ax = plt.subplots(2, 4, figsize=(16, 7))
        for a, (f, k) in zip(ax.ravel(), KONFIG):
            y = PENUH[f, k]["yakin"]; nama = ("posterior maks" if f == "F2" else "margin") + " (dalam-sampel)"
            if jenis == "sebaran":
                a.hist(y, bins=40); a.set_xlabel(nama)
            else:
                a.scatter(y, OOF[f, k]["sendiri"], s=3, alpha=.3); a.axhline(0, color="red", lw=1); a.set_xlabel(nama); a.set_ylabel("silhouette OOF")
            a.set_title(f"{f} k={k}")
        gambar(f"m5_5_3_{jenis}_margin")
    fig, ax = plt.subplots(2, 4, figsize=(16, 7))
    for a, (f, k) in zip(ax.ravel(), KONFIG):
        s = SKOR_PC[f, k][:, 0]; x = np.linspace(s.min(), s.max(), 300)
        a.plot(x, gaussian_kde(s)(x), color="black", label="semua")
        for c in range(k):
            m = PENUH[f, k]["lab"] == c
            a.plot(x, gaussian_kde(s[m])(x) * m.mean(), label=f"K{c}")
        a.set_title(f"{f} k={k}"); a.set_xlabel("skor PC1"); a.legend(fontsize=8)
    gambar("m5_5_4_kepadatan_pc1")
    fig, ax = plt.subplots(2, 4, figsize=(17, 8))
    for a, (f, k) in zip(ax.ravel(), KONFIG):
        S, b = SKOR_PC[f, k], PENUH[f, k]["bermasalah"]
        a.scatter(S[~b, 0], S[~b, 1], c=PENUH[f, k]["lab"][~b], s=4, alpha=.4, vmin=0, vmax=2)
        a.scatter(S[b, 0], S[b, 1], marker="x", c="red", s=10, label="sil < 0"); a.set_title(f"{f} k={k}"); a.legend(fontsize=8)
        a.set_xlabel("PC1"); a.set_ylabel("PC2")
    gambar("m5_5_4_pca2d")
    return ctx


def plot_m5_learning_curve(ctx: Dict[str, Any], save_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """M5 Bagian 6: grafik learning curve silhouette & ARI."""
    _fig_dir = Path(save_dir) if save_dir is not None else None
    if _fig_dir is not None:
        _fig_dir.mkdir(parents=True, exist_ok=True)
    def gambar(nama):
        plt.tight_layout()
        if _fig_dir is not None:
            plt.savefig(_fig_dir / f"{nama}.png", dpi=150, bbox_inches="tight")
        plt.show()
    KONFIG = ctx["KONFIG"]
    UKURAN_LC = ctx["UKURAN_LC"]
    tab_lc = ctx["tab_lc"]
    for kolom, nama in [(["sil_latih", "sil_validasi"], "m5_6_2_kurva_silhouette"), (["ARI_vs_penuh"], "m5_6_3_kurva_ari")]:
        fig, ax = plt.subplots(2, 4, figsize=(16, 7), sharey=True)
        for a, (f, k) in zip(ax.ravel(), KONFIG):
            for c in kolom:
                a.plot([100 * u for u in UKURAN_LC], tab_lc.loc[(f, k)][c].values, marker="o", label=c)
            a.set_title(f"{f} k={k}"); a.set_xlabel("% data latih"); a.legend(fontsize=8)
        gambar(nama)
    return ctx
