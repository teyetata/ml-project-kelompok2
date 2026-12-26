# Project Overview

## Identitas Proyek

| Komponen    | Keterangan                                                                                                                             |
| ----------- | -------------------------------------------------------------------------------------------------------------------------------------- |
| Judul       | Klasterisasi Kotamadya di Italia Berdasarkan Profil Pengelolaan Limbah dan Struktur Biaya Menggunakan Pendekatan Unsupervised Learning |
| Project ID  | B06 — Pola Pengelolaan Sampah Rumah Tangga                                                                                             |
| Mata kuliah | Pembelajaran Mesin, IF-B Pagi, Semester Ganjil TA 2026/2027                                                                            |
| Kelompok    | 2                                                                                                                                      |
| Anggota     | Alvin (231113040), Wilmer Tanton (231112849), Teresia Hana Agatha Siburian (231112494)                                                 |

## Latar Belakang

Pemerintah daerah perlu meningkatkan rasio pemilahan sampah sekaligus menjaga efisiensi biaya layanan per kapita. Ukuran kotamadya di Italia sangat timpang (34 hingga 2.617.175 jiwa), sehingga klasterisasi langsung pada data mentah berisiko hanya mengelompokkan kota menurut ukurannya, bukan menurut perilaku pengelolaan limbah dan struktur biayanya.

## Tujuan

1. Membangun pipeline pembersihan dan preprocessing yang mencegah kebocoran data (_data leakage_).
2. Membandingkan algoritma, representasi fitur, dan hyperparameter pada ruang evaluasi yang sama.
3. Menguji model final satu kali pada data _hold-out_, disertai interpretasi, analisis kesalahan, dan uji ketahanan.
4. Memaketkan model dan kode agar dapat direproduksi.

## Dataset

- **Sumber:** _Municipal waste management cost and fee schemes_ (Di Foggia, 2022), DOI [10.17632/w5f9kg7743.1](https://doi.org/10.17632/w5f9kg7743.1), lisensi CC BY 4.0
- **Ukuran:** 4.341 baris × 39 kolom; 4.313 kotamadya setelah pembersihan
- **Fitur klasterisasi (11):**
  - Biaya per kapita: `tc`, `cres`, `csor`
  - Kinerja: `msw_pc`, `sor`
  - Komposisi: `organic`, `paper`, `glass`, `plastic`, `metal`, `other`

Rincian variabel tersedia di [dataset_description.md](dataset_description.md).

## Pendekatan

1. **Pembersihan:** koreksi anomali dan penghapusan baris tidak valid.
2. **Pembagian data:** _hold-out_ 80:20 terstratifikasi wilayah (3.450 latih, 863 uji) dan 5-fold CV pada data latih, `SEED = 42`.
3. **Preprocessing:** imputasi median bertingkat, `log1p`, winsorizing P1–P99, dan z-score, di-_fit_ hanya pada data latih.
4. **Eksperimen:** delapan algoritma (K-Means, Bisecting K-Means, GMM, Bayesian GMM, Agglomerative Ward, BIRCH, DBSCAN, HDBSCAN).
5. **Tuning:** Grid Search 240 kombinasi K-Means dan GMM, dilanjutkan saringan kestabilan.
6. **Evaluasi:** Silhouette, Davies-Bouldin, _Adjusted Rand Index_ (ARI), dan _Leave-One-Region-Out_ (LORO).

## Hasil Utama

**Model final:** K-Means, 11 fitur, k = 2 (`init="random"`, `n_init=10`).

| Metrik                    | Baseline (k = 3) | Model final (k = 2) |
| ------------------------- | ---------------- | ------------------- |
| Silhouette (CV)           | 0,155            | 0,202               |
| Davies-Bouldin (CV)       | 2,101            | 1,889               |
| ARI LORO minimum          | 0,288            | 0,867               |
| Silhouette (data uji)     | 0,160            | 0,218               |
| Davies-Bouldin (data uji) | 2,073            | 1,816               |

Model final memenuhi ketiga kriteria konsistensi _hold-out_ yang ditetapkan sebelum data uji dibuka.

### Profil Klaster (median, data latih)

| Indikator                 | Klaster 0: pemilahan tinggi, biaya residu rendah | Klaster 1: pemilahan rendah, biaya residu tinggi |
| ------------------------- | ------------------------------------------------ | ------------------------------------------------ |
| Proporsi kotamadya        | 65,7%                                            | 34,3%                                            |
| Rasio pemilahan           | 76,36%                                           | 52,06%                                           |
| Biaya total (EUR/kapita)  | 120,56                                           | 180,53                                           |
| Biaya residu (EUR/kapita) | 32,13                                            | 72,62                                            |
| Fraksi organik            | 28,40%                                           | 11,66%                                           |

## Keterbatasan

- Struktur klaster lemah (Silhouette di bawah 0,25), sehingga hasil dibaca sebagai segmentasi eksploratif, bukan dua kelompok alami yang terpisah tegas.
- Tidak ada _ground truth_; temuan bersifat asosiatif, bukan sebab-akibat.
- Sebagian nilai `organic` merupakan hasil imputasi atau kemungkinan tidak tercatat lengkap.
- Ambang seleksi (LORO ≥ 0,80) ditetapkan setelah hasil Milestone 1–5 diketahui.
- Data hanya mencakup satu periode di Italia, sehingga perlu kalibrasi ulang untuk periode atau negara lain.

## Dokumen Terkait

- [problem_formulation.md](problem_formulation.md)
- [dataset_description.md](dataset_description.md)
- [references.md](references.md)
