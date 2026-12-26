# Klasterisasi Kotamadya di Italia Berdasarkan Profil Pengelolaan Limbah dan Struktur Biaya Menggunakan Pendekatan Unsupervised Learning

Repository: [https://github.com/teyetata/ml-project-kelompok2](https://github.com/teyetata/ml-project-kelompok2)  
Direktori Proyek: `IF2116-ML-Project-B06/`

Repository ini berisi seluruh artefak end-to-end **Final Project Pembelajaran Mesin (Classical Machine Learning)** dari **Milestone 1 (UTS)** hingga **Milestone 7 & Final Project Presentation & Defense**, Semester Ganjil TA 2026–2027, Universitas Mikroskil.

---

## Identitas Proyek & Kelompok

| Keterangan | Isi |
|---|---|
| Project ID | **B06** — Pola Pengelolaan Sampah Rumah Tangga |
| Judul proyek | Klasterisasi Kotamadya di Italia Berdasarkan Profil Pengelolaan Limbah dan Struktur Biaya Menggunakan Pendekatan Unsupervised Learning |
| Nama kelompok | Kelompok 2 |
| Kelas | IF-B Pagi |
| Mata kuliah | Pembelajaran Mesin (IF2116) — Semester Ganjil TA 2026–2027 |
| Status | **Selesai (Milestone 1–Milestone 7 & Final Presentation & Defense)** |
| Jenis tugas ML | Unsupervised Learning (Clustering tabular multivariat tanpa ground truth) |

### Anggota Kelompok

| Nama | NIM |
|---|---|
| Alvin | 231113040 |
| Wilmer Tanton | 231112849 |
| Teresia Hana Agatha Siburian | 231112494 |

---

## Deskripsi Masalah & Desain Eksperimen

Pengelolaan sampah rumah tangga di tingkat daerah menghadapi tantangan ganda antara target ekonomi sirkular (peningkatan rasio pemilahan sampah) dan efisiensi fiskal biaya layanan per kapita. Data mentah dari **4.341 kotamadya di Italia** memiliki beberapa masalah kualitas: distribusi sangat timpang akibat perbedaan ukuran kota (34 hingga 2.617.175 jiwa; skewness `pop` 32,99 dan `msw` 36,76), nilai hilang berpola pada 27 dari 39 kolom (`wood` 25,2%, `texile` 23,3%, `organic` 11,8%), ketidakkonsistenan pelaporan (`msw > msw_so + msw_un` pada 1.039 baris), serta ketimpangan wilayah (`Lombardia` 28,3%) dan konsentrasi tarif PAYT (93% berada di Italia Utara).

- **Tujuan:** Membangun pipeline pembersihan dan preprocessing anti-leakage, membandingkan kandidat algoritma, representasi fitur, dan hyperparameter secara adil pada ruang evaluasi bersama, lalu menguji model final satu kali pada *hold-out test set* disertai interpretasi, analisis kesalahan, pengujian ketahanan (*robustness*), dan dokumentasi reproduksibilitas penuh.
- **Pembersihan & Fitur:** Pembersihan Tahap A–C menyisakan **4.313 kotamadya bersih** dengan **11 fitur aktif**: `tc`, `cres`, `csor` (struktur biaya per kapita), `msw_pc` (timbulan sampah per kapita), `sor` (rasio pemilahan), serta `organic`, `paper`, `glass`, `plastic`, `metal`, `other` (komposisi fraksi). Sembilan variabel eksternal (`geo`, `region_impute`, `d_fee`, `urb_rev`, `size_class`, `sea`, `isle`, `gap_flag`, `flag_imputasi`) dipisahkan dari perhitungan jarak untuk stratifikasi, profiling, analisis segmen, dan audit artefak (AMI).
- **Pipeline Anti-Leakage:** Aturan per baris dijalankan sebelum pembagian data; imputasi median bertingkat (`province` ≥ 5 observasi → `region_impute` → nasional), `log1p` (5 fitur miring kanan kuat), winsorizing `P1–P99`, dan standardisasi z-score di-*fit* hanya pada data latih atau 4 fold latih.
- **Pembagian Data Beku:** Hold-out **80:20** terstratifikasi menurut `region_impute` (**3.450 kotamadya latih** dan **863 kotamadya uji**; `SEED = 42`) serta **5-fold CV** beku di dalam data latih (690 kotamadya/fold). Data uji dikunci penuh selama Milestone 1–6 dan hanya dibuka satu kali pada Milestone 7.

---

## Ringkasan Progres Milestone 1–Milestone 7

| Tahap | Fokus Utama | Hasil Aktual & Keputusan Kunci |
|---|---|---|
| **M1 (UTS)** | EDA, Pembersihan, Pipeline, & Baseline | 4.341 → 4.313 kotamadya; pembekuan split 80:20 & 5-fold CV; Baseline `K-Means 11D k = 3` (`sil11 = 0,155 ± 0,008`, `DB = 2,101`); sapuan memilih `K-Means k = 2` (`0,202 ± 0,007`); `GMM full` kalah, `Ward` tidak stabil (`ARI 0,382`), `DBSCAN` 0/16 layak. |
| **M2** | Kandidat Model Tambahan | Uji `GMM` kovarians terkendala (`tied`, `diag`, `spherical`; 21 konfigurasi) & `HDBSCAN` (18 konfigurasi: 0 klaster / 100% noise). Terbaik M2: `GMM diag k = 2` (`sil11 = 0,183 ± 0,022`, `ARI sub = 0,901`), belum melampaui `K-Means k = 2`. |
| **M3** | Feature Analysis, Engineering, & Selection | Feature Analysis (VIF maks `sor = 3,67`, Permutation Importance 30×, LOFO, sensitivitas imputasi); 4 fitur rekayasa Exp B (15 fitur) memicu VIF ekstrem `65,25` (H4 ditolak); seleksi unsupervised Exp C memilih 7 fitur (`sil7 = 0,230`, konsisten 5/5 fold), tetapi membuang `cres` & `csor`. |
| **M4** | Representasi & Model Lanjutan | Uji 3 representasi baru (`PCA Ortogonal 5D`, `L2-Norm`, `NMF 4D`) & 3 model lanjutan (`Bisecting K-Means`, `BIRCH`, `Bayesian GMM diag`) pada 20 konfigurasi; tidak ada model lanjutan melampaui ambang `+0,02`; `NMF 4D` mengalami distorsi dimensi (`0,376` aktif vs `0,164` di 7D). |
| **M5** | Evaluasi Lanjutan & Diagnostik | Diagnosis 4 finalis (`F1–F4`, `k = 2 & 3`) tanpa tuning: inflasi Silhouette lintas ruang dimensi, kelemahan `GMM diag k = 3` (`39,8% sil < 0`), keruntuhan LORO `k = 3` (`0,288` saat Lombardia ditahan), kurva belajar `F1 k = 2` datar (`|gap| ≤ 0,0021`), dan 9 dimensi *robustness*. |
| **M6** | Hyperparameter Tuning & Selection | Grid Search penuh **240 konfigurasi** (`60 K-Means + 180 GMM`) × 5 fold = **1.200 pelatihan CV** pada ruang acuan bersama 11 fitur (`sil11`); saringan kestabilan turun bertahap pada 223 konfigurasi; hanya **3/30 kelompok** (semuanya 11 fitur) lolos `LORO ≥ 0,80`; penetapan **Model Final: `K-Means 11D k = 2` (`ID 2`)**. |
| **M7 & Final** | Hold-Out Evaluation, Explainability, & Finalization | Gerbang reproduksi CV M6 lulus; evaluasi tunggal 863 kota uji lulus **3/3 kriteria konsistensi** (`Silhouette = 0,218`, `DB = 1,816`, status **KONSISTEN**); interpretasi centroid/profil/AMI, analisis 43 kota uji meragukan, pemaketan `.joblib` + Model Card SHA-256, dan *Final Presentation Report*. |

---

## Perbandingan Model & Hasil Evaluasi Akhir

### 1. Perbandingan Multi-Model pada 5-Fold CV (Ruang Acuan 11 Fitur, Milestone 6–7)

| Kandidat & Konfigurasi | sil11 ± STD ↑ | DB11 ↓ | % sil < 0 ↓ | ARI Subsampel ↑ | ARI LORO Min ↑ | Param / Waktu | Keputusan |
|---|---:|---:|---:|---:|---:|---:|---|
| **K-Means Final k = 2 (ID 2)** *(11D, `random`, `n_init=10`)* | **0,202 ± 0,007** | **1,889** | **3,97%** | **0,973** | **0,867** | **22 / 0,034s** | **MODEL FINAL (Lolos)** |
| Baseline K-Means k = 3 (ID 4) *(11D, `k-means++`, `n_init=10`)* | 0,155 ± 0,008 | 2,101 | 10,52% | 0,927 | 0,288 | 33 / 0,064s | Baseline (Gagal LORO) |
| GMM Terbaik k = 4 (ID 95) *(11D, `spherical`, `reg=0,01`)* | 0,129 ± 0,010 | 2,132 | 28,29% | 0,952 | 0,807 | 51 / 0,260s | Pembanding (Lolos) |
| K-Means 11D k = 4 (ID 8) *(11D, `k-means++`, `n_init=10`)* | 0,152 ± 0,009 | 1,934 | 9,86% | 0,964 | 0,829 | 44 / 0,083s | Lolos (`sil11 −0,050`) |
| GMM PCA 5 k = 2 (ID 179) *(PCA 5 dari 7D, `spherical`, `reg=0,01`)* | 0,213 ± 0,008 | 1,818 | 4,90% | 0,964 | 0,168 | 13* / 0,202s | Skor maks; Gagal LORO |

*\*Memerlukan pipeline tambahan selektor 7 fitur + proyeksi PCA.*

### 2. Evaluasi Tunggal Hold-Out Test Set (`n = 863`, Milestone 7)

| Model | Subset | n | Silhouette ↑ | % sil < 0 ↓ | Davies-Bouldin ↓ | SSE / Sampel | Klaster Terkecil |
|---|---|---:|---:|---:|---:|---:|---:|
| **Final K-Means k = 2** | Latih | 3.450 | 0,202 | 3,45% | 1,894 | 8,901 | 34,29% |
| **Final K-Means k = 2** | **Uji (Hold-Out)** | **863** | **0,218** | **4,98%** | **1,816** | **8,865** | **34,30%** |
| Baseline K-Means k = 3 | Latih | 3.450 | 0,154 | 10,81% | 2,116 | 8,038 | 28,78% |
| Baseline K-Means k = 3 | Uji (Hold-Out) | 863 | 0,160 | 10,43% | 2,073 | 7,991 | 28,62% |

- **Uji 3 Kriteria Konsistensi Pra-Tetap:** (1) `|Sil uji − Sil CV| = 0,0158 ≤ 0,02` (**LULUS**); (2) selisih proporsi klaster terbesar = `0,0091` poin persen `≤ 5,0` poin (**LULUS**); (3) klaster terkecil uji = `34,30% ≥ 5,0%` (**LULUS**) → Status: **KONSISTEN**.

### 3. Interpretasi Profil Klaster, Kesalahan, & Keterbatasan

- **Fitur Pembeda Utama (selisih centroid z-score K1 − K0):** `sor` (`−1,456`), `cres` (`+1,310`), `tc` (`+1,088`), dan `organic` (`−1,074`), sementara `csor` hampir netral (`−0,119`).
- **Klaster 0 (65,7% — Pemilahan Tinggi / Biaya Residu Rendah):** median `sor` ~75–76%, `organic` ~28%, biaya residu `cres` ~32 EUR/kapita, biaya total `tc` ~118–121 EUR/kapita, rasio `csor_share` ~61%, adopsi PAYT ~18–20%.
- **Klaster 1 (34,3% — Pemilahan Rendah / Biaya Residu Tinggi):** median `sor` ~50–52%, `organic` ~9–12%, biaya residu `cres` > 2× lipat (~73–74 EUR/kapita), biaya total `tc` ~181 EUR/kapita, timbulan lebih tinggi (`479–486` kg/kapita), tarif STANDARD ~97%.
- **Analisis Kesalahan & Ketahanan:** Seluruh 43 kota uji bersilhouette negatif (`4,98%`) berada di Klaster 1 (`14,53%` anggota K1) dengan profil hibrida, terutama pada `Sicilia` (`19,0%`), kota besar (`12,3%`), dan baris imputasi `organic` (`9,7%`). Model stabil terhadap subsampel (`0,973`), LORO 19 region (`≥ 0,867`), winsorizing (`≥ 0,951`), pengeluaran 35 outlier (`0,949`), dan noise Gaussian hingga `σ = 0,20` (`≥ 0,883`), namun sensitif bila `sor` (`0,723`), `tc` (`0,725`), atau `organic` (`0,737`) dihilangkan.
- **Keterbatasan Utama:** Silhouette final (`0,202` CV; `0,218` uji) masih di bawah ambang struktur lemah `0,25` (data cenderung kontinu sehingga klaster dibaca sebagai segmentasi eksploratif, bukan kelompok alami terpisah tajam); tidak ada ground truth sehingga hubungan dengan PAYT/wilayah bukan bukti sebab-akibat; dan 11,2%–11,9% nilai `organic` berasal dari imputasi.

---

## Struktur Repository

```text
IF2116-ML-Project-B06/
│
├── README.md                              # Dokumentasi utama proyek (M1–M7 & Final)
├── requirements.txt                       # Daftar dependency Python terkunci
├── .gitignore                             # Aturan pengecualian berkas lokal/temporer
│
├── docs/
│   ├── project_overview.md                # Ringkasan proyek dan integrasi M1–M7
│   ├── problem_formulation.md             # Rumusan masalah, tujuan, P1–P4, dan batasan
│   ├── dataset_description.md             # Sumber, lisensi, kamus 39 fitur, & audit kualitas
│   └── references.md                      # Daftar pustaka utama (APA)
│
├── data/
│   ├── README.md                          # Petunjuk unduh dataset & verifikasi SHA-256
│   ├── raw/                               # public_data_waste_fee.csv (dataset mentah)
│   ├── processed/                         # Split hold-out 80:20 & 5-fold CV beku (run_ML.zip / CSV)
│   └── external/                          # Data eksternal tambahan (jika ada)
│
├── notebooks/
│   ├── 01_data_understanding.ipynb        # Pemahaman struktur & audit kualitas dataset (M1)
│   ├── 02_eda.ipynb                       # Exploratory Data Analysis & proyeksi PCA awal (M1)
│   ├── 03_preprocessing.ipynb             # Pembersihan Tahap A–C, split beku, & Praproses anti-leakage (M1)
│   ├── 04_baseline_model.ipynb            # Evaluasi baseline beku K-Means 11D k = 3 (M1)
│   ├── 05_candidate_models.ipynb          # Kandidat M1–M2: GMM (full/tied/diag/sph), Ward, DBSCAN, HDBSCAN
│   ├── 06_advanced_experiments.ipynb      # M3–M5: FE/FS (Exp A–D), PCA/L2/NMF, Bisecting/BIRCH/BGMM, & Diagnostik
│   ├── 07_hyperparameter_tuning.ipynb     # M6: Grid Search 240 konfigurasi × 5 fold & saringan LORO
│   ├── 08_model_comparison.ipynb          # M6: Perbandingan multi-model & penetapan Model Final (ID 2)
│   └── 09_final_model_evaluation.ipynb    # M7: Gerbang reproduksi, hold-out 863 kota, interpretasi, & pemaketan
│
├── src/
│   ├── data_preprocessing.py              # siapkan_kolom() & kelas Praproses anti-leakage
│   ├── feature_engineering.py             # Konstruksi fitur turunan domain (msw_pc & Exp B M3)
│   ├── feature_selection.py               # SelektorFiturUnsupervised anti-leakage (M3)
│   ├── models.py                          # Wrapper kandidat model & kelas produksi ModelSampah
│   ├── evaluation.py                      # Evaluasi 5-fold CV, ARI subsampel, LORO, AMI, & konsistensi uji
│   └── visualization.py                   # Fungsi pembangkit grafik EDA, tuning, PCA, & error analysis
│
├── experiments/
│   ├── baseline/                          # Log & keluaran eksperimen baseline M1 (EXP-01..EXP-03)
│   ├── candidate_models/                  # Keluaran kandidat M1–M2 & sapuan k (EXP-04..EXP-18)
│   ├── feature_experiments/               # Keluaran Feature Analysis, FE, FS, & Rep. M3–M4 (EXP-19..EXP-34)
│   ├── hyperparameter_tuning/             # Keluaran Grid Search 240 trial & saringan LORO M6 (EXP-43..EXP-45)
│   └── model_comparison/                  # Matriks perbandingan, keputusan M6, & diagnostik M5 (EXP-35..EXP-47)
│
├── results/
│   ├── figures/                           # Grafik PNG aktual M1–M7 (PCA, heatmap, LORO, fitur pembeda, silhouette)
│   ├── tables/                            # Tabel ringkasan CSV lintas milestone (M1–M7)
│   ├── evaluation/                        # Hasil evaluasi hold-out 863 kota & uji konsistensi (m7_1..m7_7)
│   └── error_analysis/                    # Analisis 43 kota sil < 0, profil hibrida, & segmen uji (m7_8..m7_11)
│
├── models/
│   ├── final_model/                       # model_final.joblib (pipeline + K-Means 11D k = 2 terlatih)
│   └── model_config.json                  # Konfigurasi model final, Model Card, & checksum SHA-256
│
├── reports/
│   ├── M2/                                # Laporan Milestone 2 (PDF)
│   ├── M3/                                # Laporan Milestone 3 (PDF)
│   ├── M4/                                # Laporan Milestone 4 (PDF)
│   ├── M5/                                # Laporan Milestone 5 (PDF)
│   ├── M6/                                # Laporan Milestone 6 (PDF)
│   ├── M7/                                # Laporan Milestone 7 (PDF)
│   └── final_report/                      # Final Presentation Report (PDF, 10–15 hal. + Lampiran) & slide presentasi
│
└── reproducibility/
    ├── environment.txt                    # Snapshot Python, OS, & versi pustaka terkunci
    ├── random_state.md                    # Dokumentasi SEED = 42 & seed uji stabilitas/gangguan
    ├── experiment_config.json             # Parameter eksperimen, grid tuning, & ambang keputusan
    └── run_instructions.md                # Panduan langkah demi langkah eksekusi ulang & inferensi
```

---

## Reproduksibilitas & Petunjuk Penggunaan

### 1. Lingkungan, Seed, & Integritas SHA-256

- **Lingkungan Terkunci (`requirements.txt` & `reproducibility/environment.txt`):** `Python 3.13.18`, `numpy==2.4.6`, `pandas==2.2.3`, `scipy==1.16.3`, `scikit-learn==1.6.1`, `joblib==1.6.0`, `matplotlib==3.10.0`.
- **Penguncian Acak (`reproducibility/random_state.md`):** `SEED = 42`, `N_INIT = 10`, `N_FOLD = 5` (beserta seed uji stabilitas 1000–1019, noise 2000–2019, learning curve 3000–3009, dan acuan Gaussian 4000–4019).
- **Checksum SHA-256 (`models/model_config.json`):**
  - `models/final_model/model_final.joblib`: `c2dd3df53ffffa7e5e59e9077ffea4b2f9cd8e7a6f331b614da4818e283e4076`
  - `data/raw/public_data_waste_fee.csv`: `544b67fbd369d90615bb5ab1185dd081fbd6ab17f9c118cb1c313b6d77d83554`
  - `data/processed/run_ML.zip` (split & fold beku M1): `2ceecb134398c11604136f37efd496f3a00ebf0e080ed24db38cfd3c7b609bca`

### 2. Menjalankan Ulang Eksperimen

1. Klon repository dan masuk ke direktori proyek:
   ```bash
   git clone https://github.com/teyetata/ml-project-kelompok2.git
   cd ml-project-kelompok2/IF2116-ML-Project-B06
   ```
2. Buat dan aktifkan virtual environment, lalu pasang dependency terkunci:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux:
   # source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Unduh dataset `public_data_waste_fee.csv` sesuai panduan di [`data/README.md`](data/README.md) dan simpan ke `data/raw/`, serta pastikan arsip split beku (`run_ML.zip` / `baseline_split_istat.csv` & `baseline_folds_istat.csv`) berada di `data/processed/`.
4. Jalankan notebook pada folder `notebooks/` secara berurutan (`01_data_understanding.ipynb` sampai `09_final_model_evaluation.ipynb`) via **Restart & Run All**, atau ikuti rincian perintah pada [`reproducibility/run_instructions.md`](reproducibility/run_instructions.md).

### 3. Contoh Inferensi Menggunakan Model Tersimpan

Model yang tersimpan telah lulus uji muat ulang **100% identik** pada 3.450 data latih, 863 data uji, maupun jalur CSV mentah via `siapkan_kolom()`. Untuk data baru, pastikan baris memenuhi validitas biaya (`tc >= cres + csor - 1`) karena `siapkan_kolom()` tidak menghapus baris, dan hanya muat berkas `.joblib` dari sumber tepercaya pada `scikit-learn==1.6.1`.

```python
import sys
import joblib
import pandas as pd

sys.path.insert(0, "src")
from data_preprocessing import siapkan_kolom

model = joblib.load("models/final_model/model_final.joblib")
data  = siapkan_kolom(pd.read_csv("data/raw/public_data_waste_fee.csv"))
label = model.predict(data)  # 0 = Pemilahan Tinggi/Biaya Rendah; 1 = Pemilahan Rendah/Biaya Tinggi
```

---

## Sumber Dataset & Kredit

Di Foggia, G. (2022). *Municipal waste management cost and fee schemes* (Versi 1) [Dataset]. Bicocca Open Archive Research Data. [https://doi.org/10.17632/w5f9kg7743.1](https://doi.org/10.17632/w5f9kg7743.1)  
Tautan unduh: [https://board.unimib.it/datasets/w5f9kg7743/1](https://board.unimib.it/datasets/w5f9kg7743/1) — Lisensi: **CC BY 4.0**.

## Pengembangan Lanjutan (Future Work)

1. Integrasi data panel multi-tahun ISPRA dan uji kuasi-eksperimental (*difference-in-differences*) untuk mengevaluasi efek kausal skema tarif PAYT.
2. Penambahan *confidence flag* berbasis margin jarak centroid untuk menandai kotamadya di zona transisi (`margin < 0,05`).
3. Pengumpulan pencatatan fraksi organik aktual tanpa imputasi serta fitur kapasitas fasilitas pengolahan/kompos.
4. Sub-segmentasi bertingkat khusus di dalam Klaster 1 disertai validasi ketahanan wilayah (LORO) terpisah.
5. Pemantauan *data drift* dan kalibrasi ulang pipeline apabila diterapkan pada periode tahun atau negara lain.
