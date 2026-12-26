# Hyperparameter Tuning & Stability Screening — Milestone 6 (EXP-43 s.d. EXP-45)

**Project ID:** B06 — Pola Pengelolaan Sampah Rumah Tangga  
**Cakupan:** Gerbang reproduksi Milestone 5 (`EXP-43`), Grid Search penuh 240 konfigurasi × 5 fold = 1.200 pelatihan CV pada ruang acuan bersama 11 fitur (`EXP-44`), serta saringan kestabilan turun bertahap pada 223 konfigurasi menggunakan 20 subsampel 80% + 19 iterasi *Leave-One-Region-Out* (LORO) + 1 uji tanpa imputasi `organic` (`EXP-45`).  
**Notebook Terkait:** `notebooks/07_hyperparameter_tuning.ipynb` (asal: `ML_M6_tuning_run.ipynb`, dijalankan 25 Desember 2026; 15 sel tanpa galat; total waktu ~83 menit: 9,4 menit Grid Search + ~73 menit saringan kestabilan).  
**Catatan:** Tahap perbandingan akhir antar-kandidat, penetapan Model Final, dan profiling klaster (`EXP-46`–`EXP-47`) didokumentasikan pada `experiments/model_comparison/`.

---

## 1. Strategi Tuning, Ruang Pencarian, & Protokol Anti-Leakage

### 1.1 Alasan Pemilihan Grid Search Penuh
Grid Search penuh dipilih dibanding Random Search maupun Bayesian Optimization (Optuna) karena seluruh enam hyperparameter bersifat diskret dengan ruang pencarian terukur sebanyak **240 kombinasi** (`60 K-Means + 180 GMM`), sehingga 100% ruang pencarian dapat dievaluasi tuntas dalam waktu kurang dari 10 menit (di luar saringan kestabilan). Loop evaluasi dibangun mandiri (bukan `GridSearchCV`) agar: (1) seluruh representasi dinilai pada satu ruang acuan bersama (**11 fitur**, `sil11`) untuk menghindari bias dimensi; (2) `GMM` yang tidak konvergen dapat diulang pada `max_iter = 500`; dan (3) hasil *fit* preprocessing per indeks latih dapat di-*cache* sehingga identik antarmodel.

### 1.2 Spesifikasi Ruang Pencarian (ID 0–239)

| Model | Hyperparameter | Rentang / Nilai Diskret | Jumlah | Pelatihan CV (5-Fold) | Total Waktu Latih (dtk) | Rata-Rata / Fit (dtk) |
|---|---|---|---:|---:|---:|---:|
| **Keduanya** | `representasi` | `11 fitur`, `7 fitur`, `PCA 4 (dari 7)`, `PCA 5 (dari 7)`, `PCA 6 (dari 7)` *(4 PC = 79,2% var; 5 PC = 90,7% var)* | 5 | − | − | − |
| **Keduanya** | `k` (jumlah klaster) | `2`, `3`, `4` | 3 | − | − | − |
| **K-Means** | `init`, `n_init` | `init ∈ {k-means++, random}`; `n_init ∈ {10, 30}` (`SEED = 42`) | **60 trial** | **300** | **34,418** | **0,115** |
| **GMM** | `covariance_type`, `reg_covar` | `covariance_type ∈ {full, tied, diag, spherical}`; `reg_covar ∈ {1e-6, 1e-4, 1e-2}`; tetap: `n_init = 10`, `max_iter = 100` (ulang `500` bila gagal) | **180 trial** | **900** | **444,740** | **0,494** |
| **Total** | **6 hyperparameter** | **2 bersama + 4 spesifik** | **240 trial** | **1.200** | **479,158** | **0,399** |

### 1.3 Validitas Anti-Leakage & Gerbang Reproduksi (`EXP-43`)
- **Isolasi data uji:** Matriks pemodelan langsung dipotong pada `3.450` baris data latih dari split beku Milestone 1 (`run_ML.zip`); seluruh `863` kotamadya data uji tidak pernah dimuat atau disentuh pada `EXP-43` hingga `EXP-47`.
- **Fit ulang penuh anti-leakage:** Di setiap fold 5-fold CV (`690` baris validasi), setiap 20 subsampel 80%, setiap 19 iterasi LORO, dan uji tanpa imputasi `organic`, seluruh rantai (`Praproses` → `SelektorFiturUnsupervised` → `PCA`) selalu di-*fit* ulang hanya pada indeks latih.
- **Gerbang Reproduksi M5 (`EXP-43`):** Sebelum Grid Search dijalankan, kedelapan konfigurasi acuan Milestone 5 (`F1–F4` pada `k = 2` dan `k = 3`) diverifikasi ulang terhadap `hasil_output_m5.zip` (toleransi `0,001` untuk Silhouette/ARI; `0,1` poin untuk `% sil < 0`). Hasil: **32/32 pemeriksaan cocok**, seluruh partisi latih penuh menghasilkan `ARI = 1,0000`, dan selektor memilih 7 fitur yang identik dengan Milestone 3 (`m6_1_reproduksi.csv`).

---

## 2. Log Eksperimen Tahap Tuning (`EXP-43`–`EXP-45`)

| ID | Eksperimen | Konfigurasi Utama | Seed | Hasil Utama Aktual | Keluaran Utama | Waktu Selesai |
|---|---|---|---|---|---|---|
| **EXP-43** | Gerbang reproduksi M5 | `F1–F4`, `k = 2` & `k = 3` | 42 | `32/32` cocok; ARI latih `1,0000` | `m6_1_reproduksi.csv` | `2026-12-25 10:38:25` |
| **EXP-44** | Grid Search penuh | `240` konfigurasi × `5` fold (`1.200` fit) | 42 | `0` error, `0` non-konvergen; `sil11` maks `0,213` | `m6_2_ringkasan_240.csv`, `m6_2_per_fold.csv` | `2026-12-25 10:47:47` |
| **EXP-45** | Saringan kestabilan turun bertahap | `223` konfig. (`54` KM + `169` GMM); 20 subsampel 80%; 19 LORO; 1 tanpa imputasi | 42 | Hanya **3/30 kelompok** lolos (`ID 2`, `ID 8`, `ID 95`) | `m6_4_saringan.csv`, `m6_4_semua_diperiksa.csv`, `m6_4_loro_rinci.csv` | `2026-12-25 12:01:07` |

---

## 3. Hasil Grid Search (`EXP-44`)

Seluruh `240` konfigurasi (`1.200` fit CV) tuntas tanpa klaster degeneratif, tanpa `NaN`, dan seluruh `900` fit GMM konvergen pada `max_iter = 100`. Rentang `sil11` K-Means relatif rapat (`0,137–0,202`; median `0,152`), sedangkan GMM jauh lebih lebar (`0,080–0,213`; median `0,132`).

### 3.1 Dampak Representasi Fitur (Rata-Rata & Maksimum per Keluarga)

| Model | Representasi | `sil11` Mean (Maks) | `sil7` Mean (Maks) | `sil_model` Mean (Maks) | `DB11` | `% sil < 0` | Waktu (dtk) |
|---|---|---:|---:|---:|---:|---:|---:|
| K-Means | **11 fitur** | **0,170 (0,202)** | 0,179 (0,213) | 0,170 (0,202) | **1,975** | **8,1%** | 0,126 |
| K-Means | 7 fitur | 0,161 (0,191) | 0,205 (0,231) | 0,205 (0,231) | 2,029 | 10,6% | 0,095 |
| K-Means | PCA 4 (dari 7) | 0,159 (0,191) | 0,203 (0,231) | 0,257 (0,279) | 2,035 | 10,8% | 0,107 |
| K-Means | PCA 5 (dari 7) | 0,161 (0,192) | 0,205 (0,231) | 0,226 (0,250) | 2,029 | 10,6% | 0,120 |
| K-Means | PCA 6 (dari 7) | 0,161 (0,192) | 0,205 (0,231) | 0,211 (0,236) | 2,028 | 10,5% | 0,126 |
| GMM | 11 fitur | 0,123 (0,196) | 0,141 (0,230) | 0,123 (0,196) | 2,314 | 27,1% | 0,675 |
| GMM | 7 fitur | 0,129 (0,205) | 0,170 (0,245) | 0,170 (0,245) | 2,291 | 21,8% | 0,540 |
| GMM | PCA 4 (dari 7) | **0,153 (0,213)** | 0,197 (0,251) | 0,247 (0,300) | 2,070 | 14,3% | 0,348 |
| GMM | PCA 5 (dari 7) | 0,151 (0,213) | 0,193 (0,251) | 0,212 (0,270) | 2,111 | 16,6% | 0,417 |
| GMM | PCA 6 (dari 7) | 0,143 (0,210) | 0,182 (0,249) | 0,187 (0,254) | 2,197 | 19,7% | 0,490 |

### 3.2 Dampak Jumlah Klaster `k`

| Model | `k` | `n` Trial | `sil11` Mean (Maks) | `DB11` Mean | `% sil < 0` Mean (Min) | Min Klaster | Waktu (dtk) |
|---|---:|---:|---:|---:|---:|---:|---:|
| K-Means | `k = 2` | 20 | **0,193 (0,202)** | **1,937** | **5,4% (4,0%)** | 33,4% | 0,080 |
| K-Means | `k = 3` | 20 | 0,152 (0,157) | 2,124 | 11,5% (10,3%) | 25,8% | 0,108 |
| K-Means | `k = 4` | 20 | 0,141 (0,152) | 1,997 | 13,5% (9,8%) | 17,1% | 0,157 |
| GMM | `k = 2` | 60 | **0,174 (0,213)** | **2,096** | **13,0% (4,8%)** | 32,9% | 0,392 |
| GMM | `k = 3` | 60 | 0,122 (0,163) | 2,306 | 23,6% (9,3%) | 20,6% | 0,586 |
| GMM | `k = 4` | 60 | 0,123 (0,143) | 2,188 | 23,2% (12,3%) | 15,5% | 0,504 |

### 3.3 Sensitivitas Hyperparameter Spesifik (`m6_2_ringkasan_240.csv`)

| Faktor & Nilai Hyperparameter | `n` | `sil11` Mean (Maks) | `DB11` Mean | `% sil < 0` | `BIC / n` | Waktu (dtk) |
|---|---:|---:|---:|---:|---:|---:|
| K-Means: `init=k-means++`, `n_init=10` | 15 | 0,1622 (0,2018) | 2,019 | 10,1% | − | 0,071 |
| K-Means: `init=k-means++`, `n_init=30` | 15 | 0,1622 (0,2018) | 2,019 | 10,1% | − | 0,173 |
| K-Means: `init=random`, `n_init=10` | 15 | 0,1623 (0,2021) | 2,019 | 10,1% | − | 0,062 |
| K-Means: `init=random`, `n_init=30` | 15 | 0,1622 (0,2020) | 2,019 | 10,1% | − | 0,153 |
| GMM: `covariance_type = spherical` | 45 | **0,1553 (0,2126)** | **2,042** | 19,1% | 18,459 | **0,251** |
| GMM: `covariance_type = tied` | 45 | 0,1467 (0,2010) | 2,082 | **12,4%** | 17,819 | 0,538 |
| GMM: `covariance_type = diag` | 45 | 0,1382 (0,1958) | 2,160 | 22,3% | 18,167 | 0,309 |
| GMM: `covariance_type = full` | 45 | 0,1196 (0,1707) | 2,504 | 25,9% | **17,273** | 0,879 |
| GMM: `reg_covar = 1e-6` | 60 | 0,1381 (0,2125) | 2,202 | 20,4% | 17,926 | 0,473 |
| GMM: `reg_covar = 1e-4` | 60 | 0,1381 (0,2125) | 2,202 | 20,4% | 17,926 | 0,513 |
| GMM: `reg_covar = 1e-2` | 60 | **0,1436 (0,2126)** | **2,185** | **19,0%** | 17,937 | 0,496 |

- **Temuan sensitivitas:** Pada K-Means, `init` dan `n_init` hampir tidak memengaruhi metrik (`DB11` `2,0189–2,0195`; `% sil < 0` `10,09%–10,14%`), sementara `n_init = 30` memperlambat pelatihan `~2,45×`. Pada GMM, `covariance_type` sangat berpengaruh (`spherical` tertinggi secara geometris & tercepat; `tied` terendah pada `% sil < 0`; `full` terburuk secara geometris walau `BIC/n` terendah), dan `13/15` wakil kelompok GMM memakai `reg_covar = 0,01`.
- **Skor mentah tertinggi sebelum saringan:** Sepuluh `sil11` tertinggi (`0,2049–0,2126`) seluruhnya berasal dari `GMM spherical k = 2` pada PCA 4/5/6 dan 7 fitur (posisi #1: `ID 179`, GMM PCA 5 `k = 2`, `sil11 = 0,213`), tetapi kesepuluhnya gagal uji LORO (`0,133–0,217`).

---

## 4. Hasil Saringan Kestabilan Turun Bertahap (`EXP-45`)

Ke-240 konfigurasi dibagi ke dalam **30 kelompok** (`2 model × 5 representasi × 3 nilai k`) dan diurutkan berdasarkan `sil11`. Pengujian dimulai dari peringkat #1 tiap kelompok; bila gagal salah satu dari 4 syarat wajib (**klaster terkecil ≥ 5%**, **konvergen penuh**, **ARI subsampel 80% ≥ 0,80**, dan **ARI LORO sisa min ≥ 0,80**), saringan turun ke peringkat berikutnya. Total **223 konfigurasi** (`54` K-Means + `169` GMM) diuji penuh; 17 sisanya tidak perlu diuji karena peringkat pertama kelompoknya sudah lolos.

- **Hasil penyaringan global:** `223/223` lolos ukuran klaster & konvergensi; `181/223` lolos ARI subsampel (`54/54` K-Means, `127/169` GMM); namun **hanya 3 dari 30 kelompok** lolos syarat ketahanan wilayah `LORO ≥ 0,80` — semuanya berasal dari **11 fitur penuh** (`ID 2`, `ID 8`, dan `ID 95`).

### 4.1 Saringan 15 Wakil Kelompok K-Means (`m6_4_saringan.csv`)

| ID | Representasi | `k` | `init`, `n_init` | `sil11 ± STD` | `sil7` | `% < 0` | ARI Sub | LORO Min | No-Imp* | Status |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| **2** | **11 fitur** | **2** | **`random`, `10`** | **0,202 ± 0,007** | **0,213** | **4,0%** | **0,973** | **0,867** | **0,844** | **LOLOS** |
| 6 | 11 fitur | 3 | `random`, `10` | 0,157 ± 0,009 | 0,164 | 10,3% | 0,932 | 0,287 | 0,888 | Gagal LORO |
| **8** | **11 fitur** | **4** | **`k-means++`, `10`** | **0,152 ± 0,009** | **0,161** | **9,9%** | **0,964** | **0,829** | **0,904** | **LOLOS** |
| 12 | 7 fitur | 2 | `k-means++`, `10` | 0,191 ± 0,007 | 0,230 | 5,8% | 0,969 | 0,644 | 0,931 | Gagal LORO |
| 18 | 7 fitur | 3 | `random`, `10` | 0,152 ± 0,008 | 0,194 | 11,6% | 0,978 | 0,269 | 0,920 | Gagal LORO |
| 20 | 7 fitur | 4 | `k-means++`, `10` | 0,139 ± 0,009 | 0,190 | 14,3% | 0,963 | 0,538 | 0,906 | Gagal LORO |
| 24 | PCA 4 (dari 7) | 2 | `k-means++`, `10` | 0,191 ± 0,007 | 0,230 | 5,8% | 0,964 | 0,633 | 0,927 | Gagal LORO |
| 29 | PCA 4 (dari 7) | 3 | `k-means++`, `30` | 0,150 ± 0,007 | 0,192 | 12,0% | 0,971 | 0,274 | 0,927 | Gagal LORO |
| 35 | PCA 4 (dari 7) | 4 | `random`, `30` | 0,137 ± 0,008 | 0,188 | 14,7% | 0,953 | 0,492 | 0,892 | Gagal LORO |
| 36 | PCA 5 (dari 7) | 2 | `k-means++`, `10` | 0,192 ± 0,007 | 0,231 | 5,6% | 0,962 | 0,650 | 0,927 | Gagal LORO |
| 43 | PCA 5 (dari 7) | 3 | `random`, `30` | 0,152 ± 0,008 | 0,194 | 11,8% | 0,977 | 0,276 | 0,908 | Gagal LORO |
| 45 | PCA 5 (dari 7) | 4 | `k-means++`, `30` | 0,139 ± 0,009 | 0,189 | 14,2% | 0,965 | 0,529 | 0,866 | Gagal LORO |
| 50 | PCA 6 (dari 7) | 2 | `random`, `10` | 0,192 ± 0,007 | 0,231 | 5,6% | 0,966 | 0,645 | 0,932 | Gagal LORO |
| 54 | PCA 6 (dari 7) | 3 | `random`, `10` | 0,153 ± 0,008 | 0,194 | 11,7% | 0,978 | 0,276 | 0,924 | Gagal LORO |
| 56 | PCA 6 (dari 7) | 4 | `k-means++`, `10` | 0,139 ± 0,008 | 0,189 | 14,3% | 0,960 | 0,539 | 0,859 | Gagal LORO |

### 4.2 Saringan 15 Wakil Kelompok GMM (`m6_4_saringan.csv`)

| ID | Representasi | `k` | `cov`, `reg` | `sil11 ± STD` | `sil7` | `% < 0` | ARI Sub | LORO Min | No-Imp* | Status |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| 65 | 11 fitur | 2 | `tied`, `0,01` | 0,196 ± 0,047 | 0,230 | 9,9% | 0,705 | -0,073 | -0,074 | Gagal Sub & LORO |
| 83 | 11 fitur | 3 | `spherical`, `0,01` | 0,115 ± 0,014 | 0,124 | 40,6% | 0,748 | 0,434 | 0,831 | Gagal Sub & LORO |
| **95** | **11 fitur** | **4** | **`spherical`, `0,01`** | **0,129 ± 0,010** | **0,140** | **28,3%** | **0,952** | **0,807** | **0,874** | **LOLOS** |
| 107 | 7 fitur | 2 | `spherical`, `0,01` | 0,205 ± 0,009 | 0,245 | 5,5% | 0,958 | 0,217 | 0,949 | Gagal LORO |
| 119 | 7 fitur | 3 | `spherical`, `0,01` | 0,136 ± 0,012 | 0,173 | 22,0% | 0,943 | 0,172 | 0,836 | Gagal LORO |
| 128 | 7 fitur | 4 | `diag`, `0,01` | 0,129 ± 0,011 | 0,172 | 23,8% | 0,947 | 0,573 | 0,898 | Gagal LORO |
| 143 | PCA 4 (dari 7) | 2 | `spherical`, `0,01` | 0,213 ± 0,009 | 0,251 | 5,7% | 0,951 | 0,193 | 0,975 | Gagal LORO |
| 155 | PCA 4 (dari 7) | 3 | `spherical`, `0,01` | 0,156 ± 0,011 | 0,194 | 12,8% | 0,893 | 0,268 | 0,828 | Gagal LORO |
| 161 | PCA 4 (dari 7) | 4 | `tied`, `0,01` | 0,140 ± 0,006 | 0,190 | 13,1% | 0,925 | 0,450 | 0,863 | Gagal LORO |
| 179 | PCA 5 (dari 7) | 2 | `spherical`, `0,01` | 0,213 ± 0,008 | 0,251 | 4,9% | 0,964 | 0,168 | 0,702 | Gagal LORO |
| 185 | PCA 5 (dari 7) | 3 | `tied`, `0,01` | 0,163 ± 0,009 | 0,200 | 10,3% | 0,889 | 0,296 | 0,294 | Gagal LORO |
| 195 | PCA 5 (dari 7) | 4 | `tied`, `1e-06` | 0,137 ± 0,007 | 0,189 | 13,3% | 0,849 | 0,387 | 0,651 | Gagal LORO |
| 215 | PCA 6 (dari 7) | 2 | `spherical`, `0,01` | 0,210 ± 0,009 | 0,249 | 4,8% | 0,968 | 0,192 | 0,963 | Gagal LORO |
| 221 | PCA 6 (dari 7) | 3 | `tied`, `0,01` | 0,156 ± 0,015 | 0,198 | 9,3% | 0,651 | 0,264 | 0,274 | Gagal Sub & LORO |
| 231 | PCA 6 (dari 7) | 4 | `tied`, `1e-06` | 0,143 ± 0,011 | 0,190 | 13,3% | 0,817 | 0,387 | 0,689 | Gagal LORO |

*\*`No-Imp` = ARI tanpa 388 baris imputasi `organic` (dilaporkan sebagai pelengkap, bukan syarat gugur).*

### 4.3 Analisis Kegagalan LORO & Selektor Fitur
- `SelektorFiturUnsupervised` memilih 7 fitur identik di seluruh fold CV, 20 subsampel, dan uji tanpa imputasi, namun bergeser 1 fitur pada `2/19` iterasi LORO: tanpa **Lombardia** (`glass → plastic`) dan tanpa **Calabria** (`other → csor`).
- `Calabria` memicu ARI minimum pada `15/30` kelompok, `Lombardia` pada `14/30`, dan `Liguria` pada `1/30`. Meski demikian, pergeseran selektor tidak menjelaskan seluruh kegagalan karena `K-Means 11D k = 3` (tanpa selektor) juga gagal LORO saat `Lombardia` (`0,287`) dan `Campania` (`0,331`) ditahan.

---

## 5. Konfigurasi Terbaik per Keluarga Model & Evaluasi Dampak Tuning

| Model | Best Parameters (Lolos 4/4 Syarat Saringan) | Best CV Score (`sil11`) | STD | Per-Fold Range (`m6_2_per_fold.csv`) |
|---|---|---:|---:|---|
| **K-Means (ID 2)** | `representasi=11 fitur`, `k=2`, `init=random`, `n_init=10`, `random_state=42` | **0,202** | **0,007** | `0,1908 – 0,2118` (menang 5/5 fold) |
| **GMM (ID 95)** | `representasi=11 fitur`, `k=4`, `covariance_type=spherical`, `reg_covar=0,01`, `n_init=10`, `random_state=42` | **0,129** | **0,010** | Kalah `-0,061` s.d. `-0,085` vs ID 2 di 5/5 fold |

- **Evaluasi jujur dampak tuning:** Pada `K-Means`, `ID 2` (`init = random`) hanya unggul tipis **`+0,000222` (`0,11%`)** atas konfigurasi bawaan Milestone 1 (`ID 0`, `init = k-means++`, `sil11 = 0,201835`). Pada `GMM 11D k = 4`, `ID 95` (`spherical, 0,01`) jauh melampaui `full, 1e-6` (`0,129` vs `0,088`, ~4× lebih cepat), tetapi terhadap bawaan M2 (`diag, 1e-6`) hanya naik `+0,0066` sementara `% sil < 0` justru naik (`26,0% → 28,3%`).
- **Catatan kejujuran metodologis:** Ambang saringan disusun setelah hasil M1–M5 diketahui, dengan ambang LORO dinaikkan dari rancangan `0,70` ke `0,80` agar seragam dengan M5 (tidak ada satu pun dari 223 konfigurasi yang bernilai di antara `0,70` dan `0,80`, sehingga kedua ambang meloloskan 3 konfigurasi yang sama persis).
