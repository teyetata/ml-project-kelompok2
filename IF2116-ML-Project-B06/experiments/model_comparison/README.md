# Model Comparison, Diagnostics & Final Selection — Milestone 5, 6, & 7 (EXP-35–EXP-42, EXP-46–EXP-47)

**Project ID:** B06 — Pola Pengelolaan Sampah Rumah Tangga  
**Cakupan:**
- **Milestone 5 (`EXP-35`–`EXP-42`):** Evaluasi diagnostik komparatif 4 finalis M1–M4 (`F1–F4`, masing-masing `k = 2` dan `k = 3`, total 8 konfigurasi) tanpa penyetelan ulang pada `3.450` data latih (*Error Distribution*, *Segment Analysis*, *Threshold & Decision Sensitivity*, *Diagnostic Curves*, *Learning Curves*, dan *Robustness & Stability*).
- **Milestone 6 (`EXP-46`–`EXP-47`):** Perbandingan multi-model pasca-tuning pada ruang acuan bersama 11 fitur (`sil11`), analisis kesepakatan partisi (*pairwise ARI*), penetapan resmi **Model Final (`K-Means 11D k = 2`, `ID 2`)**, ketahanan wilayah 19 region, dan perbandingan profil klaster Model Final vs Baseline `k = 3`.
- **Milestone 7 (Verifikasi & Hold-Out):** Gerbang reproduksi CV 3 model utama Tabel 3 M6 melalui `src/model_sampah.py` (`m7_1_perbandingan_cv.csv`) dan perbandingan akhir Model Final vs Baseline pada `863` kotamadya *hold-out test set* (`m7_2_evaluasi_latih_vs_uji.csv`).

**Notebook Terkait:** `notebooks/08_model_comparison.ipynb` (asal: `ML_final_M2_M3_M4_M5_rev_run.ipynb` Bagian M5, `ML_M6_tuning_run.ipynb` Bagian EXP-46–47, dan verifikasi `ML_M7_final_evaluation_run.ipynb`).

---

## Bagian I — Diagnostik Komparatif Empat Finalis Milestone 5 (`EXP-35` s.d. `EXP-42`)

### 1.1 Log Eksperimen Diagnostik Milestone 5 (`2026-12-24`)

| ID | Eksperimen | Konfigurasi / Seed | Hasil Utama Aktual | Keluaran |
|---|---|---|---|---|
| **EXP-35** | Gerbang reproduksi M1–M4 | 8 konfigurasi (`F1–F4`, `k = 2 & 3`); seed `42` | `36/36` angka acuan cocok dalam toleransi | `m5_1_reproduksi.csv` |
| **EXP-36** | E1 Error Distribution & acuan Gaussian | 8 konfig.; 20 acuan Gaussian; seed `42` & `4000–4019` | Kota bermasalah (`sil < 0` OOF): `87–1.373` per konfig. | `m5_2_*.csv` |
| **EXP-37** | E2 Segment Analysis | 8 konfig. × wilayah, ukuran, urbanisasi, tarif, kualitas data | `44` baris kombinasi segmen sulit & `51` tidak stabil | `m5_3_*.csv` |
| **EXP-38** | E3 Threshold & Decision Sensitivity | Margin, posterior, `k = 2 vs 3`, winsorizing, PCA 4–6 | ARI terendah pada variasi winsorizing: `0,748` (`F2 k=3`) | `m5_4_*.csv` |
| **EXP-39** | E4 Diagnostic Curve | 8 konfig.; seed `42` | Plot silhouette, margin/posterior, kepadatan PC1, PCA 2D | `gambar/m5_5_*.png` |
| **EXP-40** | E5 Learning Curve | 5 ukuran (`10%–100%`) × 5 fold; seed `3000–3009` | Gap latih–val `0,000–0,002` pada `100%`; ARI `0,839–0,979` | `m5_6_*.csv` |
| **EXP-41** | E6 Robustness & Stability | Noise `σ ∈ {0,05; 0,10; 0,20}` (seed `2000–2019`), LORO, imputasi, 35 ekstrem, ablasi | ARI LORO sisa min `0,288` (`F1 k=3`); ablasi min `0,294` | `m5_7_*.csv` |
| **EXP-42** | Ringkasan uji dugaan penyebab | 6 dugaan penyebab (Tabel 1.6 M5); seed `42` | Status tiap dugaan dirangkum untuk `k = 2` & `k = 3` | `m5_8_uji_dugaan.csv` |

### 1.2 Perbandingan 8 Konfigurasi Finalis M5 (Ruang Model Masing-Masing & Uji Ketahanan)

| Finalis & `k` | Sil CV (Ruang Sendiri) | DB | `% sil < 0` (`n`) | Δ Sil vs Maks Gaussian | Noise `σ=0,20` ARI | LORO Sisa Min | Tanpa Imputasi ARI | Tanpa 35 Ekstrem ARI | Ablasi Min (Fitur) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **F1: KM 11D (`k=2`)** | 0,202 | 1,891 | 4,1% (`140`) | `+0,041` (`0,202 vs 0,161`) | **0,883** | **0,871** | 0,843 | 0,949 | 0,723 (`sor`) |
| F2: GMM diag 11D (`k=2`) | 0,183 | 2,099 | 15,2% (`523`) | `+0,028` (`0,189 vs 0,161`) | 0,847 | 0,575 | 0,923 | 0,977 | 0,350 (`sor`) |
| F3: KM 7D (`k=2`) | 0,230 | 1,713 | 3,4% (`117`) | `+0,043` (`0,230 vs 0,187`) | 0,870 | 0,767 | **0,931** | 0,972 | 0,588 (`sor`) |
| F4: KM PCA 5D (`k=2`) | 0,250 | 1,586 | 2,5% (`87`) | `+0,043` (`0,249 vs 0,206`) | 0,870 | 0,818 | 0,927 | 0,965 | 0,590 (`sor`) |
| F1: KM 11D (`k=3`, Base) | 0,155 | 2,101 | 10,5% (`363`) | `+0,036` (`0,154 vs 0,118`) | 0,836 | **0,288** | 0,923 | 0,910 | **0,294 (`other`)** |
| F2: GMM diag 11D (`k=3`) | 0,108 | 2,488 | **39,8% (`1.373`)** | `-0,003` (`0,105 vs 0,108`) | **0,776** | **0,307** | **0,591** | 0,942 | 0,396 (`sor`) |
| F3: KM 7D (`k=3`) | 0,194 | 1,683 | 5,1% (`175`) | `+0,044` (`0,195 vs 0,151`) | 0,848 | 0,639 | 0,920 | **0,991** | 0,510 (`msw_pc`) |
| F4: KM PCA 5D (`k=3`) | 0,216 | 1,557 | 3,8% (`131`) | `+0,047` (`0,218 vs 0,171`) | 0,849 | 0,647 | 0,907 | 0,971 | 0,528 (`msw_pc`) |

- **Temuan perbandingan lintas ruang (M5):** Keunggulan `F3`/`F4` bergantung pada ruang evaluasi — pada `k = 2`, `% sil < 0` `F3` di ruang 7D sebesar `3,4%` vs `F1` `7,8%`, tetapi di ruang 11D berbalik menjadi `5,8%` vs `F1` `4,1%` (`sil11` `F3/F4` = `0,191–0,192` vs `F1` `0,202`).
- **Temuan kelemahan paling menonjol:** `F2 k = 3` mencatat `39,8%` `sil < 0` (Marche `69,512%`, Lazio `61,905%`), sensitif tanpa winsorizing (`ARI 0,748`), sensitif tanpa imputasi `organic` (`0,591`), dan median posterior maksimumnya tetap tinggi (`0,987`) meski `805` kota berposterior `≥ 0,95` bersilhouette negatif. Pada seluruh 8 konfigurasi, penurunan ARI LORO terbesar selalu terjadi saat **Lombardia** (`982` kota latih = `28,5%`) ditahan.
- **Saringan deskriptif `k = 3` (M5):** Keempat finalis lulus saringan klaster tambahan (`F1`: `28,78%` berbeda pada `msw_pc, metal, other`; `F2`: `48,46%` pada `cres, other`; `F3`: `25,86%` dan `F4`: `25,68%` pada `msw_pc, glass, other`), namun seluruhnya mengalami penurunan Silhouette CV dan penurunan ketahanan LORO dibanding `k = 2`.

---

## Bagian II — Perbandingan Multi-Model & Penetapan Model Final Milestone 6 (`EXP-46` & `EXP-47`)

### 2.1 Log Eksperimen Tahap Pemilihan (`2026-12-25`)

| ID | Eksperimen | Aturan / Cakupan | Hasil Utama Aktual | Keluaran | Waktu Selesai |
|---|---|---|---|---|---|
| **EXP-46** | Pemilihan Model Final | Aturan 3 tahap `keputusan_M6.md` bagian 5 | `K-Means 11 fitur k = 2` (`ID 2`) terpilih langsung tanpa pemecah seri | `m6_5_kandidat_seri.csv` | `2026-12-25 12:01:07` |
| **EXP-47** | Profiling klaster akhir | Model Final (`k = 2`) & profil pendukung Baseline (`k = 3`) | Median satuan asli, mean z-score, tabulasi eksternal, & AMI | `m6_6_*.csv` | `2026-12-25 12:01:10` |

### 2.2 Matriks Perbandingan Multi-Model pada 5-Fold CV (`sil11`, Tabel Wajib 3 M6 & `m7_1_perbandingan_cv.csv`)

| Model & Konfigurasi | `sil11 ± STD` ↑ | `DB11` ↓ | `% sil < 0` ↓ | `sil7` | Min Klaster | `ARI Sub` ↑ | `LORO Min` ↑ | Param / Waktu | Status & Keputusan |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **K-Means Terbaik (`ID 2`)** *(11D, `k=2`, `random`, `n_init=10`)* | **0,202 ± 0,007** | **1,889** | **3,97%** *(4,0%)* | 0,213 | 34,2% | **0,973** | **0,867** | **22 / 0,034s** | **MODEL FINAL (Lolos)** |
| Baseline K-Means (`ID 4`) *(11D, `k=3`, `k-means++`, `n_init=10`)* | 0,155 ± 0,008 | 2,101 | 10,52% *(10,5%)* | 0,163 | 26,8% | 0,927 | 0,288 | 33 / 0,064s | Pembanding (Gagal LORO) |
| GMM Terbaik (`ID 95`) *(11D, `k=4`, `spherical`, `reg=0,01`)* | 0,129 ± 0,010 | 2,132 | 28,29% *(28,3%)* | 0,140 | 14,1% | 0,952 | 0,807 | 51 / 0,260s | Pembanding (Lolos) |
| K-Means 11D `k=4` (`ID 8`) *(11D, `k=4`, `k-means++`, `n_init=10`)* | 0,152 ± 0,009 | 1,934 | 9,86% *(9,9%)* | 0,161 | 17,3% | 0,964 | 0,829 | 44 / 0,083s | Lolos (`sil11 −0,050`) |
| GMM PCA 5 `k=2` (`ID 179`) *(PCA 5 dari 7D, `spherical`, `reg=0,01`)* | 0,213 ± 0,008 | 1,818 | 4,90% | 0,251 | − | 0,964 | 0,168 | 13* / 0,202s | Skor maks; Gagal LORO |

*\*`GMM PCA 5` memerlukan selektor 7 fitur dan proyeksi PCA tambahan. Tiga baris pertama diverifikasi ulang oleh gerbang reproduksi Milestone 7 (`m7_1_perbandingan_cv.csv`) dan dinyatakan **LULUS** dalam toleransi.*

### 2.3 Kesepakatan Partisi (*Pairwise ARI*) pada Data Latih (`N = 3.450`)

| Pasangan Model yang Dibandingkan | Pairwise ARI | Makna Perbandingan |
|---|---:|---|
| Model Final (`ID 2`, `random`) vs `F1 k = 2` M5 (`k-means++`) | **0,9965** | Hampir identik (hanya `3` dari `3.450` kota berbeda); hasil *robustness* M5 relevan sebagai indikasi |
| `K-Means 7D k = 2` vs `K-Means PCA 5D k = 2` | **0,986** | PCA 5D hampir tidak mengubah partisi 7 fitur |
| Model Final (`ID 2`, 11D) vs `K-Means 7D / PCA 5D k = 2` | **0,704 – 0,706** | Representasi mengubah partisi nyata karena 7D/PCA membuang `cres`, `csor`, `plastic`, `metal` |
| `K-Means 11D k = 4 (ID 8)` vs `GMM 11D k = 4 (ID 95)` | **0,650** | Kesepakatan sedang antar-keluarga pada `k = 4` |
| Model Final (`ID 2`, `k = 2`) vs Baseline (`ID 4`, `k = 3`) | **0,493** | Pergeseran moderat akibat penambahan klaster ketiga |
| Model Final (`ID 2`, `k = 2`) vs `K-Means 11D k = 4 (ID 8)` | **0,304** | Kesepakatan rendah akibat perbedaan granularitas `k` |
| Model Final (`ID 2`, `k = 2`) vs `GMM 11D k = 4 (ID 95)` | **0,263** | Kesepakatan rendah akibat perbedaan keluarga model & `k` |

### 2.4 Keputusan & Justifikasi Lima Aspek Penetapan Model Final (`ID 2`)

Dari 3 kandidat yang lolos saringan (`ID 2`: `0,202`; `ID 8`: `0,152`; `ID 95`: `0,129`), selisih dua peringkat teratas adalah **`+0,050`**, jauh melampaui batas seri `0,02`, sehingga pemecah seri Tahap 3 tidak diperlukan.

| Pertimbangan | Hasil Empiris & Alasan Penetapan (`K-Means 11D k = 2`, `init=random`, `n_init=10`, `seed=42`) |
|---|---|
| **Performa** | `sil11 = 0,202 ± 0,007`, tertinggi di antara kandidat lolos (`+0,047` atas baseline `k = 3`, `+0,050` atas `KM k = 4`, `+0,073` atas `GMM k = 4`), menang di `5/5` fold (`0,1908–0,2118`); `DB11` terbaik (`1,889`) dan `% sil < 0` terendah (`3,97%`). |
| **Stabilitas** | STD antar-fold rendah (`0,0075`); `ARI subsampel 80% = 0,973`; `ARI LORO min = 0,867` (Lombardia: sisa `0,867`, tahan `0,941`; 18 region lain sisa `0,918–0,992`, tahan min `0,828` di Toscana, 5 region = `1,000`); `ARI` tanpa imputasi `0,844` (`≥ 0,80` umum, `< 0,85` H6 M3). |
| **Kompleksitas** | Paling sederhana di antara kandidat lolos: `22` parameter centroid (`2 × 11`) tanpa ketergantungan selektor fitur atau transformator PCA. |
| **Efisiensi** | `0,034` dtk/fold — `~1,9×` lebih cepat dari baseline `k = 3` (`0,064s`) dan `7,6×` lebih cepat dari GMM terbaik (`0,260s`). |
| **Kesesuaian Tujuan** | Mempertahankan seluruh 11 fitur sehingga biaya residu (`cres`) ikut membentuk partisi bersama pemilahan (`csor` nyaris netral); menghasilkan 2 segmen seimbang (`65,71%` vs `34,29%`) dengan keterkaitan lemah terhadap wilayah (`AMI geo = 0,048`) dan artefak (`gap_flag = -0,000`; `flag_imputasi = 0,031`). |

---

## Bagian III — Perbandingan Akhir pada *Hold-Out Test Set* (`n = 863`, Milestone 7)

Evaluasi tunggal pada `863` kotamadya data uji yang dikunci sejak Milestone 1 mengonfirmasi keunggulan dan konsistensi Model Final terhadap Baseline `k = 3` (`m7_2_evaluasi_latih_vs_uji.csv`):

| Model | Subset | `n` | Silhouette ↑ | `% sil < 0` ↓ | Davies-Bouldin ↓ | SSE / Sampel | Klaster Terkecil |
|---|---|---:|---:|---:|---:|---:|---:|
| **Final K-Means `k = 2` (`ID 2`)** | Latih | 3.450 | 0,202 | 3,45% | 1,894 | 8,901 | 34,29% (`2.267 / 1.183`) |
| **Final K-Means `k = 2` (`ID 2`)** | **Uji (Hold-Out)** | **863** | **0,218** | **4,98%** | **1,816** | **8,865** | **34,30% (`567 / 296`)** |
| Baseline K-Means `k = 3` (`ID 4`) | Latih | 3.450 | 0,154 | 10,81% | 2,116 | 8,038 | 28,78% (`1.460 / 997 / 993`) |
| Baseline K-Means `k = 3` (`ID 4`) | Uji (Hold-Out) | 863 | 0,160 | 10,43% | 2,073 | 7,991 | 28,62% |

- **Verifikasi 3/3 Kriteria Konsistensi Pra-Tetap M7:** (1) `|Sil uji − Sil CV| = 0,0158 ≤ 0,02` (**LULUS**); (2) selisih proporsi klaster terbesar = `0,0091` poin persen `≤ 5,0` (**LULUS**); (3) klaster terkecil uji = `34,30% ≥ 5,0%` (**LULUS**) → Status akhir: **KONSISTEN**.
- **Trade-off yang dicatat terbuka:** Memilih `k = 2` memaksimalkan ketahanan wilayah (`LORO 0,867` vs `0,288`) dan pemisahan internal (`0,218` vs `0,160` pada uji), tetapi mengorbankan rincian sub-segmen kota kecil bertimbulan rendah pada `k = 3` (`334,9` kg/kapita; `78,8%` kota kecil), sementara seluruh `43` kota uji bersilhouette negatif (`4,98%`) menumpuk pada Klaster 1 (`14,53%` dari `296` kota).
