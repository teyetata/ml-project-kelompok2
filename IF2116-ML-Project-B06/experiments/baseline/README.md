# Baseline Experiment — K-Means (11 Fitur, k = 3)

**Project ID:** B06 — Pola Pengelolaan Sampah Rumah Tangga  
**Model Baseline:** `K-Means` (`k = 3`, 11 fitur clustering aktif, dibekukan sejak Milestone 1 / UTS)  
**Notebook Terkait:** `notebooks/04_baseline_model.ipynb` (asal: `ML_final_UTS.ipynb` Bagian 5.2–5.9; verifikasi ulang di M2, M3, M5, M6, dan M7)

---

## 1. Peran dan Konfigurasi Baseline (Dibekukan)

Baseline **K-Means (`k = 3`)** ditetapkan sejak Milestone 1 sebagai titik acuan tetap (*frozen benchmark*) untuk seluruh eksperimen lanjutan (Milestone 2–7). Jumlah klaster `k = 3` dipilih *a priori* tanpa disapu agar selaras dengan tiga tingkat variabel eksternal `geo` dan `urb` (keduanya tidak dimasukkan sebagai fitur jarak), lalu dibekukan agar tidak berubah mengikuti `k` yang lebih baik.

| Komponen | Spesifikasi Aktual |
|---|---|
| Algoritma | `sklearn.cluster.KMeans` |
| Hyperparameter | `n_clusters=3`, `init='k-means++'`, `n_init=10`, `max_iter=300`, `tol=1e-4`, `algorithm='lloyd'`, `random_state=42` |
| Jumlah parameter bebas | `33` parameter centroid (`3 klaster × 11 fitur`) |
| Fitur clustering (11D) | `tc`, `cres`, `csor`, `msw_pc`, `sor`, `organic`, `paper`, `glass`, `plastic`, `metal`, `other` |
| Preprocessing | Imputasi median bertingkat (`province` ≥ 5 → `region_impute` → nasional) → `log1p` (`tc`, `cres`, `csor`, `msw_pc`, `metal`) → Winsorizing `P1–P99` → z-score (*fit* hanya pada data latih / 4 fold latih) |
| Pembagian data beku | Hold-out 80:20 *stratified* `region_impute` (`3.450` latih / `863` uji; `SEED = 42`) + 5-fold CV beku (`2.760` latih / `690` validasi per fold) |
| Penugasan titik baru | Centroid terdekat (`predict()` bawaan) + uji ketahanan seragam `1-NN` |

---

## 2. Log Eksperimen Tahap Baseline (Milestone 1)

| ID | Eksperimen | Konfigurasi Utama | Hasil Utama Aktual | Bagian Notebook UTS |
|---|---|---|---|---|
| **EXP-01** | Struktur awal (PCA & Hopkins) | PCA 3 komponen; Hopkins 10 seed; z-score vs rank (`3.441` baris lengkap) | Varians 3 PC: `54,9%` (z-score) & `56,8%` (rank); Hopkins: `0,900` (z-score) vs `0,600` (rank) | 3.1.10 |
| **EXP-02** | Preprocessing & diagnostik kebocoran | Imputasi bertingkat, `log1p`, Winsor `P1–P99`, z-score (*fit* pada train) | Fit train vs seluruh data: selisih mean maks `0,013` SD; rasio SD `0,992–1,006`; selisih P99 maks `0,132` SD (`paper`) | 4.4–4.6 |
| **EXP-03** | Baseline K-Means `k = 3` | `k-means++`, `n_init = 10`, `SEED = 42` | Sil. CV `0,155 ± 0,008`; Sil. train `0,154`; DB CV `2,101 ± 0,063`; ARI seed `0,987`; ARI subsampel `0,934` | 5.2–5.9 |

---

## 3. Hasil Evaluasi Metrik Internal (CV, Train Penuh, dan Hold-Out Uji)

| Subset Evaluasi | n | Silhouette (`sil11`) ↑ | % sil < 0 ↓ | Davies-Bouldin (`DB11`) ↓ | Rasio B/W ↑ | SSE / Sampel | Klaster Terkecil |
|---|---:|---:|---:|---:|---:|---:|---:|
| **5-Fold CV (Validasi)** *(M1, M6, M7)* | 690 / fold | `0,155 ± 0,008` | `10,5 ± 1,3%` (`10,52%`) | `2,101 ± 0,063` | `0,371 ± 0,018` | − | `26,8%` |
| **Data Latih Penuh (Dalam-Sampel)** *(M1, M7)* | 3.450 | `0,154` | `10,81%` (`373` kota) | `2,116` | `0,368` | `8,038` | `28,78%` |
| **Hold-Out Test Set** *(pembanding M7)* | 863 | `0,160` | `10,43%` | `2,073` | − | `7,991` | `28,62%` |

- **Metrik pelengkap CV:** Silhouette aturan seragam `1-NN` = `0,142 ± 0,008`; Silhouette pada ruang 7 fitur (`sil7`, M6) = `0,163`; waktu latih rata-rata = `0,054` dtk/fold (M3) / `0,064` dtk/fold (M6).
- **Distribusi ukuran klaster data latih (`N = 3.450`):** Klaster 0 = `1.460` (`42,32%`), Klaster 1 = `997` (`28,90%`), Klaster 2 = `993` (`28,78%`).

---

## 4. Uji Stabilitas, Diagnostik, dan Robustness (M1, M5, M6)

| Dimensi Pengujian | Sumber | Hasil Aktual Baseline (`k = 3`) | Catatan / Interpretasi |
|---|---|---|---|
| **ARI Seed** (20 seed: 1000–1019) | M1 / M3 | Rata-rata `0,987` (min `0,957`) | Sangat stabil terhadap inisialisasi acak |
| **ARI Subsampel 80%** (20 ulangan, tanpa fit ulang PP) | M1 / M5 | Rata-rata `0,934` (min `0,861`; min klaster `24,6–28,8%`) | Stabil terhadap subsampel acak |
| **ARI Subsampel 80%** (20 ulangan, **fit ulang PP**) | M6 | Rata-rata `0,927` | Tetap lulus ambang `≥ 0,80` |
| **Leave-One-Region-Out (LORO, 19 region)** | M5 / M6 | ARI sisa min `0,288` (Lombardia ditahan; Campania `0,329`); ARI tahan min `0,604` (`13/19` dinilai) | **GAGAL saringan M6 (`< 0,80`)** — kelemahan paling kritis |
| **Pengeluaran 388 baris imputasi `organic`** | M3 / M5 | `ARI = 0,923` (`2,711%` kota berpindah) | Stabil (`≥ 0,85`) |
| **Pengeluaran 35 kota ekstrem (norma terbesar)** | M5 | `ARI = 0,910` (`3,104%` berpindah) | Stabil |
| **Noise Gaussian (`σ = 0,05 / 0,10 / 0,20`)** | M5 | `ARI = 0,930 / 0,894 / 0,836` (`5,757%` berpindah pada `σ = 0,20`) | Stabil hingga `σ = 0,20` |
| **Variasi Winsorizing** | M5 | Tanpa: `0,901`; `P0,5–99,5`: `0,910`; `P2,5–97,5`: `0,979` | Cukup tahan |
| **Ablasi 1 fitur paling sensitif** | M3 / M5 | Buang `other` → `ARI = 0,294` (`43,333%` kota berpindah) | Sangat bergantung pada `other` untuk klaster ke-3 |
| **Analisis Kota Bermasalah (OOF)** | M5 | `363` kota `sil < 0` (`10,5%`); `258` di perbatasan (`71,1%`); `20` irisan outlier; `705` margin `< 0,10`; `151` tidak konsisten | Lebih banyak kota perbatasan dibanding `k = 2` (`140` kota `sil < 0`) |
| **Learning Curve (`10% → 100%` data latih)** | M5 | Sil latih `0,162 → 0,156`; Sil validasi `0,154 → 0,155` (gap `0,001`); ARI vs penuh `0,720 → 0,937` | Tidak ada indikasi *overfitting* |
| **Acuan Gaussian tanpa klaster (20 simulasi)** | M5 | Sil asli `0,154` vs maks Gaussian `0,118` (selisih `+0,036`) | Di bawah ambang `+0,05` |

---

## 5. Profil Klaster Baseline (Data Latih, `N = 3.450`) & Pemeriksaan Eksternal (AMI)

### 5.1 Profil Median Satuan Asli (dan Mean z-score dalam Kurung)

| Indikator / Fitur | Klaster 0 (`n = 1.460`; `42,32%`) | Klaster 1 (`n = 997`; `28,90%`) | Klaster 2 (`n = 993`; `28,78%`) |
|---|---|---|---|
| `tc` — Biaya total (EUR/kapita) | `115,54` (`-0,51`) | `185,32` (`+0,77`) | `139,79` (`-0,02`) |
| `cres` — Biaya residu (EUR/kapita) | `28,99` (`-0,61`) | `74,44` (`+0,91`) | `42,09` (`-0,03`) |
| `csor` — Biaya terpilah (EUR/kapita) | `47,09` (`-0,05`) | `44,53` (`-0,12`) | `55,87` (`+0,20`) |
| `csor_share` — `csor / (cres + csor)` | `0,618` | `0,376` | `0,586` |
| `msw_pc` — Timbulan (kg/kapita) | `454,22` (`+0,19`) | `498,34` (`+0,51`) | `334,89` (`-0,78`) |
| `sor` — Rasio pemilahan (%) | `78,65%` (`+0,64`) | `49,37%` (`-1,06`) | `70,08%` (`+0,13`) |
| `organic` (%) | `27,55%` (`+0,25`) | `9,67%` (`-0,84`) | `29,15%` (`+0,47`) |
| `paper` / `glass` (%) | `12,21` (`+0,39`) / `9,07` (`-0,07`) | `8,71` (`-0,55`) / `6,99` (`-0,57`) | `10,78` (`-0,01`) / `11,40` (`+0,67`) |
| `plastic` / `metal` (%) | `5,94` (`-0,02`) / `2,18` (`+0,58`) | `4,15` (`-0,59`) / `0,90` (`-0,55`) | `7,38` (`+0,63`) / `1,16` (`-0,30`) |
| `other` (%) | `11,08%` (`+0,70`) | `5,12%` (`-0,43`) | `4,35%` (`-0,60`) |
| Median penduduk (jiwa) | `4.528` | `4.577` | `2.275` |
| Komposisi `geo` (Sel. / Tgh. / Utr.) | `4,8% / 6,0% / 89,2%` | `39,0% / 19,6% / 41,4%` | `57,0% / 16,5% / 26,4%` |
| Adopsi PAYT (`d_fee = 1`) / Kota Kecil | `24,6%` / `54,5%` | `3,1%` / `51,6%` | `4,1%` / `78,8%` |
| Label deskriptif sementara | *Pemilahan tinggi, biaya residu rendah, dominan Utara* | *Pemilahan rendah, biaya residu tinggi, organik rendah* | *Pemilahan menengah-tinggi, timbulan rendah, kota kecil, dominan Selatan* |

### 5.2 Adjusted Mutual Information (AMI) terhadap 9 Variabel Penjelas (Bukan *Ground Truth*)

| Variabel Eksternal | `geo` | `region_impute` | `d_fee` | `sea` | `urb_rev` | `size_class` | `flag_imputasi` | `gap_flag` | `isle` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **AMI Baseline (`k = 3`)** | `0,185` | `0,170` | `0,070` | `0,065` | `0,052` | `0,044` | `0,026` | `0,010` | `0,005` |

---

## 6. Kesimpulan Peran Baseline terhadap Model Final

1. **Unggul pada tahap awal (`k = 3`):** Baseline K-Means (`0,155`) mengungguli kandidat M1 (`GMM full = 0,080`, `Ward = 0,092`, `DBSCAN` tidak terdefinisi) maupun GMM terkendala M2 (`tied = 0,099`, `diag = 0,108`, `spherical = 0,107`) pada `k = 3`, serta tidak didominasi artefak pelaporan (`AMI gap_flag = 0,010`, `flag_imputasi = 0,026`).
2. **Alasan tidak dipilih sebagai Model Final (M6–M7):** Meskipun profil tiga segmennya deskriptif dan klaster tambahannya lulus saringan deskriptif M5, Baseline `k = 3` memiliki pemisahan internal lebih lemah (`sil11 = 0,155` vs Model Final `0,202`; uji `0,160` vs `0,218`), `sil < 0` lebih dari dua kali lipat (`10,52%` vs `3,97%`), sangat bergantung pada fitur `other` (`ARI = 0,294`), dan **gagal uji ketahanan wilayah LORO (`0,288 < 0,80`)** ketika Lombardia ditahan. Karena itu, Baseline dipertahankan sebagai pembanding pendukung di seluruh evaluasi hingga Milestone 7.
