# Candidate Models Experiments — Milestone 1 & Milestone 2 (EXP-04 s.d. EXP-18)

**Project ID:** B06 — Pola Pengelolaan Sampah Rumah Tangga  
**Cakupan:** Eksplorasi kandidat model awal (Milestone 1: `GMM full`, `Agglomerative Ward`, `DBSCAN`, serta sapuan `k = 2–8`) dan model kandidat tambahan (Milestone 2: `GMM` kovarians terkendala `tied`/`diag`/`spherical` dan `HDBSCAN`) pada **11 fitur aktif**, split hold-out 80:20 (`3.450` latih / `863` uji beku), dan 5-fold CV beku (`SEED = 42`).  
**Notebook Terkait:** `notebooks/05_candidate_models.ipynb` (asal: `ML_final_UTS.ipynb` Bagian 6–7 & `ML_final_M2_rev_run.ipynb` Bagian 8–12).  
**Catatan:** Eksperimen kandidat lanjutan berbasis representasi 7D/PCA/L2/NMF (`Bisecting K-Means`, `BIRCH`, `Bayesian GMM diag`) pada Milestone 4 (`EXP-27`–`EXP-34`) didokumentasikan di `experiments/feature_experiments/`.

---

## 1. Daftar Kandidat Model & Konfigurasi (11 Fitur Aktif)

| Peran | Model | Konfigurasi Utama | Penugasan Titik Validasi | Ruang Pencarian |
|---|---|---|---|---|
| **Baseline (Beku)** | `K-Means` | `k = 3`, `init='k-means++'`, `n_init=10`, `max_iter=300`, `tol=1e-4`, `algorithm='lloyd'`, `seed=42` | Centroid terdekat (`predict`) | Tetap (sapuan `k = 2–8` diuji sebagai pembanding) |
| **Kandidat 1 (M1)** | `GMM (full)` | `covariance_type='full'`, `n_init=10`, `max_iter=100`, `tol=1e-3`, `reg_covar=1e-6`, `init_params='kmeans'`, `seed=42` (`233` param pada `k=3`) | Posterior tertinggi (`predict`) | `k = 2–8` |
| **Kandidat 2 (M1)** | `Agglomerative (Ward)` | `linkage='ward'`, jarak `euclidean` (deterministik) | Titik latih terdekat (`1-NN`) | `k = 2–8` |
| **Kandidat 3 (M1)** | `DBSCAN` | Acuan: `min_samples=22` (`2 × 11`), `eps=2,737` (lutut kurva *k-distance* data latih penuh; `2,80–2,86` per fold) | Titik inti terdekat jika `≤ eps`, selain itu noise (`-1`) | Grid 16 konfig.: `min_samples ∈ {5, 11, 22, 44}` × `eps ∈ {P20, P40, P60, P80}` |
| **Kandidat 4a–c (M2)** | `GMM (tied, diag, spherical)` | Sama seperti GMM M1 kecuali `covariance_type` (`tied`: `101` param; `diag`: `68` param; `spherical`: `38` param pada `k=3`) | Posterior tertinggi (`predict`) + uji ketahanan `1-NN` | 3 tipe × `k = 2–8` = **21 konfigurasi** (`105` pelatihan CV) |
| **Kandidat 5 (M2)** | `HDBSCAN` | `sklearn.cluster.HDBSCAN` (`scikit-learn 1.6.1`), `metric='euclidean'`, `cluster_selection_epsilon=0.0`, `allow_single_cluster=False`. Acuan T1: `min_cluster_size=140`, `min_samples=22`, `eom` | Titik latih terdekat (`1-NN`, termasuk label noise `-1`) | Grid 18 konfig.: `min_cluster_size ∈ {70, 140, 280}` × `min_samples ∈ {11, 22, 44}` × `{eom, leaf}` (`90` pelatihan CV) |

---

## 2. Log Eksperimen (`EXP-04` sampai `EXP-18`)

| ID | Tahap | Eksperimen | Hasil Utama Aktual |
|---|---|---|---|
| **EXP-04** | M1 | Kandidat 1: `GMM full (k = 3)` | Sil. CV `0,080 ± 0,007`; `% sil < 0` = `40,1 ± 2,5%`; DB `2,768 ± 0,102` |
| **EXP-05** | M1 | Kandidat 2: `Ward (k = 3)` | Sil. CV `0,092 ± 0,013`; `% sil < 0` = `32,4 ± 10,1%`; DB `2,581 ± 0,199` |
| **EXP-06** | M1 | Kandidat 3: `DBSCAN` (acuan) | `1` klaster (`3.388` baris = `98,2%`) + `62` noise (`1,8%`) pada train (`1,7%` CV); metrik tidak terdefinisi |
| **EXP-07** | M1 | Sapuan `k = 2–8` (`K-Means`, `GMM full`, `Ward`) | Aturan tetap memilih `k = 2` pada ketiganya (`K-Means 0,202`; `Ward 0,178`; `GMM 0,121`); `Ward` `k ≥ 6` gagal ukuran `< 5%` |
| **EXP-08** | M1 | Grid `DBSCAN` (16 konfigurasi) | `0` dari `16` memenuhi syarat (`4` konfig. punya `≥ 2` klaster/fold, namun klaster terkecil `0,2–1,2%` & noise `27–73%`) |
| **EXP-09** | M1 | Konfigurasi terpilih M1 vs baseline, `1-NN`, & ARI | Hanya `K-Means k = 2` konsisten unggul (`+0,046`, 5/5 fold; ARI sub `0,975`); `Ward k = 2` tidak stabil (ARI sub `0,382`) |
| **EXP-10** | M2 | Gerbang reproduksi M1 | `221/221` pemeriksaan lulus (`71` identik presisi mesin, `150` sama pada pembulatan `≤ 0,0005`, `0` berbeda); `GMM full k=3` konvergen 5/5 fold |
| **EXP-11** | M2 | Implementasi & uji antarmuka kandidat M2 | `GMMTerkendala` & `HDBSCANKandidat` lulus; `GMMTerkendala(full)` identik dengan `GMMKandidat` M1 pada `k = 3` dan `k = 2` |
| **EXP-12** | M2 | Kandidat 4 pada `k = 3` (`tied`, `diag`, `spherical`) | Sil. CV: `tied 0,099`, `diag 0,108`, `spherical 0,107` (semua di bawah baseline `0,155`); H1 pada `k = 3`: **dikuatkan sebagian** |
| **EXP-13** | M2 | Sapuan `k = 2–8` GMM terkendala (21 konfig., 105 fit) | Seluruh `21/21` konvergen; Sil. CV tertinggi pada `k = 2` untuk ketiganya (`tied` `k ≥ 5` gagal `< 5%`); H2: **dikuatkan** |
| **EXP-14** | M2 | Kandidat 5: `HDBSCAN` (acuan + 18 konfig.) & ulang `DBSCAN` | Seluruh `18/18` konfigurasi `HDBSCAN` menghasilkan `0` klaster & `100%` noise; `DBSCAN` diulang `0/16` layak (noise `2,2%–72,8%`) |
| **EXP-15** | M2 | Pemilihan konfigurasi lewat aturan pra-tetap | `k = 2` untuk `tied`, `diag`, dan `spherical`; `HDBSCAN` tanpa konfigurasi layak; H3: **ditolak** |
| **EXP-16** | M2 | Perbandingan terpilih, klaim vs `KM2`, & tabel `k = 2, 3, 4` | Terhadap `K-Means k = 2`: `tied` tidak lebih baik; `diag` & `spherical` berstatus kompromi (hanya syarat stabilitas d terpenuhi) |
| **EXP-17** | M2 | Stabilitas (20 seed & 20 subsampel 80%) & AMI | ARI subsampel: `tied 0,635`, `diag 0,901`, `spherical 0,971`; AMI `gap_flag ≤ 0,010`, `flag_imputasi ≤ 0,069` |
| **EXP-18** | M2 | Analisis kota perbatasan, profil median, & gradien PC1 | Median posterior maks `≥ 0,996` pada semua GMM `k = 2`; AUC PC1 = `0,903–0,968` untuk 3 varian terkendala (`KM2 = 0,999`) |

---

## 3. Hasil Perbandingan Utama

### 3.1 Perbandingan pada Pengaturan Dasar `k = 3` (5-Fold CV Validasi, Tabel 5.2 M2)

| Model | Silhouette ↑ | % sil < 0 ↓ | Davies-Bouldin ↓ | Rasio B/W ↑ | Log-Lik. Validasi / n ↑ | Jumlah Klaster; % Noise |
|---|---:|---:|---:|---:|---:|---|
| **Baseline: K-Means (k = 3)** | **0,155 ± 0,008** | **10,5 ± 1,3** | **2,101 ± 0,063** | **0,371 ± 0,018** | − | 3; 0,0% |
| Kandidat 1: GMM `full` (k = 3) | 0,080 ± 0,007 | 40,1 ± 2,5 | 2,768 ± 0,102 | 0,222 ± 0,013 | **-12,880** | 3; 0,0% |
| Kandidat 2: Ward (k = 3) | 0,092 ± 0,013 | 32,4 ± 10,0* | 2,581 ± 0,199 | 0,247 ± 0,018 | − | 3; 0,0% |
| Kandidat 3: DBSCAN (acuan) | tidak terdefinisi | tidak terdefinisi | tidak terdefinisi | tidak terdefinisi | − | 1; 1,7% |
| Kandidat 4a: GMM `tied` (k = 3) | 0,099 ± 0,010 | 17,8 ± 2,1 | 2,186 ± 0,049 | 0,244 ± 0,008 | -13,545 | 3; 0,0% |
| Kandidat 4b: GMM `diag` (k = 3) | 0,108 ± 0,008 | 39,8 ± 1,4 | 2,488 ± 0,090 | 0,307 ± 0,010 | -14,259 | 3; 0,0% |
| Kandidat 4c: GMM `spherical` (k = 3) | 0,107 ± 0,016 | 42,4 ± 6,1 | 2,390 ± 0,083 | 0,305 ± 0,018 | -14,598 | 3; 0,0% |
| Kandidat 5: HDBSCAN (acuan) | tidak terdefinisi | tidak terdefinisi | tidak terdefinisi | tidak terdefinisi | − | 0; 100,0% |

*\*Nilai asli simpangan baku `10,0499` dibulatkan `10,1` di Laporan UTS dan `10,0` di Laporan M2. ARI antar-partisi pada `k = 3` (M1): `K-Means–GMM = 0,307`, `K-Means–Ward = 0,318`, `GMM–Ward = 0,306`.*

### 3.2 Konfigurasi Terpilih (`k = 2`) vs Baseline, Uji Ketahanan `1-NN`, & Stabilitas (Tabel 5.6 & 5.9 M2)

| Konfigurasi | Silhouette CV ↑ | % sil < 0 ↓ | Davies-Bouldin ↓ | Δ Sil vs Baseline (fold +) | Sil `1-NN` (Δ vs Base) | ARI Seed (min) | ARI Sub 80% (min) | AMI `geo` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline: K-Means (`k = 3`) | 0,155 ± 0,008 | 10,5 ± 1,3 | 2,101 ± 0,063 | − | 0,142 ± 0,008 | 0,987 (0,957) | 0,934 (0,861) | 0,185 |
| **K-Means (`k = 2`)** | **0,202 ± 0,007** | **4,1 ± 1,4** | 1,891 ± 0,044 | **+0,046 (5/5 +)** | **0,193 (+0,050)** | 0,988 (0,974) | **0,975 (0,925)** | 0,047 |
| GMM `full` (`k = 2`) | 0,121 ± 0,008 | 28,3 ± 0,6 | 2,656 ± 0,053 | -0,035 (0/5 +) | 0,128 (-0,014) | 1,000 (0,999) | 0,951 (0,747) | 0,051 |
| Ward (`k = 2`) | 0,178 ± 0,031 | 13,0 ± 3,4 | **1,848 ± 0,348** | +0,023 (4/5 +) | 0,178 (+0,036) | deterministik | 0,382 (0,055) | 0,022 |
| Kandidat 4a: GMM `tied` (`k = 2`) | 0,144 ± 0,068 | 15,1 ± 7,7 | 2,259 ± 0,500 | -0,011 (2/5 +) | 0,145 (+0,003) | 0,994 (0,990) | 0,635 (-0,080) | 0,014 |
| **Kandidat 4b: GMM `diag` (`k = 2`)** | **0,183 ± 0,022** | 15,2 ± 8,5 | 2,099 ± 0,113 | +0,027 (4/5 +) | 0,177 (+0,035) | 0,996 (0,986) | 0,901 (0,628) | 0,069 |
| Kandidat 4c: GMM `spherical` (`k = 2`) | 0,138 ± 0,044 | 30,6 ± 12,6 | 2,186 ± 0,161 | -0,017 (1/5 +) | 0,141 (-0,001) | 1,000 (1,000) | 0,971 (0,939) | 0,175 |
| Kandidat 5: HDBSCAN (acuan) | tidak terdefinisi | tidak terdefinisi | tidak terdefinisi | − | − | deterministik | 1,000 (100% noise)* | − |

*\*ARI HDBSCAN bernilai `1,000` semata karena seluruh titik berlabel noise pada semua subsampel, sehingga tidak bermakna sebagai stabilitas.*

### 3.3 Pemeriksaan Tambahan & Perbandingan Deskriptif `k = 4` (M2)

- **Evaluasi klaim terhadap `K-Means k = 2` (aturan 4 syarat M2):** Tidak ada kandidat M2 yang memenuhi seluruh 4 syarat — `GMM tied` (`ΔSil = -0,058`, `ARI sub = 0,635`) tidak lebih baik; `GMM diag` (`ΔSil = -0,019`, `0/5 fold +`) dan `GMM spherical` (`ΔSil = -0,063`, `1/5 fold +`) hanya memenuhi syarat stabilitas (d).
- **Kepadatan vs geometri & kota perbatasan:** Median probabilitas posterior maksimum seluruh GMM `k = 2` sangat tinggi (`0,996–1,000`), padahal `8,6%–35,7%` kota latih bersilhouette negatif (Spearman posterior vs silhouette: `tied 0,631`, `diag 0,482`, `spherical 0,108`, `full -0,217`).
- **Pemeriksaan gradien PC1 (`k = 2`):** `AUC PC1 ≥ 0,90` pada 4 dari 6 model (`K-Means 0,999`, `GMM diag 0,968`, `GMM tied 0,951`, `GMM spherical 0,903`; sedangkan `Ward 0,884`, `GMM full 0,843`), dengan PC1 memuat `28,0%` varians data latih (`sor +0,48`, `cres -0,44`, `tc -0,35`, `organic +0,31`).
- **Observasi deskriptif `k = 4` (Tabel 5.12 M2):** `K-Means k = 4` (`Sil 0,152 ± 0,009`, `DB 1,934`, `ARI sub 0,962`, `AMI geo 0,178`); `GMM tied k = 4` jauh lebih stabil (`ARI sub 0,918`) dibanding `k = 2` (`0,635`) dan `k = 3` (`0,379`); `GMM spherical k = 4` (`Sil 0,125 ± 0,011`, `ARI sub 0,954`). Observasi ini menjadi dasar dimasukkannya `k = 4` ke Grid Search Milestone 6.

---

## 4. Verdik Hipotesis Milestone 2 & Keputusan Keberlanjutan

| ID | Verdik | Ringkasan Bukti Aktual |
|---|---|---|
| **H1** | **Dikuatkan sebagian** | Pada `k = 3`, hanya `GMM tied` yang menurunkan `% sil < 0` di 5/5 fold (`17,8%` vs `40,1%` full); `diag` (`39,8%`, 2/5) dan `spherical` (`42,4%`, 1/5) tidak konsisten. |
| **H2** | **Dikuatkan** | Log-likelihood validasi konsisten `full > tied > diag > spherical` pada `k = 2`, `3`, dan `4` (`k = 3`: `-12,880 > -13,545 > -14,259 > -14,598`). |
| **H3** | **Ditolak** | `0/18` konfigurasi `HDBSCAN` memenuhi syarat kelayakan (`0` klaster dan `100%` noise pada seluruh grid). |

**Keputusan Keberlanjutan ke Tahap Berikutnya:**
- **Dilanjutkan ke M3, M5, dan Tuning M6:** `K-Means` (acuan terkuat & stabil) dan `GMM` (keluarga probabilistik, dengan `GMM diag k = 2` sebagai kandidat tambahan terbaik M2 untuk M3 & M5, lalu seluruh 4 tipe kovarians di-tuning pada Grid Search M6).
- **Tidak dilanjutkan:** `Agglomerative Ward` (tidak stabil terhadap subsampel, `ARI = 0,382`), `DBSCAN` (`0/16` layak), dan `HDBSCAN` (`0/18` layak pada grid uji).
