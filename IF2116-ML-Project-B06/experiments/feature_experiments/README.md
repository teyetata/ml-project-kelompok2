# Feature & Representation Experiments — Milestone 3 & Milestone 4 (EXP-19 s.d. EXP-34)

**Project ID:** B06 — Pola Pengelolaan Sampah Rumah Tangga  
**Cakupan:**
- **Milestone 3 (`EXP-19`–`EXP-26`):** Feature Analysis pada 11 fitur original (`VIF`, korelasi, `PCA Energy`, *Unsupervised Permutation Feature Importance* 30×, ablasi LOFO & blok fitur, uji sensitivitas imputasi `organic`), Feature Engineering 4 fitur domain (`11 → 15`), Feature Selection unsupervised anti-leakage (`Exp C = 7 fitur`, `Exp D = 8 fitur`), dan komparasi `Experiment A–D` pada 3 model kandidat (`K-Means k = 3`, `K-Means k = 2`, `GMM diag k = 2`).
- **Milestone 4 (`EXP-27`–`EXP-34`):** Diagnosis model terbaik M3 & pola kota perbatasan OOF (`sil < 0`), eksplorasi 3 representasi domain baru anti-leakage (`PCA Ortogonal 5D`, `L2-Normalized / Cosine`, `NMF 4D`) serta 3 model clustering lanjutan (`Bisecting K-Means`, `BIRCH`, `Bayesian GMM diag`) dalam skema `Experiment A, B1, B2, dan C` (20 konfigurasi pada `k = 2` dan `k = 3`).

**Notebook Terkait:** `notebooks/06_advanced_experiments.ipynb` (asal: `ML_final_M2_M3_revisi.ipynb` Bagian 13–18 & `ML_final_M2_M3_M4.ipynb` Bagian 19–24).  
**Protokol Tetap:** Data latih `N = 3.450`, data uji `863` baris tetap dibekukan, 5-fold CV stratified beku (`690` baris/fold), `SEED = 42`, dan seluruh preprocessing, rekayasa fitur, seleksi fitur, serta proyeksi representasi selalu di-*fit* hanya pada 4 fold latih (anti-leakage).

---

## Bagian I — Milestone 3: Feature Analysis, Engineering, & Selection (`EXP-19`–`EXP-26`)

### 1.1 Ringkasan Feature Analysis pada 11 Fitur Original (`EXP-20`, Data Latih `N = 3.450`)

- **Distribusi & Multikolinearitas:** Seluruh 11 fitur memiliki varians Min-Max `[0, 1]` jauh di atas ambang `0,01` (rentang `0,0320` pada `plastic` hingga `0,0696` pada `organic`). Hanya satu fitur yang melewati ambang perhatian `VIF = 3,0`, yaitu `sor` (`VIF = 3,67`), diikuti `tc` (`2,53`) dan `cres` (`2,38`). Pasangan berkorelasi `|r Pearson| ≥ 0,45` (z-score latih): `tc–cres` (`+0,599`), `cres–sor` (`-0,545`), `sor–paper` (`+0,495`), dan `sor–organic` (`+0,484`).
- **Unsupervised Permutation Feature Importance (`n_repeats = 30`, 5-fold CV):** Rata-rata penurunan Silhouette (`ΔSil`) dan pergeseran partisi (`1 − ARI`) lintas 3 model menempatkan **`sor`** (`ΔSil 0,0468`; `1-ARI 0,3980`), **`cres`** (`0,0313`; `0,3267`), dan **`tc`** (`0,0183`; `0,2411`) pada tiga peringkat teratas, sedangkan tiga terbawah adalah **`paper`** (`0,0114`), **`plastic`** (`0,0109`), dan **`csor`** (`0,0056`; `1-ARI 0,0815`).
- **Ablasi LOFO & Blok Fitur (5-fold CV):** Membuang `csor` menaikkan Silhouette terbesar pada `KM3` (`+0,0187` → `0,1741`; `ARI 0,862`) dan kedua terbesar pada `KM2` (`+0,0115` → `0,2134`; `ARI 0,987`). Membuang `sor` paling merusak `KM2` (`-0,0267`; `ARI 0,723`), sedangkan membuang `other` menggeser partisi `KM3` secara tajam (`ARI 0,294`). Menghapus seluruh 6 fitur komposisi (sisa 5 fitur) melonjakkan Silhouette (`KM3 0,2754`; `KM2 0,2866`) namun mengubah identitas partisi (`ARI KM3 = 0,286`; `KM2 = 0,620`).
- **Uji Sensitivitas Imputasi `organic` (tanpa 388 baris imputasi = `11,25%`, `N = 3.062`):** Kesepakatan partisi (ARI) terhadap model penuh adalah `K-Means k = 3`: **`0,923`** (Sil train `0,159`), `K-Means k = 2`: **`0,843`** (Sil train `0,197`, tipis `0,007` di bawah ambang H6 `0,85`), dan `GMM diag k = 2`: **`0,923`** (Sil train `0,189`).

### 1.2 Feature Engineering (`EXP-21`, 11 → 15 Fitur) & Feature Selection (`EXP-22`)

Empat fitur rekayasa domain dibentuk di dalam `PraprosesSampahM3(mode_fe=True)` (di-*fit* pada 4 fold latih):

| Fitur Rekayasa (Exp B) | Rumus Matematis | `log1p`? | Median Asli (Min – Maks) | Skew Asli → PP | VIF (15 Fitur) | Status di Exp D |
|---|---|---|---:|---:|---:|---|
| `csor_share` | `csor / (cres + csor)` | Tidak | `0,551` (`0,024–0,965`) | `-0,57 → -0,58` | **65,25** | Dibuang Tahap 2 (`\|r\|=0,746` dgn `csor`) |
| `cost_per_kg` | `tc / max(msw_pc, 1e-6)` | Ya | `0,320` (`0,055–1,985`) | `1,95 → 0,81` | **25,74** | Dipertahankan (skor `0,532`, #3) |
| `overhead_ratio` | `clip((tc - (cres + csor)) / tc, 0, 1)` | Tidak | `0,285` (`0,000–0,835`) | `0,32 → 0,29` | `5,15` | Dipertahankan (skor `0,500`, #5; `107` baris = 0) |
| `dry_recyclable_share` | `paper + glass + plastic + metal` | Tidak | `28,408` (`0,000–69,658`) | `0,05 → -0,06` | **43,70** | Dibuang Tahap 2 (`\|r\|=0,659` dgn `paper`) |

**Mekanisme `SelektorFiturUnsupervised` (Anti-Leakage, 3 Tahap):**
1. *Variance Threshold* skala Min-Max `[0, 1]` (`threshold = 0,01`) — seluruh fitur lolos.
2. *Correlation Pruning* iteratif (`|r| ≥ 0,55` pada Exp C; `|r| ≥ 0,60` pada Exp D), membuang fitur dengan rata-rata `|r|` lebih tinggi.
3. *Unsupervised Relevance Ranking* (`50%` PCA loading energy `≥ 70%` varians + `50%` internal K-Means `k = 2` permutation `ΔSil`, `n_repeats = 10`; `top_k = 7` untuk Exp C dan `top_k = 8` untuk Exp D).

- **Exp C (7 fitur dari 11 — 100% identik di 5/5 fold):** `tc`, `msw_pc`, `sor`, `organic`, `paper`, `glass`, `other` (dibuang: `cres` Tahap 2; `csor`, `metal`, `plastic` Tahap 3). VIF maks turun `3,67 → 2,50`.
- **Exp D (8 fitur dari 15 — data latih penuh):** `csor`, `msw_pc`, `sor`, `paper`, `metal`, `other`, `cost_per_kg`, `overhead_ratio` (6 fitur stabil 5/5 fold; `metal`/`other` 4/5 fold; `cres`/`organic` 1/5 fold). VIF maks turun `65,25 → 2,08`.

### 1.3 Hasil Perbandingan Experiment A–D (`EXP-23`–`EXP-25`, 5-Fold CV Validasi)

| Model | Kondisi (`d`) | Params | Silhouette CV ↑ | ΔSil vs A (fold+) | % sil < 0 ↓ | Davies-Bouldin ↓ | Sil `1-NN` ↑ | ARI Sub (min) | ARI vs A | Keputusan M3 (4 Syarat) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| K-Means (`k=3`) | Exp A (11) | 33 | 0,155 ± 0,008 | − | 10,52% | 2,101 ± 0,063 | 0,142 | 0,934 (0,861) | 1,000 | Acuan M1–M2 |
| K-Means (`k=3`) | Exp B (15) | 45 | 0,160 ± 0,009 | +0,005 (4/5) | 10,75% | 2,112 ± 0,057 | 0,149 | 0,936 (0,884) | 0,650 | Tidak mengungguli A |
| **K-Means (`k=3`)** | **Exp C (7)** | **21** | **0,194 ± 0,009** | **+0,039 (5/5)** | **5,07%** | **1,683 ± 0,054** | **0,182** | **0,980 (0,928)** | 0,621 | **Meningkat konsisten (4/4)** |
| **K-Means (`k=3`)** | **Exp D (8)** | **24** | **0,187 ± 0,010** | **+0,032 (5/5)** | **5,33%** | **1,840 ± 0,073** | **0,176** | **0,931 (0,860)** | 0,500 | **Meningkat konsisten (4/4)** |
| K-Means (`k=2`) | Exp A (11) | 22 | 0,202 ± 0,007 | − | 4,06% | 1,891 ± 0,044 | 0,193 | 0,975 (0,925) | 1,000 | Acuan M1–M2 |
| K-Means (`k=2`) | Exp B (15) | 30 | 0,201 ± 0,005 | -0,001 (1/5) | 4,64% | 1,912 ± 0,032 | 0,193 | 0,973 (0,929) | 0,740 | Tidak mengungguli A |
| **K-Means (`k=2`)** | **Exp C (7)** | **14** | **0,230 ± 0,008** | **+0,029 (5/5)** | **3,39%** | **1,713 ± 0,043** | **0,224** | **0,971 (0,934)** | 0,705 | **Meningkat konsisten (4/4; Best M3)** |
| K-Means (`k=2`) | Exp D (8) | 16 | 0,207 ± 0,015 | +0,005 (3/5) | 7,30% | 1,873 ± 0,080 | 0,199 | 0,986 (0,964) | 0,244 | Lebih ringkas & naik tipis |
| GMM `diag` (`k=2`) | Exp A (11) | 45 | 0,183 ± 0,022 | − | 15,16% | 2,099 ± 0,113 | 0,177 | 0,901 (0,628) | 1,000 | Acuan M2 |
| GMM `diag` (`k=2`) | Exp B (15) | 61 | 0,159 ± 0,026 | -0,024 (0/5) | 24,15% | 2,245 ± 0,101 | 0,158 | 0,890 (0,559) | 0,553 | Tidak mengungguli A |
| GMM `diag` (`k=2`) | Exp C (7) | 29 | 0,187 ± 0,024 | +0,005 (2/5) | 20,15% | 2,105 ± 0,140 | 0,186 | 0,961 (0,914) | 0,563 | Lebih ringkas & naik tipis |
| GMM `diag` (`k=2`) | Exp D (8) | 33 | 0,163 ± 0,027 | -0,019 (1/5) | 24,20% | 2,067 ± 0,122 | 0,163 | 0,923 (0,796) | 0,409 | Setara performa*, lebih sederhana |

*\*Catatan M3: AMI `gap_flag ≤ 0,010` dan `flag_imputasi ≤ 0,032` di seluruh 12 konfigurasi. Silhouette pada Exp C/D diukur di ruang 7D/8D masing-masing sehingga tidak langsung sebanding dengan ruang 11D. Verdik Hipotesis M3: **H4 = DITOLAK**, **H5 = DIKUATKAN**, **H6 = DIKUATKAN SEBAGIAN**.*

---

## Bagian II — Milestone 4: Domain Representation & Advanced Models (`EXP-27`–`EXP-34`)

### 2.1 Diagnosis Model M3 (`EXP-28`), 3 Representasi Baru, & 3 Model Lanjutan (`EXP-29`)

- **Diagnosis M3 (`EXP-28`):** Pada `K-Means k = 2 @ 7D`, terdapat `117` kota perbatasan OOF (`3,39%`; `KM3 = 175` kota atau `5,07%`; irisan `28` kota). Kontras fitur terbesar pada kota perbatasan KM2 adalah `tc` (`Δz = +0,428`, median `159,87` vs `135,96` EUR), dengan proporsi tertinggi di Italia Selatan (`4,61%`) & Tengah (`4,38%`) dibanding Utara (`2,50%`).
- **Catatan Non-Teks:** Karena dataset bersifat tabular numerik murni tanpa korpus dokumen teks, pipeline NLP konvensional (BoW/TF-IDF/N-gram) tidak dipaksakan; prinsip representasi laten diadaptasi ke data tabular di atas 7 fitur Exp C:
  1. **`Rep B1: PCA Ortogonal (≥ 80% varians)`:** `svd_solver='full'`, konsisten menghasilkan **5 PC = 90,7% varians** (`PC1 31,5%`, `PC2 21,0%`, `PC3 13,8%`, `PC4 12,9%`, `PC5 11,5%`; `VIF = 1,00`).
  2. **`Rep B2: L2-Normalized (Cosine, 7D)`:** `Normalizer(norm='l2')` pada vektor z-score 7D per kotamadya.
  3. **`Rep B3: NMF Factors (4D)`:** `MinMaxScaler([0,1])` + `NMF(n_components=4, init='nndsvda', max_iter=1000)` (*reconstruction error* = `14,606`).
- **3 Model Clustering Lanjutan (`k = 2` & `k = 3`):** `Bisecting K-Means` (`biggest_inertia`, `n_init=10`), `BIRCH` (`branching_factor=50`, `threshold=0,20 × median_radius`, pengaman *auto-halve*), dan `Bayesian GMM diag` (`dirichlet_process prior=1,0`, `n_init=5`, `max_iter=300`, konvergen 5/5 fold).

### 2.2 Hasil Komparasi 20 Konfigurasi (`EXP-30`–`EXP-32`, 5-Fold CV Anti-Leakage + Ruang Acuan `Sil_ref_7D`)

| Grup | Model (`k`) | Representasi | Dim | Params | Sil CV Aktif ↑ | ΔSil (f+) | `Sil_ref_7D` ↑ | % sil < 0 ↓ | DB ↓ | ARI Sub (min) | ARI vs A | Keputusan M4 (4 Syarat) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Exp A | K-Means (`k=2`) | Selected 7D | 7 | 14 | 0,230 ± 0,008 | − | 0,230 ± 0,008 | 3,39% | 1,713 | 0,971 (0,934) | 1,000 | Acuan M3 (`k=2`) |
| Exp A | K-Means (`k=3`) | Selected 7D | 7 | 21 | 0,194 ± 0,009 | − | 0,194 ± 0,009 | 5,07% | 1,683 | 0,980 (0,928) | 1,000 | Acuan M3 (`k=3`) |
| **Exp B1** | **K-Means (`k=2`)** | **PCA 5D** | **5** | **10** | **0,250 ± 0,008** | **+0,019 (5/5)** | **0,231 ± 0,007** | **2,52%** | **1,586** | **0,965 (0,941)** | **0,986** | **Naik tipis (0,1,1,1; Finalis P12)** |
| **Exp B1** | **K-Means (`k=3`)** | **PCA 5D** | **5** | **15** | **0,216 ± 0,008** | **+0,022 (5/5)** | **0,194 ± 0,008** | **3,80%** | **1,557** | **0,976 (0,940)** | **0,985** | **Meningkat konsisten (1,1,1,1)** |
| Exp B1 | K-Means (`k=2`) | L2-Norm 7D | 7 | 14 | 0,216 ± 0,006 | -0,014 (0/5) | 0,207 ± 0,006 | 1,45% | 1,821 | 0,985 (0,959) | 0,633 | Hasil negatif valid (0,0,0,1) |
| Exp B1 | K-Means (`k=3`) | L2-Norm 7D | 7 | 21 | 0,210 ± 0,010 | +0,016 (5/5) | 0,180 ± 0,008 | 2,75% | 1,654 | 0,967 (0,941) | 0,646 | Setara di 7D & stabil (0,1,1,1) |
| Exp B1 | K-Means (`k=2`) | NMF 4D | 4 | 8 | 0,376 ± 0,078 | +0,146 (4/5) | **0,164 ± 0,041** | 0,96% | 1,064 | 0,990 (0,971) | 0,344 | Ditolak: distorsi 7D (`-0,067`) |
| Exp B1 | K-Means (`k=3`) | NMF 4D | 4 | 12 | 0,338 ± 0,013 | +0,144 (5/5) | **0,135 ± 0,015** | 3,39% | 1,050 | 0,941 (0,853) | 0,244 | Ditolak: distorsi 7D (`-0,060`) |
| Exp B2 | Bisect. KM (`k=2`) | Selected 7D | 7 | 14 | 0,230 ± 0,007 | +0,000 (1/5) | 0,230 ± 0,007 | 3,42% | 1,712 | 0,969 (0,931) | 0,994 | Setara stabil (0,0,1,1) |
| Exp B2 | Bisect. KM (`k=3`) | Selected 7D | 7 | 21 | 0,179 ± 0,004 | -0,016 (0/5) | 0,179 ± 0,004 | 10,23% | 1,710 | 0,960 (0,887) | 0,811 | Alternatif sebanding (0,0,0,1) |
| Exp B2 | BIRCH (`k=2`) | Selected 7D | 7 | 12.288 | 0,205 ± 0,024 | -0,026 (1/5) | 0,205 ± 0,024 | 10,64% | 1,828 | **0,448 (0,087)** | 0,331 | Gagal (tidak stabil; 0,0,0,0) |
| Exp B2 | BIRCH (`k=3`) | Selected 7D | 7 | 12.295 | 0,150 ± 0,013 | -0,044 (0/5) | 0,150 ± 0,013 | 14,55% | 1,975 | **0,335 (0,144)** | 0,326 | Gagal (tidak stabil; 0,0,0,0) |
| Exp B2 | Bayes GMM (`k=2`) | Selected 7D | 7 | 32 | 0,165 ± 0,007 | -0,066 (0/5) | 0,165 ± 0,007 | 26,64% | 2,142 | 0,961 (0,891) | 0,372 | Hasil negatif valid (0,0,0,1) |
| Exp B2 | Bayes GMM (`k=3`) | Selected 7D | 7 | 48 | 0,122 ± 0,013 | -0,072 (0/5) | 0,122 ± 0,013 | 39,16% | 2,170 | **0,786 (0,339)** | 0,250 | Gagal (0,0,0,0) |
| Exp C | Bisect. KM (`k=2`) | PCA 5D | 5 | 10 | 0,249 ± 0,008 | +0,019 (5/5) | 0,231 ± 0,008 | 2,61% | 1,588 | 0,967 (0,934) | 0,995 | Naik tipis (0,1,1,1) |
| Exp C | Bisect. KM (`k=3`) | PCA 5D | 5 | 15 | 0,200 ± 0,004 | +0,006 (4/5) | 0,178 ± 0,004 | 9,04% | 1,583 | 0,958 (0,898) | 0,815 | Alternatif sebanding (0,0,1,1) |
| Exp C | BIRCH (`k=2`) | PCA 5D | 5 | 6.516 | 0,244 ± 0,037 | +0,014 (4/5) | 0,229 ± 0,036 | 9,51% | 1,499 | **0,335 (0,179)** | 0,433 | Gagal (tidak stabil; 0,0,1,0) |
| Exp C | BIRCH (`k=3`) | PCA 5D | 5 | 6.521 | 0,147 ± 0,013 | -0,047 (0/5) | 0,134 ± 0,013 | 17,04% | 1,897 | **0,420 (0,135)** | 0,240 | Gagal (tidak stabil; 0,0,0,0) |
| Exp C | Bayes GMM (`k=2`) | PCA 5D | 5 | 24 | 0,080 ± 0,016 | -0,150 (0/5) | 0,066 ± 0,016 | 42,23% | 1,849 | 0,956 (0,916) | -0,000 | Hasil negatif valid (0,0,0,1) |
| Exp C | Bayes GMM (`k=3`) | PCA 5D | 5 | 36 | 0,037 ± 0,005 | -0,157 (0/5) | 0,023 ± 0,004 | 43,39% | 1,932 | 0,914 (0,357) | 0,082 | Hasil negatif valid (0,0,0,1) |

- **Audit artefak M4:** Seluruh 20 konfigurasi bebas artefak (`AMI gap_flag ≤ 0,041`; `AMI flag_imputasi ≤ 0,040`, seluruhnya `< 0,05`). Deviasi prosedur (`m4_deviasi.txt`): **tidak ada**.
- **Verdik Hipotesis M4:** **H7 = DIKUATKAN** (cakupan sempit: hanya `1/6` konfigurasi Exp B1, yaitu `KM k=3 @ PCA 5D` dengan `ΔSil = +0,022` tanpa kenaikan di 7D), **H8 = DIKUATKAN SEBAGIAN (naik tipis < 0,02)** (secara substantif praktis nol: `Bisecting KM k=2` `ΔSil = +0,00003`), **H9 = DIKUATKAN SEBAGIAN** (seluruh 6 bebas artefak, namun BIRCH gagal stabilitas).

---

## Bagian III — Tindak Lanjut pada Milestone 5 & 6 (Alasan Kembali ke 11 Fitur Penuh)

Meskipun `Exp C (7 fitur)` dan `PCA 5D` mencetak Silhouette ruang aktif lebih tinggi pada M3–M4 (`0,230` dan `0,250`), audit lintas-ruang pada **Milestone 5** dan Grid Search **Milestone 6** menunjukkan tiga temuan penentu:
1. **Bias ruang dimensi:** Ketika seluruh konfigurasi dinilai pada satu ruang acuan bersama **11 fitur (`sil11`)**, `K-Means 7D k = 2` dan `PCA 5D k = 2` turun ke **`0,191–0,192`**, lebih rendah daripada `K-Means 11D k = 2` (`0,202`).
2. **Ketercakupan struktur biaya:** Seleksi 7 fitur membuang `cres` dan `csor`, padahal struktur biaya merupakan inti rumusan masalah (`ARI` partisi 7D/PCA vs 11D hanya `0,704–0,706`).
3. **Kegagalan ketahanan wilayah (`LORO`):** Pada saringan M6 (`EXP-45`), seluruh **24 kelompok** berbasis 7 fitur dan PCA (`PCA 4, 5, 6`) gagal syarat `ARI LORO ≥ 0,80` (`K-Means 7D k = 2 = 0,644`; `PCA 5D k = 2 = 0,650`; `GMM PCA 5 k = 2 = 0,168`).

Oleh sebab itu, **11 fitur aktif penuh** ditetapkan sebagai representasi resmi Model Final (`K-Means 11D k = 2`, `ID 2`), sedangkan seluruh temuan negatif dan *trade-off* M3–M4 tetap dipertahankan sebagai bukti empiris valid.
