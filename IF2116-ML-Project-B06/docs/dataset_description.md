# Dataset Description

Dokumen ini mendokumentasikan secara menyeluruh identitas, kamus variabel, hasil audit kualitas data, karakteristik statistik fitur aktif, serta seluruh modifikasi data yang diterapkan pada **Proyek Pembelajaran Mesin B06** (*Klasterisasi Kotamadya di Italia Berdasarkan Profil Pengelolaan Limbah dan Struktur Biaya Menggunakan Pendekatan Unsupervised Learning*) dari Milestone 1 hingga Milestone 7.

---

## 1. Identitas Dataset & Integritas Berkas

| Informasi | Keterangan |
|---|---|
| Nama dataset | Municipal waste management cost and fee schemes (Versi 1) |
| Kontributor | Giacomo Di Foggia (2022) |
| Sumber | [Bicocca Open Archive Research Data](https://board.unimib.it/datasets/w5f9kg7743/1) |
| DOI | [10.17632/w5f9kg7743.1](https://doi.org/10.17632/w5f9kg7743.1) |
| Lisensi | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (Creative Commons Attribution 4.0 International) |
| Unit observasi | Kotamadya (*municipality* / *comuni*) di Italia (kunci unik: kode `istat`) |
| Ukuran data mentah | 4.341 baris × 39 kolom (1 ID, 3 atribut identitas wilayah, 35 fitur) |
| Ukuran data bersih | **4.313 kotamadya** (3.450 data latih [80%] dan 863 data uji hold-out [20%]) |
| Jenis data | Tabular numerik (integer/rasio/interval) dan kategorikal (nominal/ordinal), lintas-seksi (*cross-sectional*) satu periode |
| Variabel target | Tidak ada (*unsupervised learning / clustering* tanpa *ground truth*) |
| Berkas utama | `data/raw/public_data_waste_fee.csv`, `read_me.txt` (label asli penyedia), dan `data/processed/run_ML.zip` (split & 5-fold CV beku) |
| SHA-256 `public_data_waste_fee.csv` | `544b67fbd369d90615bb5ab1185dd081fbd6ab17f9c118cb1c313b6d77d83554` |
| SHA-256 `run_ML.zip` | `2ceecb134398c11604136f37efd496f3a00ebf0e080ed24db38cfd3c7b609bca` |

Lisensi **CC BY 4.0** mengizinkan pembagian, penyalinan, dan modifikasi dengan mencantumkan atribusi sumber, tautan lisensi, serta keterangan perubahan. Seluruh perubahan dan pembersihan yang dilakukan dalam proyek ini didokumentasikan pada Bagian 5 dan 6.

---

## 2. Kamus Data Lengkap (39 Kolom Mentah)

Secara struktural, 39 kolom pada berkas mentah `public_data_waste_fee.csv` terbagi ke dalam lima dimensi domain.

### 2.1 Identitas Administratif dan Geografis (10 Kolom)

| Kolom | Tipe | Keterangan | Rentang / Kategori & Nilai Kosong (N = 4.341) | Peran di Proyek |
|---|---|---|---|---|
| `region` | String | Wilayah administratif (*region*) | 20 kategori; terbanyak `Lombardia` (1.230; 28,3%), tersedikit `Valle_d'Aosta` (1); ejaan `piemonte` huruf kecil (114) | Profiling & dasar `region_impute` |
| `province` | String | Provinsi | 102 kategori; terbanyak `Bergamo` (218); 62 provinsi memiliki < 1% data | Kelompok imputasi tingkat 1 & profiling |
| `name` | String | Nama kotamadya (*municipality*) | 4.335 terisi (4.333 unik; `Castro` & `Peglio` muncul 2× di provinsi berbeda); 6 kosong | Label identifikasi kasus |
| `istat` | Integer | Kode nasional kotamadya | 4.341 nilai unik (1.272 – 111.107); 0 kosong | Indeks unik baris (ID) |
| `area` | Float | Luas wilayah (km²) | 0,12 – 1.287,39 km²; 6 kosong | Profiling (dikeluarkan dari jarak) |
| `alt` | Integer | Ketinggian di atas permukaan laut (m) | 1 – 1.816 m; 6 kosong | Dikeluarkan |
| `isle` | Integer | Indikator wilayah pulau (dummy) | Biner: 0 = bukan pulau (4.313), 1 = pulau (22); 6 kosong | Profiling & AMI eksternal |
| `sea` | Integer | Indikator wilayah pesisir (dummy) | Biner: 0 = bukan pesisir (3.605), 1 = pesisir (730); 6 kosong | Profiling & AMI eksternal |
| `geo` | Float | Makro-wilayah geografis | 1 = Selatan (1.178), 2 = Tengah (516), 3 = Utara (2.359), `1,5` (3 baris tidak sah); 285 kosong | Profiling, analisis segmen, & AMI |
| `roads` | Float | Panjang jalan dalam kotamadya (km) | 1 – 14.970 km (1 anomali ekstrem); 443 kosong (10,2%) | Profiling (tidak diimputasi) |

### 2.2 Demografi dan Sosial-Ekonomi (7 Kolom)

| Kolom | Tipe | Keterangan | Rentang / Kategori & Nilai Kosong (N = 4.341) | Peran di Proyek |
|---|---|---|---|---|
| `pop` | Integer | Jumlah penduduk (jiwa) | 34 – 2.617.175 jiwa (median 3.535; mean 10.204); 0 kosong | Pembentuk `msw_pc` & `size_class`; profiling |
| `pden` | Float | Kepadatan penduduk (jiwa/km²) | 2,48 – 12.122,83 jiwa/km²; 6 kosong | Dikeluarkan (turunan `pop / area`) |
| `urb` | Integer | Indeks urbanisasi (skala 1–3) | 1 (225), 2 (1.761), 3 (2.349); 6 kosong. **Arah terbalik** terhadap `read_me.txt` | Dibalik menjadi `urb_rev = 4 − urb` |
| `proads` | Float | Penduduk per km jalan (skala log) | −3,37 – 8,98; 443 kosong (10,2%) | Profiling (tidak diimputasi) |
| `gdp` | Float | Label penyedia: *"Municipal revenues EUR (p) - log"* (sama dengan `finance`) | 6,04 – 10,54; 386 kosong (8,9%) | Profiling (tidak diimputasi) |
| `finance` | Float | Pendapatan kotamadya per kapita (skala log) | 6,22 – 10,85; 386 kosong (8,9%); identik `1,03 × gdp` (`r = 1,000`) | Dikeluarkan (redundan) |
| `wage` | Float | Pendapatan kena pajak per kapita (skala log) | 7,87 – 10,48; 285 kosong (6,6%) | Profiling (tidak diimputasi) |

### 2.3 Volume dan Sistem Pengelolaan Sampah (7 Kolom)

| Kolom | Tipe | Keterangan | Rentang / Kategori & Nilai Kosong (N = 4.341) | Peran di Proyek |
|---|---|---|---|---|
| `msw` | Integer | Total timbulan sampah padat kota (kg) | 19.972 – 1.691.887.319 kg (median 1.524.449; mean 5.311.340); 0 kosong | Pembentuk `msw_pc` & `gap_flag`; dikeluarkan dari jarak |
| `msw_so` | Float | Sampah padat kota terpilah (kg) | 0,27 – 765.130.099 kg (2 nilai diduga satuan ton); 0 kosong | Pembentuk `gap_flag`; dikeluarkan dari jarak |
| `msw_un` | Integer | Sampah padat kota tidak terpilah (kg) | 6.185 – 926.757.220 kg; 0 kosong | Pembentuk `gap_flag`; dikeluarkan dari jarak |
| `wden` | Float | Kepadatan sampah per km² | 892,18 – 4.978.556,50; 6 kosong (korelasi `0,975` dengan `pden`) | Dikeluarkan (redundan) |
| `sor` | Float | Persentase sampah terpilah (*sorted waste rate*, %) | 0,25 – 97,48% (median 70,84%; mean 66,24%); 0 kosong | **Fitur clustering aktif** |
| `s_wteregio` | Float | Porsi sampah ke *waste-to-energy* (%, angka tingkat region) | 0,00 – 65,12%; 285 kosong | Profiling (konstan per wilayah) |
| `s_landfill` | Float | Porsi sampah ke TPA/*landfill* (%, angka tingkat region) | 3,60 – 92,53%; 285 kosong | Profiling (konstan per wilayah) |

### 2.4 Komposisi Sampah Terpilah (9 Kolom)

| Kolom | Tipe | Keterangan | Rentang & Nilai Kosong (N = 4.341) | Peran di Proyek |
|---|---|---|---|---|
| `organic` | Float | Persentase fraksi organik (%) | 0,01 – 61,64%; 512 kosong (11,8%) | **Fitur clustering aktif** |
| `paper` | Float | Persentase fraksi kertas & karton (%) | 0,00 – 45,29%; 25 kosong (0,6%) | **Fitur clustering aktif** |
| `glass` | Float | Persentase fraksi kaca (%) | 0,00 – 39,84%; 33 kosong (0,8%) | **Fitur clustering aktif** |
| `plastic` | Float | Persentase fraksi plastik (%) | 0,00 – 31,60%; 39 kosong (0,9%) | **Fitur clustering aktif** |
| `metal` | Float | Persentase fraksi logam (%) | 0,00 – 20,67%; 246 kosong (5,7%) | **Fitur clustering aktif** |
| `other` | Float | Persentase fraksi terpilah lainnya (%) | 0,03 – 37,16%; 136 kosong (3,1%) | **Fitur clustering aktif** |
| `wood` | Float | Persentase fraksi kayu (%) | 0,00 – 25,12%; 1.095 kosong (25,2%) | Dikeluarkan (missing > 23%, terpola) |
| `texile` | Float | Persentase fraksi tekstil (%) *(ejaan asli dataset)* | 0,00 – 10,58%; 1.013 kosong (23,3%) | Dikeluarkan (missing > 23%) |
| `raee` | Float | Persentase limbah elektronik / WEEE (%) | 0,00 – 17,95%; 314 kosong (7,2%) | Dikeluarkan (porsi kecil ~1,2% vs 7,2% missing) |

> **Catatan basis persentase:** Pada baris dengan komposisi lengkap, jumlah sembilan fraksi umumnya mendekati nilai `sor` (hampir tidak pernah melebihi `sor`, maksimum selisih `0,0045` poin). Hal ini mengindikasikan persentase fraksi dihitung terhadap total sampah, bukan terhadap total sampah terpilah saja, meskipun `read_me.txt` tidak menyebutkan basis persentasenya secara eksplisit.

### 2.5 Biaya dan Kebijakan Tarif (6 Kolom)

| Kolom | Tipe | Keterangan | Rentang / Kategori & Nilai Kosong (N = 4.341) | Peran di Proyek |
|---|---|---|---|---|
| `tc` | Float | Total biaya pengelolaan sampah per kapita (EUR) | 25,69 – 977,42 EUR (median 136,62; mean 154,24); 0 kosong | **Fitur clustering aktif** |
| `cres` | Float | Biaya sampah residual (tidak terpilah) per kapita (EUR) | 4,27 – 670,32 EUR; 52 kosong (1,2%) | **Fitur clustering aktif** |
| `csor` | Float | Biaya sampah terpilah per kapita (EUR) | 3,39 – 582,16 EUR; 67 kosong (1,5%) | **Fitur clustering aktif** |
| `fee` | String | Skema tarif/retribusi sampah | `STANDARD` (3.784; 87,2%), `PAYT` (557; 12,8%); 0 kosong | Dikeluarkan (identik dengan `d_fee`) |
| `d_fee` | Integer | Dummy penerapan tarif *Pay-As-You-Throw* (PAYT) | 0 = `STANDARD` (3.784), 1 = `PAYT` (557); 0 kosong | Profiling, analisis segmen, & AMI |
| `sample` | Integer | Dummy region yang memiliki kotamadya PAYT | 0 = tanpa PAYT (1.967), 1 = ada PAYT (2.374); konstan per region | Dikeluarkan (atribut tingkat region) |

---

## 3. Audit Kualitas Data & Temuan EDA (Milestone 1)

Pemeriksaan menyeluruh terhadap 4.341 baris dan 39 kolom memastikan **tidak ada baris duplikat penuh**, kode `istat` unik di semua baris, tidak ada persentase di luar rentang 0–100, serta tidak ada nilai nol/negatif pada kolom yang seharusnya positif. Dua nama kembar (`Castro` dan `Peglio`) berada di provinsi berbeda sehingga bukan duplikat.

### 3.1 Lima Kelompok Masalah Kualitas Data

1. **Nilai hilang (*missing values*) banyak dan berpola:** Sebanyak 27 dari 39 kolom memiliki nilai kosong dan hanya 2.017 baris (46,5%) yang lengkap. Kekosongan terkonsentrasi secara geografis, misalnya `wood` kosong pada 97% kota di Molise dan 72% di Campania, `roads`/`gdp`/`finance` kosong pada 60% kota di Sardegna, serta delapan kolom sosial-ekonomi (`geo`, `roads`, `proads`, `gdp`, `finance`, `wage`, `s_wteregio`, `s_landfill`) kosong serentak pada 285 baris (6,6%). Enam baris tanpa `name` kehilangan atribut profil, tetapi memiliki 11 fitur clustering yang lengkap.
2. **Ketidakkonsistenan antar-kolom sampah:**
   - `msw` melebihi `msw_so + msw_un` (toleransi 1 kg) pada **1.039 baris (23,9%)** dengan selisih median 2,2% dan maksimum 26,8%, bervariasi tajam per region (0,6% di Abruzzo hingga 99,5% di Friuli-Venezia Giulia), mengarah pada perbedaan praktik pelaporan regional.
   - Pada **481 dari 2.210 baris berkomposisi lengkap (21,8%)**, `sor` melampaui jumlah sembilan fraksi komposisi lebih dari 5 poin (terutama Sardegna, Campania, Puglia). Selain itu, **339 dari 3.829 nilai `organic` terisi (8,9%)** berada di bawah 2% (terkonsentrasi di Puglia 54,9% dan Toscana 28,1%), sehingga pemilahan organik rendah belum dapat dibedakan dari pencatatan yang tidak lengkap.
3. **Nilai tidak wajar (kesalahan pencatatan):**
   - `msw_so` bernilai `0,27 kg` (Micigliano) dan `0,50 kg` (San Pietro in Amantea), sekitar 1.000× lebih kecil dari konsistensi `sor × msw` (diduga salah satuan ton).
   - `roads` bernilai `14.970 km` untuk kota berpenduduk 558 jiwa (Montenero Val Cocchiara; 680 km/km² dibanding median nasional 2,47).
   - `tc` jauh lebih kecil daripada `cres + csor` pada dua baris ekstrem: Portofino (`−823,5 EUR`) dan Rivisondoli (`−651,0 EUR`), sementara 48 baris lain berselisih pembulatan kecil (≥ `−1`).
   - Nilai ekstrem yang masuk akal (misalnya `msw_pc` 2.971 kg/jiwa di kota wisata Limone sul Garda atau `tc` 977 EUR di Foppolo) dipertahankan sebagai variasi nyata dan diredam lewat `log1p` serta winsorizing.
4. **Kolom kembar dan redundan:** `finance = 1,03 × gdp` pada seluruh 3.955 baris terisi (`r = 1,000`); `fee` identik dengan `d_fee`; `pden` dan `wden` berkorelasi `0,975`.
5. **Konflik dokumentasi dan pengodean:** Kode `urb` berlawanan dengan `read_me.txt` (median `pop` turun dari 32.576 pada `urb = 1` ke 7.603 pada `urb = 2` dan 1.903 pada `urb = 3`, sehingga kode 3 paling pedesaan); tiga baris memiliki kode tidak sah `geo = 1,5` (Terre Roveresche, San Marcello Piteglio, Abetone Cutigliano); `piemonte` ditulis huruf kecil pada 114 baris; dan `Valle_d'Aosta` hanya memiliki 1 baris (dengan `organic` kosong).

### 3.2 Ringkasan Temuan EDA Utama

| Temuan EDA | Bukti Kuantitatif (N = 4.341 Mentah) | Implikasi ke Pemodelan |
|---|---|---|
| Distribusi miring ekstrem & skala berbeda | Skewness: `msw_un` 37,88; `msw` 36,76; `msw_so` 33,26; `pop` 32,99; `roads` 32,96. Mean `msw` 5,31 juta kg vs `tc` 154,24 EUR dan `sor` 66,24%. | Volume diubah ke per kapita (`msw_pc`), diikuti `log1p`, winsorizing `P1–P99`, dan z-score. |
| Redundansi ukuran kota | Korelasi Spearman `pop`, `msw`, `msw_so`, `msw_un` = **0,83–0,98** (`msw–pop = 0,97`). Setelah dibagi penduduk, korelasi `msw_pc–pop` turun menjadi **0,28**. | Kolom volume absolut dan ukuran kota dikeluarkan dari fitur jarak dan diganti `msw_pc`. |
| Ketimpangan wilayah & konsentrasi PAYT | `Lombardia` = 28,3% data (1.230 baris). `PAYT` = 12,8% (557 kota), dan **93%** kota PAYT yang ber-`geo` (512/549) berada di Italia Utara (`geo = 3`; Selatan hanya 4 kota). | Split & 5-fold CV wajib *stratified* menurut `region_impute`; `d_fee` tidak menjadi fitur jarak dan asosiasinya tidak dibaca kausal. |
| Struktur data cenderung kontinu | PCA eksploratif 11 fitur (3.441 baris lengkap): 3 PC hanya memuat **54,9%** (z-score) dan **56,8%** (rank) varians tanpa gumpalan terpisah; statistik Hopkins **0,900** (z-score) vs **0,600** (rank) tidak konklusif. | Klasterisasi diperlakukan sebagai segmentasi operasional yang wajib diuji stabilitas (ARI, LORO) dan konsistensi hold-out. |

---

## 4. Karakteristik Statistik 11 Fitur Clustering Aktif (Data Latih, N = 3.450)

Hasil audit fitur pada Milestone 3 (murni pada data latih pasca-pembersihan, `N = 3.450`) menunjukkan sebaran, nilai hilang, efektivitas transformasi `log1p` + winsorizing, varians Min-Max `[0, 1]`, serta multikolinearitas (VIF) seluruh 11 fitur aktif:

| Fitur | Blok Domain | Missing n (%) | Median (IQR) Asli | Skew Asli → PP | Var Min-Max | VIF |
|---|---|---:|---:|---:|---:|---:|
| `tc` | Biaya | 0 (0,00%) | 136,94 (70,32) EUR | 3,17 → 0,46 | 0,0368 | 2,53 |
| `cres` | Biaya | 39 (1,13%) | 41,52 (38,14) EUR | 2,97 → 0,25 | 0,0449 | 2,38 |
| `csor` | Biaya | 49 (1,42%) | 48,79 (34,84) EUR | 2,12 → −0,79 | 0,0387 | 1,49 |
| `msw_pc` | Volume/Kinerja | 0 (0,00%) | 435,94 (157,21) kg | 3,08 → 0,09 | 0,0363 | 1,71 |
| `sor` | Volume/Kinerja | 0 (0,00%) | 70,97 (20,51) % | −1,08 → −1,03 | 0,0539 | 3,67 |
| `organic` | Komposisi | 388 (11,25%) | 24,61 (19,77) % | −0,22 → −0,25 | 0,0696 | 1,56 |
| `paper` | Komposisi | 14 (0,41%) | 10,92 (4,39) % | 0,94 → 0,25 | 0,0328 | 1,52 |
| `glass` | Komposisi | 21 (0,61%) | 9,15 (4,15) % | 0,86 → 0,60 | 0,0332 | 1,31 |
| `plastic` | Komposisi | 25 (0,72%) | 5,76 (3,36) % | 1,81 → 0,98 | 0,0320 | 1,45 |
| `metal` | Komposisi | 176 (5,10%) | 1,49 (1,49) % | 2,25 → −0,02 | 0,0486 | 1,32 |
| `other` | Komposisi | 80 (2,32%) | 6,95 (7,20) % | 0,83 → 0,66 | 0,0534 | 1,51 |

- **Korelasi menengah–kuat antarfitur (skala z-score latih):** `tc–cres` (`+0,599`), `cres–sor` (`−0,545`), `sor–paper` (`+0,495`), dan `sor–organic` (`+0,484`). Hanya `sor` yang sedikit melewati VIF 3,0 (`3,67`), tanpa kolinearitas ekstrem.
- **Proporsi imputasi `organic`:** 388 baris (11,25%) pada data latih dan 103 baris (11,94%) pada data uji (total 491 dari 4.313 baris bersih, 11,38%), dipantau melalui bendera `flag_imputasi`.

---

## 5. Ringkasan Pembersihan, Fitur Turunan, dan Pembagian Data Anti-Leakage

Untuk mencegah kebocoran data (*data leakage*), pengolahan dipisahkan menjadi aturan deterministik per baris sebelum split (Tahap A–C) dan statistik antar-baris sesudah split yang selalu di-*fit* hanya pada data latih atau 4 fold latih (Tahap D–E):

1. **Tahap A (Perbaikan per baris):** Menjadikan `istat` sebagai indeks; mengonversi `isle`, `sea`, `urb` ke tipe integer nullable (`Int64`); menyeragamkan `piemonte` → `Piemonte`; membuat `region_impute` (menggabungkan 1 baris `Valle_d'Aosta` ke `Piemonte`) dan `urb_rev = 4 − urb` (3 = paling urban); mengubah 3 baris `geo = 1,5` → `2` (sesuai provinsi Pesaro e Urbino & Pistoia di Italia Tengah); mengalikan `msw_so × 1.000` pada San Pietro in Amantea; serta mengosongkan `roads` & `proads` pada Montenero Val Cocchiara.
2. **Tahap B (Penghapusan baris tidak valid):** Menghapus **2 baris** dengan `tc − (cres + csor) < −1` (Portofino, Rivisondoli) dan **26 baris** dengan ≥ 3 dari 6 fraksi komposisi utama kosong (termasuk Micigliano). Tersisa tepat **4.313 kotamadya bersih** (6 baris tanpa profil tetap dipertahankan karena 11 fitur aktifnya lengkap).
3. **Tahap C (Fitur turunan per baris sebelum split):** Membentuk `msw_pc = msw / pop` (satu-satunya turunan yang masuk fitur clustering), `gap_flag` (`1` jika `msw − msw_so − msw_un > 1 kg`, muncul pada 1.026/4.313 baris atau 23,8%), `size_class` (`kecil` < 5.000, `sedang` 5.000–20.000, `besar` ≥ 20.000 jiwa), dan `flag_imputasi` (`1` jika `organic` asli kosong). Fitur `csor_share = csor / (cres + csor)` dihitung setelah imputasi khusus untuk profiling satuan asli.
4. **Pembagian data beku (Hold-Out 80:20 & 5-Fold CV):** Data 4.313 baris dibagi secara *stratified* menurut `region_impute` (`SEED = 42`, selisih proporsi region terbesar hanya `0,0006`) menjadi **3.450 kotamadya latih** (dibagi lagi menjadi 5 fold beku @ 690 baris validasi dan 2.760 baris latih) dan **863 kotamadya uji** (terdiri atas 542 kota kecil, 248 sedang, 73 besar; 125 PAYT, 738 STANDARD; 103 baris `flag_imputasi = 1`; dan 57 baris tanpa nilai `geo`). Data uji tidak pernah dipakai untuk memilih fitur, model, maupun hyperparameter pada Milestone 1–6.
5. **Tahap D (Imputasi median bertingkat — *fit* pada latih saja):** Mengisi nilai kosong dengan urutan median `province` (jika ≥ 5 observasi terisi) → median `region_impute` → median nasional, tanpa menebak `organic` dari selisih `sor`.
6. **Tahap E (Transformasi & penskalaan — *fit* pada latih saja):** `log1p` pada 5 fitur miring kanan (`tc`, `cres`, `csor`, `msw_pc`, `metal`), winsorizing batas `P1–P99` pada seluruh 11 fitur, lalu standardisasi z-score. Diagnostik kebocoran M1 mengonfirmasi keselarasan distribusi (selisih mean fit latih vs seluruh data maks `0,013` SD; rasio SD `0,992–1,006`).

---

## 6. Evolusi Representasi Fitur Lintas Milestone (M3–M6) & Batasan Data

- **Eksperimen Feature Engineering (M3 — Experiment B, 15 fitur):** Empat fitur rekayasa domain (`csor_share`, `cost_per_kg`, `overhead_ratio`, `dry_recyclable_share`) diuji di samping 11 fitur asli, namun memicu multikolinearitas ekstrem (VIF `csor_share = 65,25`, `dry_recyclable_share = 43,70`, `cost_per_kg = 25,74`) dan gagal meningkatkan Silhouette (H4 ditolak).
- **Eksperimen Feature Selection & Representasi Lanjutan (M3–M4):** Seleksi unsupervised anti-leakage memilih 7 fitur (`tc`, `msw_pc`, `sor`, `organic`, `paper`, `glass`, `other`; VIF maks `2,50`), lalu direduksi menjadi PCA Ortogonal 5D (90,7% varians; VIF `1,00`), selain uji `L2-Normalized` dan `NMF 4D` (terbukti bias reduksi dimensi).
- **Keputusan Akhir Representasi (M6–M7):** Pada Grid Search Milestone 6 (240 konfigurasi × 5 fold pada ruang acuan bersama 11 fitur), seluruh representasi 7 fitur dan PCA gagal saringan ketahanan wilayah *Leave-One-Region-Out* (`LORO < 0,80`) serta menghilangkan variabel biaya `cres` dan `csor`. Oleh karena itu, **11 fitur clustering aktif penuh** ditetapkan sebagai representasi resmi Model Final (`K-Means 11D k = 2`), yang selanjutnya terbukti **konsisten** pada evaluasi tunggal 863 kotamadya data uji (`Silhouette = 0,218`, `3/3` kriteria lulus).
- **Batasan Data yang Wajib Diperhatikan:** (1) tidak ada *ground truth* sehingga metrik bersifat internal/eksploratif; (2) data bersifat *cross-sectional* satu periode dari Italia sehingga perlu kalibrasi ulang untuk tahun atau negara lain; (3) sensitivitas 11,2%–11,9% imputasi `organic` dan ambiguitas 8,9% nilai `organic < 2%`; serta (4) inkonsistensi pelaporan `msw` dan komposisi dipertahankan apa adanya tanpa koreksi buatan.
