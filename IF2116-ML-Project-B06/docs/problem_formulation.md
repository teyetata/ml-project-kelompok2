# Problem Formulation

**Project ID:** B06 — Pola Pengelolaan Sampah Rumah Tangga  
**Judul:** Klasterisasi Kotamadya di Italia Berdasarkan Profil Pengelolaan Limbah dan Struktur Biaya Menggunakan Pendekatan Unsupervised Learning  
**Kelompok:** Kelompok 2 (Kelas IF-B Pagi) — Alvin (`231113040`), Wilmer Tanton (`231112849`), Teresia Hana Agatha Siburian (`231112494`)  
**Cakupan:** End-to-End Classical Machine Learning (Milestone 1 sampai Milestone 7 & Final Presentation)

---

## 1. Latar Belakang dan Masalah yang Diselesaikan

Pemerintah daerah menghadapi dilema ganda dalam pengelolaan sampah rumah tangga: meningkatkan rasio pemilahan sampah (*sorted waste rate*) untuk mendukung ekonomi sirkular sekaligus menjaga efisiensi fiskal biaya layanan per kapita. Proyek ini bertujuan mengelompokkan kotamadya (*comuni*) di Italia yang memiliki pola serupa dalam timbulan sampah, tingkat pemilahan, komposisi fraksi material, dan struktur biayanya menggunakan dataset publik *Municipal waste management cost and fee schemes* (Di Foggia, 2022; CC BY 4.0) yang **tidak memiliki label kelompok (*ground truth*)**.

Data mentah (**4.341 baris × 39 kolom**) belum siap dimasukkan langsung ke algoritma klasterisasi berbasis jarak karena menyimpan enam permasalahan struktural utama:

1. **Distribusi sangat miring dan disparitas ukuran kota yang ekstrem.** Jumlah penduduk berkisar dari 34 hingga 2.617.175 jiwa (median 3.535; *skewness* `pop` = **32,99**), sedangkan total timbulan sampah (`msw`) mencapai 19.972 hingga 1.691.887.319 kg (median 1.524.449; *skewness* = **36,76**; `roads` = **32,96**).
2. **Skala fitur berbeda jauh.** Volume sampah berada dalam skala jutaan kilogram (mean `msw` = 5,31 juta kg), biaya per kapita berada pada puluhan hingga ratusan EUR (mean `tc` = 154,24 EUR), sedangkan tingkat pemilahan (`sor` mean = 66,24%) dan komposisi fraksi berbentuk persentase (0–100%).
3. **Redundansi konsep ukuran kota.** Variabel `pop`, `msw`, `msw_so`, dan `msw_un` saling berkorelasi sangat tinggi (Spearman **0,83–0,98**; `msw–pop` = **0,97**), sehingga bobot ukuran kota akan berlipat ganda dalam perhitungan jarak bila dibiarkan.
4. **Nilai hilang (*missing values*) banyak dan berpola geografis.** Sebanyak 27 dari 39 kolom memiliki nilai kosong (hanya 2.017 baris atau **46,5%** yang lengkap), dengan kekosongan terbesar pada `wood` (**25,2%**, termasuk 97% kosong di Molise dan 72% di Campania), `texile` (**23,3%**), `organic` (**11,8%** pada data mentah; 11,25% pada data latih bersih), serta 285 baris (6,6%) kosong serentak pada delapan kolom sosial-ekonomi/geografis.
5. **Ketidakkonsistenan pelaporan dan anomali satuan.** Pada **1.039 baris (23,9% data mentah)**, total sampah `msw` melebihi `msw_so + msw_un` (toleransi 1 kg) secara terpola antar-region; pada **481 dari 2.210 baris lengkap (21,8%)**, `sor` melebihi jumlah sembilan fraksi komposisi > 5 poin; **8,9%** nilai `organic` terisi berada di bawah 2% (terkonsentrasi di Puglia 54,9% dan Toscana 28,1%); serta ditemukan salah satuan `msw_so` (2 kota), `roads` (1 kota), dan 2 baris dengan `tc < cres + csor − 1` (Portofino dan Rivisondoli).
6. **Ketimpangan wilayah dan konsentrasi kebijakan tarif.** Region Lombardia mencakup **28,3%** populasi (1.230 baris) sementara Valle d'Aosta hanya 1 baris. Skema tarif *Pay-As-You-Throw* (PAYT) hanya berlaku pada **12,8%** kotamadya (557 kota), dan **93%** kota PAYT yang memiliki kode `geo` (512/549) berada di Italia Utara (`geo = 3`; Italia Selatan hanya 4 kota).

Tanpa penanganan yang ketat, hasil klasterisasi akan bias mencerminkan ukuran kota, skala fitur terbesar, dominasi wilayah tertentu, atau perbedaan praktik pelaporan, alih-alih profil pengelolaan limbah dan struktur biaya yang sebenarnya.

---

## 2. Alasan Masalah Ini Penting

- **Keadilan perbandingan antar-wilayah:** Membandingkan volume sampah kota metropolitan berpenduduk jutaan jiwa secara langsung dengan desa kecil tidak adil. Menetralkan ukuran kota menjadi timbulan per kapita (`msw_pc = msw / pop`) menurunkan korelasi Spearman terhadap populasi dari **0,97** menjadi **0,28**, sehingga kinerja antarkotamadya dapat dibandingkan secara setara.
- **Dukungan penapisan awal (*screening*) kebijakan:** Pengelompokan berbasis profil biaya (`tc`, `cres`, `csor`), pemilahan (`sor`), dan komposisi material membantu pemangku kepentingan daerah mengenali kotamadya dengan beban biaya residu tinggi dan pemilahan rendah sebagai bahan kajian awal.
- **Kejujuran interpretasi non-kausal:** Karena data bersifat lintas-seksi (*cross-sectional*) tanpa *ground truth* dan PAYT terkonsentrasi di Italia Utara, profil segmen bersifat **deskriptif-asosiatif**—tidak dengan sendirinya membuktikan efisiensi absolut ataupun hubungan sebab-akibat kebijakan.

---

## 3. Tujuan Proyek

1. **Membangun pipeline pembersihan dan preprocessing anti-leakage** untuk menghilangkan anomali pencatatan (4.341 → **4.313 kotamadya bersih**), menetralkan bias ukuran kota dan ekor ekstrem (`msw_pc`, imputasi median bertingkat, `log1p`, winsorizing `P1–P99`, z-score), serta menjamin nol kebocoran data pada pembagian hold-out 80:20 dan 5-fold CV beku.
2. **Mengeksplorasi dan membandingkan algoritma, representasi fitur, dan hyperparameter secara adil** pada satu ruang evaluasi bersama (ruang 11 fitur `sil11`) beserta saringan ketahanan lintas wilayah (*Leave-One-Region-Out* / LORO) dan subsampel.
3. **Mengevaluasi model final satu kali pada *hold-out test set* (`n = 863`)** secara konsisten, dilengkapi interpretasi profil satuan asli, peringkat fitur pembeda, pemeriksaan eksternal (AMI), analisis kasus meragukan (*error analysis*), dan pengujian *robustness* multi-dimensi.
4. **Menjamin reproduksibilitas penuh** melalui penguncian seed (`SEED = 42`), versi dependency terkunci, modul produksi, pemaketan model `.joblib`, dan *Model Card* ber-checksum SHA-256.

---

## 4. Pertanyaan Penelitian / Proyek (P1–P4)

| Kode | Pertanyaan Penelitian / Proyek | Bukti Empiris & Tahap Pengujian |
|---|---|---|
| **P1** | Bagaimana merancang pipeline pembersihan dan preprocessing anti-leakage agar klasterisasi tidak bias terhadap ukuran kota, nilai ekstrem, dan ketimpangan wilayah? | Pembersihan Tahap A–C (M1), korelasi `msw_pc–pop` (0,28), stratifikasi `region_impute`, diagnostik kebocoran M1, serta *fit* ulang `Praproses` di 5-fold CV. |
| **P2** | Kombinasi algoritma clustering, representasi fitur, dan jumlah klaster apa yang memberi keseimbangan terbaik antara keterpisahan geometris, stabilitas lintas wilayah, dan kesederhanaan model? | Eksplorasi 8 algoritma (M1–M4), eksperimen fitur Exp A–D & representasi PCA/L2/NMF (M3–M4), diagnosis 4 finalis (M5), Grid Search 240 kombinasi & saringan LORO 19 region (M6). |
| **P3** | Apakah model final mampu menggeneralisasi secara konsisten pada 863 kotamadya *hold-out test set*, dan profil biaya serta pemilahan apa yang membedakan antar-klaster? | Evaluasi tunggal hold-out M7 (3 kriteria konsistensi pra-tetap), peringkat selisih centroid z-score, profil median satuan asli latih vs uji, proyeksi PCA 2D, dan AMI 9 variabel eksternal. |
| **P4** | Di segmen mana penempatan model paling meragukan, seberapa tahan model terhadap gangguan data, dan keterbatasan apa yang membatasi kesimpulan kebijakan? | Analisis 43 kota uji `sil < 0` & margin jarak, kualitas 31 segmen uji (`n ≥ 20`), 9 dimensi uji *robustness* (M5–M7), serta sintesis keterbatasan proyek. |

---

## 5. Pendekatan Machine Learning dan Keluaran yang Ditargetkan

### 5.1 Pendekatan Classical Machine Learning (Unsupervised Clustering)

Proyek ini menerapkan **unsupervised learning (clustering)** klasik karena tidak tersedia variabel target berlabel, sekaligus mengutamakan transparansi (*explainability*) melalui centroid, profil satuan asli, dan batas keputusan yang mudah diaudit pemangku kebijakan. Sepanjang Milestone 1–6, dieksplorasi **8 algoritma** dari empat keluarga:

- **Partisional:** K-Means (Baseline beku `k = 3`, kandidat & Model Final `k = 2`), Bisecting K-Means.
- **Probabilistik:** Gaussian Mixture Model (`covariance_type`: `full`, `tied`, `diag`, `spherical`), Bayesian GMM (`diag`).
- **Hierarkis / Inkremental:** Agglomerative Clustering (`ward`), BIRCH.
- **Berbasis Kepadatan:** DBSCAN, HDBSCAN.

### 5.2 Fitur Clustering Aktif vs Variabel Penjelas Eksternal

Meskipun Milestone 3–4 turut menguji 4 fitur rekayasa tambahan (15D), seleksi 7D/8D, serta proyeksi PCA 5D, L2-Normalized, dan NMF 4D, pengujian sistematis Milestone 6 membuktikan bahwa hanya **11 fitur penuh** yang mempertahankan seluruh struktur biaya (`tc`, `cres`, `csor`) sekaligus lolos saringan ketahanan wilayah (`LORO ≥ 0,80`).

| Kelompok | Daftar Variabel | Peran dalam Pemodelan |
|---|---|---|
| **Biaya per kapita (3 fitur aktif)** | `tc`, `cres`, `csor` (EUR/kapita) | Membentuk jarak klaster (`Praproses`: imputasi bertingkat → `log1p` → Winsor `P1–P99` → z-score). |
| **Volume & kinerja (2 fitur aktif)** | `msw_pc` (kg/kapita), `sor` (%) | Membentuk jarak klaster (`msw_pc` lewat `log1p` → W → z; `sor` lewat imputasi → W → z). |
| **Komposisi sampah (6 fitur aktif)** | `organic`, `paper`, `glass`, `plastic`, `metal`, `other` (%) | Membentuk jarak klaster (imputasi → W → z; khusus `metal` lewat `log1p`). |
| **Variabel penjelas eksternal (9 kolom)** | `geo`, `region_impute`, `d_fee` (PAYT), `urb_rev`, `size_class`, `sea`, `isle`, `gap_flag`, `flag_imputasi` | **Tidak ikut jarak klaster dan bukan *ground truth***. Dipakai untuk stratifikasi, profiling, analisis segmen uji, dan audit artefak (AMI). |
| **Rasio profiling turunan (1 kolom)** | `csor_share = csor / (cres + csor)` | Dihitung pasca-imputasi khusus untuk interpretasi struktur biaya satuan asli (menghindari multikolinearitas saat pelatihan). |

---

## 6. Kerangka Kriteria Evaluasi & Keberhasilan

Karena ketiadaan *ground truth*, metrik klasifikasi berlabel (Accuracy, Precision, Recall, F1, ROC-AUC) tidak digunakan. Keberhasilan proyek diukur secara multi-peran:

| Peran Evaluasi | Metrik / Kriteria Operasional | Target / Aturan Keputusan |
|---|---|---|
| **Pemilih bersama (M6)** | Silhouette ruang acuan 11 fitur (`sil11`, 5-fold CV) | Membandingkan semua kandidat/representasi secara adil tanpa inflasi dimensi; selisih `< 0,02` dianggap seri. |
| **Saringan kestabilan (M6)** | Ukuran klaster terkecil, konvergensi, `ARI subsampel 80%` (20×), dan `ARI LORO` (19 region) | Wajib lulus keempatnya: klaster terkecil `≥ 5,0%`, konvergen penuh, `ARI subsampel ≥ 0,80`, dan `ARI LORO sisa min ≥ 0,80`. |
| **Metrik pelengkap & interpretasi** | `DB11`, `% sil < 0`, Rasio B/W (pada `k` sama), SSE/sampel, BIC/LL (GMM), parameter bebas, waktu latih, profil median asli, dan `AMI` eksternal | Mendukung analisis *trade-off* kompleksitas, keterbacaan domain, dan audit artefak (`AMI gap_flag` & `flag_imputasi` rendah). |
| **Konsistensi hold-out (M7)** | Evaluasi tunggal pada **863 kotamadya uji** (pra-tetap sebelum data uji dibuka) | Status **KONSISTEN** bila 3/3 lulus: `\|Sil uji − Sil CV\| ≤ 0,02`, `Δproporsi klaster maks ≤ 5,0` poin persen, dan `klaster terkecil uji ≥ 5,0%` (batas tafsir segmen `n ≥ 20`). |

---

## 7. Batasan Proyek dan Ruang Lingkup

1. **Eliminasi dan pelestarian keterbatasan data:** Fitur `wood` (25,2% NA), `texile` (23,3% NA), dan `raee` (7,2% NA) dikeluarkan sejak Milestone 1. Ketidakkonsistenan `msw` vs `msw_so + msw_un` serta `sor` vs total komposisi dipertahankan apa adanya tanpa koreksi angka buatan dan dipantau melalui `gap_flag`.
2. **Struktur klaster lemah (kontinum):** Sejak EDA Milestone 1 hingga evaluasi akhir Milestone 7, data cenderung membentuk awan kontinu (`Silhouette` Model Final `0,202` di CV dan `0,218` di uji, di bawah acuan struktur lemah `0,25`, dan pada M5 hanya `+0,041` di atas maksimum 20 acuan Gaussian tanpa klaster `0,161`). Partisi `k = 2` karenanya dibaca sebagai **segmentasi eksploratif**, bukan dua kelompok alami yang terpisah tegas.
3. **Ketiadaan *ground truth* dan batas kausalitas:** Evaluasi bertumpu pada geometri internal dan stabilitas partisi; seluruh keterkaitan dengan tarif PAYT, geografi, maupun ukuran kota merupakan asosiasi deskriptif lintas-seksi, bukan bukti sebab-akibat kebijakan.
4. **Sensitivitas imputasi dan pencatatan `organic`:** Sebanyak 11,25% nilai `organic` latih dan 11,94% nilai uji berasal dari imputasi (laju `sil < 0` pada data uji lebih dari 2× lipat: 9,71% vs 4,34%; `ARI` tanpa imputasi `0,844` di bawah ambang historis M3 `0,85`), sedangkan 8,9% nilai `organic < 2%` belum dapat dibedakan antara pemilahan rendah dan pencatatan tidak lengkap.
5. **Kompromi granularitas dan cakupan temporal/geografis:** Memilih `k = 2` (Model Final `K-Means 11D k = 2`, lolos 3/3 kriteria hold-out dan 19/19 region LORO) mengorbankan rincian sub-segmen dibanding `k = 3` (yang gagal LORO `0,288`). Selain itu, seluruh 43 kota uji bersilhouette negatif (4,98%) menumpuk di Klaster 1, dan data berasal dari satu periode di Italia sehingga parameter preprocessing dan centroid perlu dikalibrasi ulang jika diterapkan pada periode atau negara lain.
