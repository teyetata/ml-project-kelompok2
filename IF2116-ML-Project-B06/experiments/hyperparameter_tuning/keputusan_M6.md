# Keputusan Milestone 6 (ditetapkan sebelum kode tuning)

Status: usulan, perlu disetujui kelompok. Setelah disetujui, aturan tidak diubah mengikuti hasil.

**Catatan kejujuran:** aturan ini disusun setelah hasil M1–M5 diketahui. Karena itu aturan cenderung sudah mengarah ke K-Means 11 fitur k=2, dan hal ini perlu ditulis di laporan.

## 1. Kandidat

| Peran | Keputusan | Alasan |
|---|---|---|
| Baseline | K-Means, 11 fitur, k=3, dibekukan | Acuan sejak M1 |
| Kandidat 1 | K-Means (di-tuning) | Paling konsisten sejauh ini |
| Kandidat 2 | GMM (di-tuning) | Keluarga algoritma berbeda |
| Tidak dilanjutkan | HDBSCAN, DBSCAN, Ward | HDBSCAN: lihat bagian 7. DBSCAN: 0 dari 16 konfigurasi layak. Ward: ARI subsampel 0,382 pada k=2 |
| Tidak dilanjutkan (M4) | Bisecting K-Means, BIRCH, Bayesian GMM | Bisecting K-Means setara K-Means (PCA 5D k=2: 0,249), BIRCH tidak stabil (ARI subsampel 0,34–0,45), Bayesian GMM kalah dari K-Means |

## 2. Search space

Metode: **Grid Search** dengan loop sendiri (ruangnya kecil, seluruhnya bisa dicoba, mudah direproduksi).

| Model | Hyperparameter | Nilai | Konfigurasi |
|---|---|---|---|
| Keduanya | representasi | 11 fitur, 7 fitur, PCA 4/5/6 dari 7 fitur terpilih | 5 |
| Keduanya | k | 2, 3, 4 | 3 |
| K-Means | init | k-means++, random | 2 |
| K-Means | n_init | 10, 30 | 2 |
| GMM | covariance_type | full, tied, diag, spherical | 4 |
| GMM | reg_covar | 1e-6, 1e-4, 1e-2 | 3 |

- K-Means: 60 konfigurasi. GMM: 180 konfigurasi (n_init=10).
- Total 240 konfigurasi × 5 fold = 1.200 pelatihan.
- Klarifikasi sebelum kode dijalankan: PCA dihitung dari 7 fitur, sama dengan M4 (PCA 5 = finalis F4). Akibatnya PCA, seperti 7 fitur, tidak memakai `cres` dan `csor`.
- k=4 disertakan karena Davies-Bouldin GMM dan siku SSE di M1 sempat menunjuk ke sana.

## 3. Experimental setup

- Split dan 5 fold beku dari M1, seed 42. Data uji (863 baris) tidak disentuh di M6.
- Imputasi, log1p, winsorizing, z-score, seleksi 7 fitur, dan PCA di-fit ulang pada fold latih.
- Titik validasi diberi label dengan `predict()`.
- Kelas `Praproses`, selektor fitur, dan PCA di-fit per data latih, sehingga berperan sebagai Pipeline.
- GMM yang tidak konvergen pada `max_iter=100` diulang dengan 500 (mengikuti M2). Skor sebelum dan sesudah dicatat.
- Langkah preprocessing sama dengan M1–M5. 7 fitur dan PCA adalah langkah representasi sesudah preprocessing.

## 4. Metrik

| Peran | Metrik |
|---|---|
| Memilih | Silhouette rata-rata fold validasi, jarak dihitung pada 11 fitur (semua representasi) |
| Menyaring | Klaster terkecil, ARI subsampel, ARI keluarkan satu region |
| Melengkapi | Davies-Bouldin dan % silhouette negatif (11 fitur), silhouette di ruang 7 fitur dan di ruang model, waktu latih, BIC (GMM) |
| Menafsirkan model final | Profil median satuan asli, AMI dengan `geo` dan variabel penjelas lain |

## 5. Aturan pemilihan

**Tahap 1.** Untuk tiap kelompok (model × representasi × k, paling banyak 30), urutkan konfigurasi menurut silhouette utama.

**Tahap 2.** Saring turun bertahap. Uji urutan teratas; bila lolos, ia mewakili kelompoknya dan pencarian berhenti. Bila gagal, uji urutan berikutnya. Bila semua gagal, kelompok itu dicatat tidak lolos. Semua syarat harus lolos:

| Syarat | Ambang |
|---|---|
| Klaster terkecil (rata-rata fold) | ≥ 5% |
| ARI subsampel 80% (20 ulangan, preprocessing di-fit ulang) | rata-rata ≥ 0,80 |
| Keluarkan satu region bergantian, ARI pada sisa data | minimum ≥ 0,80 (batas stabil M5) |
| Konvergensi (GMM) | semua fold dan data latih penuh konvergen, paling lambat pada `max_iter=500` |

Revisi sebelum tuning dijalankan: rancangan awal hanya menguji urutan teratas, sehingga konfigurasi layak di urutan berikutnya bisa terlewat.

**Tahap 3.** Dari yang lolos, ambil silhouette utama tertinggi. Selisih di bawah 0,02 dianggap seri, lalu dipilih berurutan:

1. Representasi: 11 fitur, lalu PCA, lalu 7 fitur (tujuan proyek mencakup struktur biaya).
2. k lebih kecil.
3. K-Means sebelum GMM (lebih sederhana).
4. ARI keluarkan-region lebih tinggi.

**Dilaporkan tetapi bukan saringan:** ARI tanpa baris imputasi `organic`. Ambang 0,85 berasal dari hipotesis H6 di M3 (khusus uji imputasi), sedangkan batas stabil umum adalah 0,80. K-Means 11 fitur k=2 mendapat 0,843 di M3 dan M5.

**Soal k.** k tidak ditetapkan di awal; ia ditentukan silhouette, saringan kestabilan, lalu aturan seri (k kecil). Aturan ini tidak menilai kekayaan profil. Klaster tambahan pada k=3 lolos saringan profil di M5, tetapi K-Means 11 fitur k=3 sangat tidak stabil saat Lombardia dikeluarkan (ARI 0,288). Karena itu k=3 hanya disajikan sebagai profil pendukung.

**Revisi setelah tinjauan, sebelum tuning dijalankan:** ambang keluarkan-region dinaikkan dari 0,70 (tanpa dasar) menjadi 0,80 agar sama dengan M5; aturan konvergensi M2 ditambahkan; silhouette 7 fitur dilaporkan. Perubahan ambang dibuat dengan mengetahui angka M5, dan cenderung memberatkan 7 fitur k=2 (0,767 di M5).

## 6. Model final

- **Ditentukan oleh aturan di atas setelah tuning dijalankan.**
- Dugaan: K-Means, 11 fitur, k=2.
- k=3 disajikan sebagai profil pendukung, dengan catatan kestabilannya.
- Jika tidak ada yang lolos saringan, laporkan apa adanya dan pertahankan K-Means k=2 sebagai pilihan deskriptif. Jangan melonggarkan ambang diam-diam.

## 7. Posisi HDBSCAN

Tidak masuk kode eksperimen M6. Di laporan cukup disebut pada bagian ringkasan kandidat M1–M5:

> Pada Milestone 2, HDBSCAN tidak membentuk klaster pada 18 konfigurasi yang diuji, sehingga tidak dilanjutkan ke tahap tuning. Kesimpulan ini terbatas pada grid tersebut.

## 8. Keterbatasan yang wajib ditulis

- Tidak ada label acuan.
- Silhouette cenderung memihak k kecil dan klaster berbentuk bulat.
- Memakai ruang 11 fitur sebagai penilai menguntungkan model yang dibentuk di ruang itu.
- Ambang saringan adalah pilihan tim, bukan uji statistik.
- Skor terbaik dari 240 konfigurasi, pada fold yang dipakai sejak M1, cenderung optimistis.
- Seleksi 7 fitur memakai K-Means k=2 di dalamnya, juga bila model akhirnya k=3 atau k=4.
- `n_init`, `init`, dan `reg_covar` kemungkinan berpengaruh kecil. Bila pilihan akhir sama dengan M1, tulis bahwa tuning tidak menggeser pilihan.
- Makin banyak konfigurasi diuji di satu kelompok, makin besar peluang ada yang lolos secara kebetulan. Laporkan jumlah yang diuji.
- Struktur klaster lemah (silhouette sekitar 0,2).
