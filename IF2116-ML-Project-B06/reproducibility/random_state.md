# Pengaturan Keacakan

Seed utama proyek adalah **42**.

| Proses                               | Seed                     | Notebook |
| ------------------------------------ | ------------------------ | -------- |
| Pembagian train-test (80:20)         | 42                       | 03       |
| Pembentukan 5 fold                   | 42                       | 03       |
| K-Means dan GMM (`random_state`)     | 42                       | 04-09    |
| PCA                                  | 42                       | 06-09    |
| Uji stabilitas terhadap seed (M2-M4) | 1000-1019                | 06       |
| Uji noise (M5)                       | 2000-2019                | 06       |
| Learning curve (M5)                  | 3000-3009                | 06       |
| Data acuan acak (M5)                 | 4000-4019                | 06       |
| Subsampel 80% (M5, M6)               | generator dengan seed 42 | 06, 08   |

Seed untuk uji stabilitas Milestone 1 (notebook 04 dan 05) diatur di modul `src/`.

## Split dan fold beku

Notebook 06-09 tidak membagi data dari awal sebagai acuan, tetapi membaca `baseline_split_istat.csv` dan `baseline_folds_istat.csv` dari `data/external/run_ML.zip`. Notebook 06 juga membuat ulang split dan fold dengan seed 42 untuk memeriksa bahwa hasilnya sama.

## Model deterministik

Agglomerative (Ward) dan DBSCAN tidak memakai inisialisasi acak.

## Batas reproduksibilitas

Seed yang sama belum menjamin angka identik bila versi pustaka, sistem operasi, atau pustaka numerik (BLAS) berbeda. Karena itu notebook 09 memeriksa ulang skor CV Milestone 6 (toleransi silhouette 0,001, Davies-Bouldin 0,002, persentase silhouette negatif 0,1 poin) dan berhenti sebelum data uji dibuka bila tidak cocok.
