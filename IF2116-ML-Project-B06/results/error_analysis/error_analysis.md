# Error Analysis

Data tidak memiliki _ground truth_, sehingga "error" di sini berarti **penempatan klaster yang meragukan secara geometris**, bukan salah klasifikasi. Analisis dilakukan pada 863 kotamadya _hold-out_ dengan model final (K-Means, 11 fitur, k = 2).

## Ringkasan

| Indikator                       | Hasil                                                          |
| ------------------------------- | -------------------------------------------------------------- |
| Kota dengan silhouette negatif  | 43 (4,98%)                                                     |
| Kota dengan margin jarak < 0,05 | 52 (6,03%)                                                     |
| Sebaran kota silhouette negatif | Seluruhnya di Klaster 1 (14,5% dari 296); Klaster 0: tidak ada |

Klaster 1 lebih menyebar daripada Klaster 0 (akar rata-rata kuadrat jarak ke centroid 3,21 berbanding 2,85).

## Lima Kota Paling Meragukan

| Kotamadya         | Region                | Ukuran | `organic` | Silhouette | Margin |
| ----------------- | --------------------- | ------ | --------- | ---------- | ------ |
| Serracapriola     | Puglia                | Kecil  | Asli      | -0,077     | 0,053  |
| Aiello del Friuli | Friuli Venezia Giulia | Kecil  | Asli      | -0,070     | 0,030  |
| Campolieto        | Molise                | Kecil  | Asli      | -0,062     | 0,013  |
| Lascari           | Sicilia               | Kecil  | Asli      | -0,062     | 0,065  |
| Rieti             | Lazio                 | Besar  | Imputasi  | -0,057     | 0,031  |

## Ciri Kasus Meragukan

Rata-rata z-score 43 kota tersebut menunjukkan profil campuran:

- `tc` (+0,366) dan `csor` (+0,288) di atas rata-rata data latih.
- `cres` hanya +0,172, jauh di bawah centroid Klaster 1 (+0,861).
- `metal` (-0,534), `organic` (-0,410), dan `other` (-0,372) rendah.
- 10 dari 43 kota (23,3%) adalah baris imputasi `organic`, hampir dua kali porsinya di data uji (11,9%).

## Segmen dengan Pemisahan Lebih Lemah

| Segmen             | n   | Silhouette | % silhouette < 0 |
| ------------------ | --- | ---------- | ---------------- |
| Sicilia            | 42  | 0,122      | 19,0%            |
| Kota besar         | 73  | 0,166      | 12,3%            |
| Imputasi `organic` | 103 | 0,161      | 9,7%             |

## Implikasi

Penempatan kota di dekat batas klaster sebaiknya diperiksa ulang sebelum dipakai untuk keputusan kebijakan, terutama bila data `organic`-nya hasil imputasi. Pengembangan lanjutan dapat menambahkan penanda keyakinan (_confidence flag_) berbasis margin jarak.

## Berkas Pendukung

- [m7_9_contoh_kasus.csv]
- [m7_10_ciri_kasus.csv]
- [m7_11_segmen_uji.csv]
- [m7_silhouette_uji.png]
