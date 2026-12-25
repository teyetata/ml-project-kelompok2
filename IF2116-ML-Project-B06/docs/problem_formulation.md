# Problem Formulation

**Judul:** Klasterisasi Kotamadya di Italia Berdasarkan Profil Pengelolaan Limbah dan Struktur Biaya Menggunakan Pendekatan Unsupervised Learning

## 1. Masalah yang Diselesaikan

Proyek ini mencari kelompok kotamadya di Italia yang memiliki pola serupa dalam biaya, tingkat pemilahan, dan komposisi sampah. Dataset tidak memiliki label yang menyatakan kelompok tersebut.

Data mentah (4.341 baris) belum siap untuk pemodelan berbasis jarak:

- **Distribusi sangat miring.** Populasi dan volume sampah memiliki ekor kanan yang sangat panjang (skewness populasi 32,99; total sampah 36,76).
- **Skala fitur berbeda jauh.** Volume sampah dapat mencapai jutaan kilogram atau lebih, sedangkan tingkat pemilahan berupa persentase.
- **Nilai hilang berpola.** Kolom `wood`, misalnya, kosong pada 97% kota di Molise.
- **Pelaporan tidak konsisten.** Pada 1.039 baris, total sampah (`msw`) lebih besar daripada jumlah sampah terpilah dan tidak terpilah (`msw_so + msw_un`).

Tanpa penanganan, hasil klaster berisiko lebih mencerminkan ukuran kota, skala fitur, atau cara pelaporan daripada pola pengelolaan sampah.

## 2. Alasan Masalah Ini Penting

Membandingkan volume sampah kota metropolitan dengan desa kecil secara langsung tidak adil. Volume karena itu dinyatakan per kapita agar kinerja antarkota lebih sebanding. Profil kelompok yang dihasilkan diharapkan dapat menjadi bahan awal bagi pemerintah atau analis untuk membaca perbedaan biaya dan pemilahan. Profil ini bersifat deskriptif, sehingga tidak dengan sendirinya menunjukkan efisiensi atau hubungan sebab-akibat.

## 3. Tujuan Proyek

1. Mengelompokkan kotamadya di Italia berdasarkan profil limbah dan struktur biayanya.
2. Membangun alur preprocessing yang mengurangi pengaruh nilai ekstrem dan perbedaan skala, serta mencegah kebocoran data.
3. Membandingkan beberapa algoritma clustering dengan data, fitur, dan prosedur evaluasi yang sama.
4. Memprofilkan klaster yang terbentuk menggunakan variabel yang tidak ikut dalam perhitungan jarak.

## 4. Keluaran yang Ditargetkan

Klaster kotamadya yang dibentuk dari 11 fitur (Rancangan Awal):

| Kelompok             | Fitur                                                    |
| -------------------- | -------------------------------------------------------- |
| Biaya per kapita     | `tc`, `cres`, `csor`                                     |
| Volume dan pemilahan | `msw_pc`, `sor`                                          |
| Komposisi sampah     | `organic`, `paper`, `glass`, `plastic`, `metal`, `other` |

Klaster kemudian diprofilkan dengan variabel terpisah, antara lain `geo`, `urb_rev`, `size_class`, dan `d_fee` (skema Pay-As-You-Throw). Variabel tersebut merupakan pembanding eksternal, **bukan ground truth**.
