# Dataset Description

## 1. Identitas Dataset

| Informasi | Keterangan |
|---|---|
| Nama | Municipal waste management cost and fee schemes (Versi 1) |
| Kontributor | Giacomo Di Foggia |
| Sumber | [Bicocca Open Archive Research Data](https://board.unimib.it/datasets/w5f9kg7743/1) |
| DOI | [10.17632/w5f9kg7743.1](https://doi.org/10.17632/w5f9kg7743.1) |
| Lisensi | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Unit observasi | Kotamadya (municipality) di Italia |
| Ukuran | 4.341 baris, 39 kolom (1 ID, 3 atribut identitas wilayah, 35 fitur) |
| Target | Tidak ada (clustering) |
| Berkas | `public_data_waste_fee.csv` (data), `read_me.txt` (label variabel) |

Lisensi CC BY 4.0 mengizinkan penggunaan dan modifikasi dengan atribusi serta keterangan perubahan. Perubahan yang dilakukan proyek ini diringkas pada bagian 4.

## 2. Kamus Data

### Identitas dan geografi

| Kolom | Keterangan |
|---|---|
| `region` | Region (20 kategori) |
| `province` | Provinsi (102 kategori) |
| `name` | Nama kotamadya |
| `istat` | Kode nasional kotamadya (unik) |
| `area` | Luas wilayah (km²) |
| `alt` | Ketinggian (m di atas permukaan laut) |
| `isle` | 1 jika berada di pulau |
| `sea` | 1 jika wilayah pesisir |
| `geo` | 1 = Selatan, 2 = Tengah, 3 = Utara |
| `roads` | Panjang jalan (km) |

### Demografi dan sosial-ekonomi

| Kolom | Keterangan |
|---|---|
| `pop` | Jumlah penduduk |
| `pden` | Kepadatan penduduk (jiwa/km²) |
| `urb` | Indeks urbanisasi 1–3 (lihat catatan kualitas data) |
| `proads` | Penduduk per km jalan (log) |
| `gdp` | Label penyedia: "Municipal revenues EUR (p) - log", sama dengan `finance` |
| `finance` | Pendapatan kotamadya per kapita (log) |
| `wage` | Pendapatan kena pajak per kapita (log) |

### Volume dan sistem pengelolaan sampah

| Kolom | Keterangan |
|---|---|
| `msw` | Total sampah padat kota (kg) |
| `msw_so` | Sampah terpilah (kg) |
| `msw_un` | Sampah tidak terpilah (kg) |
| `wden` | Sampah per km² |
| `sor` | Persentase sampah terpilah |
| `s_wteregio` | Porsi sampah ke fasilitas waste-to-energy (angka tingkat region) |
| `s_landfill` | Porsi sampah ke TPA (angka tingkat region) |

### Komposisi sampah terpilah

Semua dalam persen: `organic` (organik), `paper` (kertas), `glass` (kaca), `wood` (kayu), `metal` (logam), `plastic` (plastik), `raee` (limbah elektronik/WEEE), `texile` (tekstil), dan `other` (lainnya). Penamaan `texile` mengikuti dataset asli.

Pada baris dengan komposisi lengkap, jumlah sembilan kolom ini umumnya mendekati nilai `sor`. Ini mengindikasikan persentasenya dihitung terhadap total sampah, bukan terhadap sampah terpilah saja. `read_me.txt` tidak menyebut basis persentasenya.

### Biaya dan kebijakan tarif

| Kolom | Keterangan |
|---|---|
| `tc` | Total biaya pengelolaan sampah per kapita (EUR) |
| `cres` | Biaya sampah residual per kapita (EUR) |
| `csor` | Biaya sampah terpilah per kapita (EUR) |
| `fee` | Skema tarif: `STANDARD` atau `PAYT` |
| `d_fee` | 1 jika menerapkan PAYT (Pay-As-You-Throw) |
| `sample` | 1 jika region memiliki kotamadya dengan PAYT |

## 3. Kualitas Data

- **Nilai hilang:** 27 dari 39 kolom memiliki nilai kosong; hanya 2.017 baris (46,5%) yang lengkap. Terbesar: `wood` (25,2%), `texile` (23,3%), `organic` (11,8%), `roads` dan `proads` (10,2%).
- **Volume tidak konsisten:** `msw` lebih besar dari `msw_so + msw_un` pada 1.039 baris (23,9%; toleransi 1 kg).
- **Komposisi tidak konsisten:** pada 481 dari 2.210 baris dengan komposisi lengkap, `sor` melebihi jumlah komposisi lebih dari 5 poin. Indikasi bahwa porsi organik tidak tercatat lengkap belum terkonfirmasi oleh sumber data.
- **Nilai tidak wajar:** dua nilai `msw_so` diduga tercatat dalam ton; satu nilai `roads` tidak wajar; pada dua baris `tc` jauh lebih kecil dari `cres + csor`.
- **Kolom redundan:** `finance` = 1,03 × `gdp`; `fee` identik dengan `d_fee`.
- **Konflik pengodean:** arah `urb` berlawanan dengan label `read_me.txt` (berdasarkan populasi dan kepadatan, 3 paling pedesaan); `geo` bernilai 1,5 pada tiga baris; `piemonte` ditulis dengan huruf kecil.
- **Ketidakseimbangan:** Lombardia mencakup 28,3% baris; PAYT hanya 12,8% dan terkonsentrasi di Utara.

Tidak ditemukan baris duplikat penuh, dan `istat` unik pada semua baris.

## 4. Preprocessing (Milestone 1)

1. **Koreksi:** satuan `msw_so` San Pietro in Amantea dikalikan 1.000; `roads` dan `proads` yang tidak wajar dikosongkan; `geo` 1,5 diubah menjadi 2; penulisan `Piemonte` diseragamkan.
2. **Penghapusan baris:** 2 baris dengan `tc` tidak wajar dan 26 baris dengan tiga atau lebih dari enam kolom komposisi utama kosong. Tersisa **4.313 baris**.
3. **Fitur turunan:** `msw_pc` (= `msw / pop`), `gap_flag`, `size_class`, `region_impute` (Valle d'Aosta digabung ke Piemonte), `urb_rev` (= 4 − `urb`), dan `csor_share` (= `csor / (cres + csor)`, dihitung setelah imputasi).
4. **Pembagian data:** 3.450 train dan 863 test (80:20, stratified menurut `region_impute`, seed 42), dengan 5-fold cross-validation pada train.
5. **Imputasi:** median bertingkat (provinsi dengan minimal 5 nilai, lalu `region_impute`, lalu nasional).
6. **Transformasi:** `log1p` pada `tc`, `cres`, `csor`, `msw_pc`, `metal`; winsorizing P1–P99 dan standardisasi z-score pada 11 fitur.

Parameter imputasi, winsorizing, dan standardisasi dipelajari hanya dari data latih (dan di-fit ulang pada setiap fold), lalu diterapkan ke data validasi atau test.
