# References

Dokumen ini memuat seluruh referensi ilmiah, sumber dataset, perangkat lunak, dan dokumentasi internal yang digunakan pada **Proyek Pembelajaran Mesin B06** (*Klasterisasi Kotamadya di Italia Berdasarkan Profil Pengelolaan Limbah dan Struktur Biaya Menggunakan Pendekatan Unsupervised Learning*, Kelompok 2 — IF-B Pagi) dari Milestone 1 hingga Milestone 7. Seluruh entri disusun dalam format **APA** dan selaras dengan Daftar Pustaka pada *Final Presentation Report*.

---

## 1. Daftar Pustaka (Format APA — Urut Abjad)

Arthur, D., & Vassilvitskii, S. (2007). k-means++: The advantages of careful seeding. *Proceedings of the 18th Annual ACM-SIAM Symposium on Discrete Algorithms (SODA)*, 1027–1035.

Campello, R. J. G. B., Moulavi, D., & Sander, J. (2013). Density-based clustering based on hierarchical density estimates. Dalam *Advances in Knowledge Discovery and Data Mining (PAKDD 2013)*, Lecture Notes in Computer Science (Vol. 7819, hlm. 160–172). Springer. [https://doi.org/10.1007/978-3-642-37456-2_14](https://doi.org/10.1007/978-3-642-37456-2_14)

Davies, D. L., & Bouldin, D. W. (1979). A cluster separation measure. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, PAMI-1(2), 224–227.

Di Foggia, G. (2022). *Municipal waste management cost and fee schemes* (Versi 1) [Dataset]. Bicocca Open Archive Research Data. [https://doi.org/10.17632/w5f9kg7743.1](https://doi.org/10.17632/w5f9kg7743.1)

Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. (1996). A density-based algorithm for discovering clusters in large spatial databases with noise. Dalam *Proceedings of the Second International Conference on Knowledge Discovery and Data Mining (KDD-96)* (hlm. 226–231). AAAI Press.

Hopkins, B., & Skellam, J. G. (1954). A new method for determining the type of distribution of plant individuals. *Annals of Botany*, 18(2), 213–223.

Hubert, L., & Arabie, P. (1985). Comparing partitions. *Journal of Classification*, 2(1), 193–218.

Lloyd, S. P. (1982). Least squares quantization in PCM. *IEEE Transactions on Information Theory*, 28(2), 129–137.

McLachlan, G., & Peel, D. (2000). *Finite Mixture Models*. New York: John Wiley & Sons.

Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B., ... & Gebru, T. (2019). Model cards for model reporting. *Proceedings of FAT* '19*, 220–229.

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., ... & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53–65.

Schwarz, G. (1978). Estimating the dimension of a model. *The Annals of Statistics*, 6(2), 461–464.

Vinh, N. X., Epps, J., & Bailey, J. (2010). Information theoretic measures for clusterings comparison: Variants, properties, normalization and correction for chance. *Journal of Machine Learning Research*, 11, 2837–2854.

Ward, J. H. (1963). Hierarchical grouping to optimize an objective function. *Journal of the American Statistical Association*, 58(301), 236–244.

---

## 2. Pemetaan Penggunaan Referensi dalam Proyek B06

| Kategori | Referensi | Peran & Lokasi Penggunaan (M1–M7) |
|---|---|---|
| **Dataset Utama** | Di Foggia (2022) | Sumber utama `public_data_waste_fee.csv` (4.341 kotamadya Italia, 39 kolom; lisensi CC BY 4.0) yang dipakai dari M1 hingga M7. |
| **Algoritma Clustering** | Lloyd (1982); Arthur & Vassilvitskii (2007) | Dasar algoritma K-Means (`algorithm='lloyd'`) dan inisialisasi `k-means++` untuk Baseline (`k = 3`), sapuan `k`, hingga Model Final (`k = 2`). |
| **Algoritma Clustering** | McLachlan & Peel (2000) | Landasan model probabilistik *Gaussian Mixture Model* (GMM `full`, `tied`, `diag`, `spherical`) pada M1, M2, M5, dan Grid Search M6. |
| **Algoritma Clustering** | Ward (1963) | Landasan *Agglomerative Hierarchical Clustering* dengan *linkage* Ward pada M1–M2. |
| **Algoritma Clustering** | Ester dkk. (1996); Campello dkk. (2013) | Landasan pendekatan berbasis kepadatan DBSCAN (M1, heuristik kurva *k-distance*) dan HDBSCAN (M2). |
| **Uji Kecenderungan & Metrik Internal** | Hopkins & Skellam (1954); Rousseeuw (1987); Davies & Bouldin (1979); Schwarz (1978) | Statistik Hopkins pada EDA (M1), metrik Silhouette (`sil11`, `sil7`, `% sil < 0`), Davies-Bouldin (`DB11`), dan BIC untuk pemeriksa silang GMM (M1–M7). |
| **Metrik Stabilitas & Pemeriksaan Eksternal** | Hubert & Arabie (1985); Vinh dkk. (2010) | *Adjusted Rand Index* (ARI) untuk stabilitas seed, subsampel 80%, LORO, dan ablasi; *Adjusted Mutual Information* (AMI) terhadap 9 variabel penjelas dan penanda artefak (M1–M7). |
| **Dokumentasi & Perangkat Lunak** | Pedregosa dkk. (2011); Mitchell dkk. (2019) | Pustaka `scikit-learn` (`1.6.1`) untuk seluruh pipeline, pemodelan, dan evaluasi; kerangka *Model Card* (`models/model_config.json` / `model_card.json`) pada M7. |

---

## 3. Dokumentasi Internal Proyek

Kelompok 2. (2026). *Klasterisasi kotamadya di Italia berdasarkan profil pengelolaan limbah dan struktur biaya menggunakan pendekatan unsupervised learning* [Laporan UTS Pembelajaran Mesin, Milestone 1]. Tidak dipublikasikan. *(Diikuti Laporan Milestone 2 sampai Milestone 7 serta Final Presentation Report pada folder `reports/`).*
