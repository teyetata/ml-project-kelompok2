# Cara Menjalankan Ulang

## 1. Siapkan lingkungan

Lihat `environment.txt`.

```
pip install -r requirements.txt joblib==1.6.0
```

## 2. Siapkan berkas

| Berkas                                                                | Dibutuhkan oleh |
| --------------------------------------------------------------------- | --------------- |
| `data/raw/public_data_waste_fee.csv`                                  | 03-09           |
| `data/external/run_ML.zip` (split, fold, dan angka acuan Milestone 1) | 06-09           |
| `data/external/hasil_output_m5*.zip`                                  | 07              |
| Modul di `src/`                                                       | 03-06           |

## 3. Jalankan berurutan

Buka notebook dari folder `notebooks/`, lalu pilih **Restart & Run All**.

| Urutan | Notebook                          | Isi                                 | Keluaran utama                                                                                     |
| ------ | --------------------------------- | ----------------------------------- | -------------------------------------------------------------------------------------------------- |
| 1      | `03_preprocessing.ipynb`          | Pembersihan, split, fold, praproses | `data/processed (P)/`                                                                              |
| 2      | `04_baseline_model.ipynb`         | Baseline K-Means k=3                | `results/tables/baseline/`, `results/figures/baseline/`                                            |
| 3      | `05_candidate_models.ipynb`       | GMM, Ward, DBSCAN, sapuan k         | `results/tables/candidate_models/`, `results/figures/candidate_models/`                            |
| 4      | `06_advanced_experiments.ipynb`   | Milestone 2-5                       | `results/`, `reproducibility/milestone_*/`, `experiments/advanced_experiments/hasil_output_m*.zip` |
| 5      | `07_hyperparameter_tuning.ipynb`  | Grid Search 240 konfigurasi         | `notebooks/m6_output/`                                                                             |
| 6      | `08_model_comparison.ipynb`       | Pemilihan model                     | `notebooks/m6_output/`, `hasil_output_m6.zip`                                                      |
| 7      | `09_final_model_evaluation.ipynb` | Evaluasi data uji dan simpan model  | `results/m7/`, `models/`, `src/model_sampah.py`                                                    |

**Sebelum menjalankan 07:** salin `hasil_output_m5.zip` dari `experiments/advanced_experiments/` ke `data/external/`.

Notebook 08 membaca `m6_2_per_fold.csv` yang dihasilkan notebook 07.

## 4. Periksa hasil

- Notebook 09 menampilkan `LULUS: angka CV M6 tereproduksi.`
- Ukuran klaster data latih: 2267 dan 1183.
- Silhouette data uji model final: 0,218 (status: konsisten).

## 5. Memuat model final

Jalankan dari akar proyek. Folder `src/` harus masuk `sys.path`, karena berkas model merujuk ke modul `model_sampah`.

```python
import sys
import joblib
import pandas as pd

sys.path.insert(0, "src")
from model_sampah import siapkan_kolom

model = joblib.load("models/model_final.joblib")
data = pd.read_csv("data/raw/public_data_waste_fee.csv")
label = model.predict(siapkan_kolom(data))  # 0 = klaster terbesar pada data latih
```

Contoh ini hanya memperagakan pemakaian. Data mentah penuh masih memuat baris yang dibuang pada tahap pembersihan.
