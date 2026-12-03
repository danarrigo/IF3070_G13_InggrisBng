# IF3070 G13 - InggrisBng

Repository tugas kelompok 13 mata kuliah IF3070.

## Struktur Repository

```
.
├── src/        # Source code
├── docs/       # Laporan dalam format .pdf
├── output/     # Hasil run algoritma
└── README.md
```

| Folder      | Isi                                                                                                                                                                                                  |
| ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `src/`      | Source code implementasi algoritma.                                                                                                                                                                  |
| `docs/`     | Laporan .pdf: Cover, Deskripsi Persoalan, Pembahasan, Kesimpulan dan Saran, Pembagian Tugas, Referensi, Lampiran Form Penggunaan Generative AI.                                                    |
| `output/`   | Hasil run algoritma.                                                                                                                                                                                 |

## Dataset

Tugas ini memakai dua dataset dari Kaggle:

- **Klasifikasi phishing:** prediksi apakah suatu situs merupakan phishing berdasarkan fitur URL, teks, dan konten halaman. Sumber: [t2-if3070-c-2026-2027](https://www.kaggle.com/competitions/t2-if3070-c-2026-2027).
- **Regresi rating pemain sepak bola:** prediksi rating pemain berdasarkan profil, atribut teknis, dan atribut kiper. Sumber: [t2-if3070-r-2026-2027](https://www.kaggle.com/competitions/t2-if3070-r-2026-2027).

## Setup

Prasyarat: Python 3.13 dan Git.

```bash
git clone <url-repo>
cd IF3070_G13_InggrisBng
python3.13 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Untuk mengunduh dataset dengan CLI Kaggle, siapkan API token di `~/.kaggle/kaggle.json` (lihat [dokumentasi Kaggle](https://www.kaggle.com/docs/api)).

## Menjalankan Program

1. Unduh dan ekstrak dataset ke masing-masing folder:

   ```bash
   mkdir -p data/classification data/regression
   kaggle competitions download -c t2-if3070-c-2026-2027 -p data/classification
   kaggle competitions download -c t2-if3070-r-2026-2027 -p data/regression
   unzip -o data/classification/t2-if3070-c-2026-2027.zip -d data/classification
   unzip -o data/regression/t2-if3070-r-2026-2027.zip -d data/regression
   rm data/classification/*.zip data/regression/*.zip
   ```

2. Jalankan notebook dari atas ke bawah:
   - `src/classification.ipynb` untuk klasifikasi phishing (membaca `data/classification/`).
   - `src/regression.ipynb` untuk regresi rating pemain (membaca `data/regression/`).

   Hasil run ditulis ke `output/`.

Implementasi from scratch berada di `src/`.

## Pembagian Tugas

| Anggota | NIM | Tugas |
| ------- | --- | ----- |
| Daniel | 18224031 | Linear Regression |
| Dani | 18224107 | Decision Tree Learning (DTL) |
| Krisna | 18224091 | Naive Bayes |
| Kenneth | 18224093 | Logistic Regression / KNN |
| Jacko | 18224101 | Logistic Regression / KNN + Bonus |

## Referensi

1. A. Beck dan M. Teboulle, "A Fast Iterative Shrinkage-Thresholding Algorithm for Linear Inverse Problems," *SIAM Journal on Imaging Sciences*, vol. 2, no. 1, hlm. 183-202, 2009. Dipakai untuk update L1 (soft-thresholding) pada Linear Regression.
2. N. Parikh dan S. Boyd, "Proximal Algorithms," *Foundations and Trends in Optimization*, vol. 1, no. 3, hlm. 127-239, 2014. Dipakai untuk proximal gradient descent pada Linear Regression L1.

<!-- TODO: referensi lain -->
