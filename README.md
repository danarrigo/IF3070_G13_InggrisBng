# IF3070 G13 - InggrisBng

Repository Tugas Besar 2 (Supervised Learning) kelompok 13 mata kuliah IF3070 Dasar Inteligensi Artifisial 2026/2027. Repository ini berisi implementasi from scratch Decision Tree Learning, Logistic Regression, Naive Bayes, dan Linear Regression, perbandingannya dengan scikit-learn, serta submisi Kaggle untuk task klasifikasi dan regresi.

## Struktur Repository

```
.
├── src/
│   ├── classification.ipynb    # Notebook klasifikasi phishing
│   ├── regression.ipynb        # Notebook regresi rating pemain
│   ├── models/                 # Model from scratch (NumPy)
│   │   ├── decision_tree.py
│   │   ├── logistic_regression.py
│   │   ├── naive_bayes.py
│   │   └── linear_regression.py
│   ├── preprocessing.py        # Transformasi fitur klasifikasi (binning, MDLP, pipeline model)
│   └── visualization.py        # Visualisasi bonus (gambar tree, video loss, graf Naive Bayes)
├── docs/                       # Laporan dalam format .pdf
├── output/                     # Hasil run: model tersimpan, submisi Kaggle, tabel tuning, gambar
├── requirements.txt
└── README.md
```

## Implementasi

| Task | Model from scratch | Pembanding scikit-learn |
| ---- | ------------------ | ----------------------- |
| Klasifikasi | Decision Tree Learning (ID3, dengan threshold untuk fitur numerik; menangani fitur numerik, kategorikal, dan nilai kosong) | `DecisionTreeClassifier` (ID3, C4.5, CART) |
| Klasifikasi | Logistic Regression dengan regularisasi L1, L2, dan Elastic Net | `LogisticRegression` |
| Klasifikasi | Naive Bayes campuran (kategorikal + Gaussian) | `CategoricalNB`, `GaussianNB` |
| Regresi | Linear Regression dengan gradient descent, L2, L1, dan normal equation sebagai pembanding | `LinearRegression`, `Ridge`, `Lasso` |

Dari pilihan Logistic Regression atau KNN, kelompok memilih Logistic Regression. Semua model dapat disimpan dan dimuat ulang (`save` / `load`).

Bonus yang dikerjakan:

- Gambar percabangan Decision Tree dengan parameter top-N (`output/dtl_tree_top5.png`, `output/dtl_tree_top12.png`).
- Video kontur log-loss dan lintasan parameter Logistic Regression (`output/logreg_loss.mp4`).
- Graf hubungan antarfitur dan kelas Naive Bayes (`output/nb_graph.png`).
- Algoritma optimasi: Cost-Complexity Pruning (Decision Tree), Adam (Logistic Regression), dan diskretisasi MDLP (Naive Bayes).
- Cost-sensitive classification dengan biaya False Negative dua kali False Positive (`output/cost_sensitive.csv`, `output/cost_vs_threshold.png`).

## Dataset

Tugas ini memakai dua dataset dari Kaggle:

- **Klasifikasi phishing:** prediksi apakah suatu situs merupakan phishing berdasarkan fitur URL, teks, dan konten halaman. Sumber: [t2-if3070-c-2026-2027](https://www.kaggle.com/competitions/t2-if3070-c-2026-2027).
- **Regresi rating pemain sepak bola:** prediksi rating pemain berdasarkan profil, atribut teknis, dan atribut kiper. Sumber: [t2-if3070-r-2026-2027](https://www.kaggle.com/competitions/t2-if3070-r-2026-2027).

## Setup

Prasyarat: Python 3.13 dan Git.

```bash
git clone https://github.com/danarrigo/IF3070_G13_InggrisBng.git
cd IF3070_G13_InggrisBng
python3.13 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Untuk mengunduh dataset dengan CLI Kaggle, siapkan API token di `~/.kaggle/kaggle.json` (lihat [dokumentasi Kaggle](https://www.kaggle.com/docs/api)).

Video bonus Logistic Regression disimpan sebagai `.mp4` jika ffmpeg tersedia (misalnya lewat `pip install imageio-ffmpeg`); tanpa ffmpeg, video disimpan sebagai `.gif`.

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

2. Jalankan notebook dari atas ke bawah (`jupyter lab`, lalu Run All):
   - `src/classification.ipynb` untuk klasifikasi phishing (membaca `data/classification/`).
   - `src/regression.ipynb` untuk regresi rating pemain (membaca `data/regression/`).

   Notebook dapat dijalankan dari root repository maupun dari folder `src/`. Seed acak ditetapkan di awal notebook sehingga hasilnya reproducible. Seleksi fitur Naive Bayes (backward elimination, sekitar 30 menit) dilewati secara default; hasilnya sudah tersimpan di notebook, dan dapat diulang dengan `JALANKAN_SELEKSI = True`.

3. Hasil run ditulis ke `output/`:
   - Submisi Kaggle klasifikasi: `submission_decision_tree_v2.csv`, `submission_naive_bayes_v2.csv`, `submission_logistic_regression_v2.csv`.
   - Submisi Kaggle regresi: `submission_regression.csv`.
   - Model tersimpan (`*.pkl`), tabel tuning (`*_tuning.csv`), dan gambar evaluasi (`*.png`).

## Pembagian Tugas

| Anggota | NIM | Tugas |
| ------- | --- | ----- |
| Daniel | 18224031 | Linear Regression, notebook regresi |
| Dani | 18224107 | Decision Tree Learning (ID3) |
| Krisna | 18224091 | Naive Bayes, integrasi notebook klasifikasi |
| Kenneth | 18224093 | Logistic Regression (L1, L2, Elastic Net) |
| Jacko | 18224101 | Bonus: CCP, Adam, MDLP, visualisasi, cost-sensitive classification |

## Referensi

1. N. U. Maulidevi, "Introduction to Learning and Supervised Learning," IF3170 Inteligensi Artifisial, Edunex ITB, 2026.
2. E. Ferdian, "Data Preparation," IF3170 Inteligensi Artifisial, Edunex ITB, 2026.
3. N. U. Maulidevi, "IF3270 DTL-03: Basic DTL Algorithm (ID3)," "DTL-04: Information Gain," dan "Issues in DTL-02/03: Continuous-valued Attribute, Missing Attribute Values," YouTube, 2021.
4. M. L. Khodra, "Logistic Regression: What & Why" dan "Logistic Regression: Stochastic Gradient Ascent," YouTube, 2021.
5. N. U. Maulidevi, "Bayes Net," IF3170 Inteligensi Artifisial, Edunex ITB, 2024.
6. T. M. Mitchell, *Machine Learning*. McGraw-Hill, 1997.
7. L. Breiman, J. H. Friedman, R. A. Olshen, dan C. J. Stone, *Classification and Regression Trees*. Wadsworth, 1984. Dipakai untuk Cost-Complexity Pruning pada Decision Tree.
8. D. P. Kingma dan J. Ba, "Adam: A Method for Stochastic Optimization," dalam *Proc. International Conference on Learning Representations (ICLR)*, 2015. Dipakai untuk optimizer Adam pada Logistic Regression.
9. U. M. Fayyad dan K. B. Irani, "Multi-Interval Discretization of Continuous-Valued Attributes for Classification Learning," dalam *Proc. 13th International Joint Conference on Artificial Intelligence (IJCAI)*, 1993, hlm. 1022-1027. Dipakai untuk diskretisasi MDLP pada Naive Bayes.
10. A. Beck dan M. Teboulle, "A Fast Iterative Shrinkage-Thresholding Algorithm for Linear Inverse Problems," *SIAM Journal on Imaging Sciences*, vol. 2, no. 1, hlm. 183-202, 2009. Dipakai untuk update L1 (soft-thresholding) pada Linear Regression.
11. N. Parikh dan S. Boyd, "Proximal Algorithms," *Foundations and Trends in Optimization*, vol. 1, no. 3, hlm. 127-239, 2014. Dipakai untuk proximal gradient descent pada Linear Regression L1.
12. scikit-learn User Guide, "Linear Models," "Naive Bayes," dan "Decision Trees," https://scikit-learn.org/stable/user_guide.html.
