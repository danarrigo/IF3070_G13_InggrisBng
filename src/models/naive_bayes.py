"""
Naive Bayes from scratch (hanya NumPy) untuk klasifikasi.

Teorema Bayes + asumsi naif (fitur independen jika kelas diketahui):
    P(c | x)  ∝  P(c) * P(x_1 | c) * P(x_2 | c) * ... * P(x_d | c)

Model ini "Mixed": fitur diskret memakai tabel frekuensi (Categorical),
fitur kontinu memakai distribusi normal (Gaussian). Semua dihitung dalam log
agar perkalian banyak peluang kecil tidak underflow menjadi 0.
Nilai NaN dilewati (dimarginalkan) saat training maupun prediksi.

Referensi:
- N. U. Maulidevi, "Bayes Net," IF3170 Inteligensi Artifisial, Edunex ITB, 2024.
- T. M. Mitchell, "Machine Learning," McGraw-Hill, 1997, Bab 6.9-6.10.
- scikit-learn User Guide, "Naive Bayes" (var_smoothing GaussianNB, alpha CategoricalNB),
  https://scikit-learn.org/stable/modules/naive_bayes.html
"""

import pickle

import numpy as np


class NaiveBayes:
    def __init__(self, alpha=1.0, var_smoothing=1e-9, max_categories=10, class_weight=None):
        """
        alpha          : Laplace smoothing untuk fitur kategorikal (1.0 = add-one).
        var_smoothing  : porsi varians terbesar yang ditambahkan ke semua varians,
                         agar tidak ada pembagian dengan nol.
        max_categories : kolom bernilai bulat dengan jumlah nilai unik <= ini
                         dianggap kategorikal; selain itu dianggap kontinu.
        class_weight   : None atau dict {kelas: bobot}, mis. {0: 1, 1: 2}. Prior tiap
                         kelas dikali bobotnya (cost-sensitive).
        """
        self.alpha = alpha
        self.var_smoothing = var_smoothing
        self.max_categories = max_categories
        self.class_weight = class_weight  # BARU

    # ------------------------------------------------------------------ fit
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)

        # 1) Prior: log P(c)
        self.log_prior_ = np.log([np.mean(y == c) for c in self.classes_])
        if self.class_weight is not None:
            self.log_prior_ = self.log_prior_ + np.log(
                [self.class_weight[c] for c in self.classes_])

        # 2) Tentukan tipe setiap kolom
        self.is_categorical_ = np.array([self._is_categorical(X[:, j]) for j in range(X.shape[1])])
        self.cat_cols_ = np.where(self.is_categorical_)[0]
        self.num_cols_ = np.where(~self.is_categorical_)[0]

        # 3) Kategorikal: log P(x_j = v | c) dengan Laplace smoothing
        self.cat_values_, self.cat_log_prob_ = {}, {}
        for j in self.cat_cols_:
            values = np.unique(X[~np.isnan(X[:, j]), j])
            table = np.zeros((len(values), len(self.classes_)))
            for ci, c in enumerate(self.classes_):
                col = X[y == c, j]
                col = col[~np.isnan(col)]
                counts = np.array([np.sum(col == v) for v in values])
                table[:, ci] = (counts + self.alpha) / (len(col) + self.alpha * len(values))
            self.cat_values_[j] = values
            self.cat_log_prob_[j] = np.log(table)

        # 4) Kontinu: mean dan varians per kelas
        Xn = X[:, self.num_cols_]
        self.mean_ = np.array([np.nanmean(Xn[y == c], axis=0) for c in self.classes_])
        self.var_ = np.array([np.nanvar(Xn[y == c], axis=0) for c in self.classes_])
        if len(self.num_cols_):
            self.var_ += self.var_smoothing * np.nanmax(np.nanvar(Xn, axis=0))
        return self

    def _is_categorical(self, col):
        col = col[~np.isnan(col)]
        return bool(np.all(col % 1 == 0) and len(np.unique(col)) <= self.max_categories)

    # ------------------------------------------------------------------ predict
    def _joint_log_likelihood(self, X):
        """log P(c) + sum_j log P(x_j | c), shape (n_sampel, n_kelas)."""
        jll = np.tile(self.log_prior_, (X.shape[0], 1))
        
        for j in self.cat_cols_:
            values, col = self.cat_values_[j], X[:, j]
            idx = np.clip(np.searchsorted(values, col), 0, len(values) - 1)
            known = values[idx] == col   # False untuk NaN dan nilai yang tidak pernah dilihat
            jll[known] += self.cat_log_prob_[j][idx[known]]

        Xn = X[:, self.num_cols_]
        for ci in range(len(self.classes_)):
            log_pdf = -0.5 * np.log(2 * np.pi * self.var_[ci]) \
                      - (Xn - self.mean_[ci]) ** 2 / (2 * self.var_[ci])
            jll[:, ci] += np.nansum(log_pdf, axis=1)   # NaN dilewati
        return jll

    def predict_proba(self, X):
        """P(c | x) untuk setiap kelas (setiap baris berjumlah 1)."""
        jll = self._joint_log_likelihood(np.asarray(X, dtype=float))
        jll -= jll.max(axis=1, keepdims=True)          # log-sum-exp agar stabil
        proba = np.exp(jll)
        return proba / proba.sum(axis=1, keepdims=True)

    def predict(self, X, threshold=0.5):
        """Kelas positif jika P(kelas_positif | x) >= threshold."""
        proba = self.predict_proba(X)
        if len(self.classes_) == 2:
            return np.where(proba[:, 1] >= threshold, self.classes_[1], self.classes_[0])
        return self.classes_[np.argmax(proba, axis=1)]

    # ------------------------------------------------------------------ save/load
    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, "rb") as f:
            return pickle.load(f)

    def __repr__(self):
        return (f"NaiveBayes(alpha={self.alpha}, var_smoothing={self.var_smoothing}, "
                f"max_categories={self.max_categories}, class_weight={self.class_weight})")