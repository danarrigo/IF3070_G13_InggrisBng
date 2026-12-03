"""
Linear Regression from scratch (NumPy saja) dengan regularisasi L1 dan L2.

Fungsi objektif (n = jumlah sampel, prediksi y_hat = Xw + b):

    J(w, b) = (1/n) * ||y - y_hat||_2^2 + R(w)

    R(w) = 0                  penalty=None
         = lam * ||w||_2^2    penalty='l2'
         = lam * ||w||_1      penalty='l1'

Bias b tidak ikut diregularisasi. Fitur diasumsikan sudah distandarisasi.

Solver:
- 'gd'     : batch gradient descent dengan step size tetap 1.9 / L, di mana L adalah
             konstanta Lipschitz gradien bagian halus J (nilai eigen terbesar Hessian).
             Step size < 2 / L menjamin loss turun di setiap epoch.
- 'normal' : normal equation w = pinv(X^T X) X^T y, hanya sebagai pembanding (tanpa penalti).

L1 tidak bisa diturunkan di w = 0, jadi tiap epoch dibagi dua langkah (proximal gradient
descent / ISTA): langkah gradient descent pada bagian MSE, lalu soft-thresholding

    w_j <- sign(w_j) * max(|w_j| - lr * lam, 0)

yang mengecilkan setiap bobot sebesar lr * lam dan membuat bobot kecil tepat bernilai 0.

Referensi:
- A. Beck dan M. Teboulle, "A Fast Iterative Shrinkage-Thresholding Algorithm for Linear
  Inverse Problems," SIAM J. Imaging Sciences, vol. 2, no. 1, hlm. 183-202, 2009.
- N. Parikh dan S. Boyd, "Proximal Algorithms," Foundations and Trends in Optimization,
  vol. 1, no. 3, hlm. 127-239, 2014, Bab 4.2.
- scikit-learn User Guide, "Linear Models" (formulasi Ridge dan Lasso),
  https://scikit-learn.org/stable/modules/linear_model.html
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np


class LinearRegression:
    """Linear regression yang dilatih dengan batch gradient descent (atau normal equation)."""

    def __init__(self, penalty: str | None = None, lam: float = 0.0,
                 n_epochs: int = 10000, solver: str = "gd"):
        """
        penalty  : None, 'l2', atau 'l1'.
        lam      : kekuatan regularisasi (lambda).
        n_epochs : jumlah epoch gradient descent.
        solver   : 'gd' atau 'normal'.
        """
        if penalty not in (None, "l1", "l2"):
            raise ValueError("penalty harus None, 'l1', atau 'l2'")
        if solver not in ("gd", "normal"):
            raise ValueError("solver harus 'gd' atau 'normal'")
        if solver == "normal" and penalty is not None:
            raise ValueError("solver='normal' hanya untuk model tanpa penalti")
        self.penalty = penalty
        self.lam = lam
        self.n_epochs = n_epochs
        self.solver = solver
        self.coef_ = None
        self.intercept_ = None
        self.history_ = []

    # ------------------------------------------------------------------ #
    # Training
    # ------------------------------------------------------------------ #
    def fit(self, X, y, X_val=None, y_val=None, log_every: int = 0) -> "LinearRegression":
        """
        Latih model. Jika log_every > 0 dan X_val, y_val diberikan, RMSE validasi
        dicatat setiap log_every epoch ke history_ sebagai (epoch, rmse).
        """
        X_b = self._add_bias(self._check_X(X))
        y = np.asarray(y, dtype=float)
        n = len(y)
        self.history_ = []

        if self.solver == "normal":
            w = np.linalg.pinv(X_b.T @ X_b) @ X_b.T @ y
        else:
            # Gradien MSE: (2/n) X^T (Xw - y) = 2 (G w - c), dengan G dan c dihitung sekali.
            G = (X_b.T @ X_b) / n
            c = (X_b.T @ y) / n
            lipschitz = np.linalg.eigvalsh(2 * G).max()
            if self.penalty == "l2":
                lipschitz += 2 * self.lam
            lr = 1.9 / lipschitz

            X_val_b = None if X_val is None else self._add_bias(self._check_X(X_val))
            w = np.zeros(X_b.shape[1])
            w[-1] = y.mean()
            for epoch in range(1, self.n_epochs + 1):
                grad = 2 * (G @ w - c)
                if self.penalty == "l2":
                    grad[:-1] += 2 * self.lam * w[:-1]
                w -= lr * grad
                if self.penalty == "l1":
                    w[:-1] = np.sign(w[:-1]) * np.maximum(np.abs(w[:-1]) - lr * self.lam, 0.0)
                if log_every and X_val_b is not None and epoch % log_every == 0:
                    rmse = float(np.sqrt(np.mean((np.asarray(y_val, float) - X_val_b @ w) ** 2)))
                    self.history_.append((epoch, rmse))

        self.coef_ = w[:-1]
        self.intercept_ = float(w[-1])
        return self

    # ------------------------------------------------------------------ #
    # Prediksi dan loss
    # ------------------------------------------------------------------ #
    def predict(self, X) -> np.ndarray:
        self._check_fitted()
        return self._check_X(X) @ self.coef_ + self.intercept_

    def loss(self, X, y) -> float:
        """Nilai fungsi objektif J(w, b) pada data (X, y)."""
        mse = float(np.mean((np.asarray(y, float) - self.predict(X)) ** 2))
        if self.penalty == "l2":
            return mse + self.lam * float(np.sum(self.coef_ ** 2))
        if self.penalty == "l1":
            return mse + self.lam * float(np.sum(np.abs(self.coef_)))
        return mse

    @property
    def weights_(self) -> np.ndarray:
        """Bobot dan bias dalam satu vektor [w_1, ..., w_d, b]."""
        self._check_fitted()
        return np.r_[self.coef_, self.intercept_]

    # ------------------------------------------------------------------ #
    # Save / load
    # ------------------------------------------------------------------ #
    def save(self, path) -> None:
        """Simpan model (hyperparameter + bobot) ke file pickle."""
        self._check_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.__dict__, f)

    @classmethod
    def load(cls, path) -> "LinearRegression":
        """Muat model yang disimpan dengan save()."""
        with open(path, "rb") as f:
            state = pickle.load(f)
        model = cls.__new__(cls)
        model.__dict__.update(state)
        return model

    # ------------------------------------------------------------------ #
    # Helper
    # ------------------------------------------------------------------ #
    @staticmethod
    def _check_X(X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X harus 2 dimensi (n_samples, n_features)")
        if np.isnan(X).any():
            raise ValueError("X masih mengandung NaN; lakukan imputasi dulu")
        return X

    @staticmethod
    def _add_bias(X: np.ndarray) -> np.ndarray:
        return np.c_[X, np.ones(len(X))]

    def _check_fitted(self) -> None:
        if self.coef_ is None:
            raise RuntimeError("Model belum di-fit")

    def __repr__(self) -> str:
        return (f"LinearRegression(penalty={self.penalty!r}, lam={self.lam}, "
                f"n_epochs={self.n_epochs}, solver={self.solver!r})")
