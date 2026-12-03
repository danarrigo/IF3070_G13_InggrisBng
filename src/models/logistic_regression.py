"""
Logistic Regression from scratch (NumPy saja) dengan regularisasi L1, L2, dan Elastic Net.

Fungsi objektif (y in {0, 1}, n = jumlah sampel):

    J(w, b) = -(1/n) * sum[ y*log(p) + (1-y)*log(1-p) ] + R(w),   p = sigmoid(Xw + b)

    R(w) = 0                                          penalty=None
         = (lam/2) * ||w||_2^2                        penalty='l2'
         = lam * ||w||_1                              penalty='l1'
         = lam * [a*||w||_1 + (1-a)/2 * ||w||_2^2]    penalty='elasticnet', a = l1_ratio

Bias b tidak ikut diregularisasi.

Referensi:
- M. L. Khodra, "Logistic Regression: What & Why" dan "Stochastic Gradient Ascent", IF3170, 2021.
- scikit-learn User Guide, "Logistic regression" (formulasi penalti),
  https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np


class LogisticRegression:
    """Binary logistic regression yang dilatih dengan (mini-batch) gradient descent."""

    _PENALTIES = (None, "l1", "l2", "elasticnet")

    def __init__(
        self,
        penalty: str | None = "l2",
        lam: float = 1e-3,
        l1_ratio: float = 0.5,
        lr: float = 0.1,
        n_epochs: int = 1000,
        batch_size: int | None = None,
        tol: float = 1e-6,
        random_state: int | None = 42,
        verbose: bool = False,
        optimizer: str = "gd", # 'gd' atau 'adam'
        beta1: float = 0.9,
        beta2: float = 0.999,
        adam_eps: float = 1e-8,
        class_weight: dict | None = None,
    ):
        if optimizer not in ("gd", "adam"):
            raise ValueError("optimizer harus 'gd' atau 'adam'")
        """
        Parameters
        ----------
        penalty      : None, 'l1', 'l2', atau 'elasticnet'.
        lam          : kekuatan regularisasi (lambda), >= 0.
        l1_ratio     : porsi L1 pada Elastic Net (0 = murni L2, 1 = murni L1).
        lr           : learning rate.
        n_epochs     : jumlah maksimum epoch.
        batch_size   : None = batch GD (semua data), int = mini-batch GD.
        tol          : early stopping jika perubahan loss < tol.
        random_state : seed untuk inisialisasi dan shuffle mini-batch (reproducibility).
        verbose      : cetak loss secara berkala.
        """
        if penalty not in self._PENALTIES:
            raise ValueError(f"penalty harus salah satu dari {self._PENALTIES}, bukan {penalty!r}")
        if lam < 0:
            raise ValueError("lam harus >= 0")
        if not 0.0 <= l1_ratio <= 1.0:
            raise ValueError("l1_ratio harus di antara 0 dan 1")

        self.penalty = penalty
        self.lam = lam
        self.l1_ratio = l1_ratio
        self.lr = lr
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.tol = tol
        self.random_state = random_state
        self.verbose = verbose
        self.optimizer = optimizer
        self.beta1, self.beta2, self.adam_eps = beta1, beta2, adam_eps
        self.class_weight = class_weight

        # Diisi saat fit()
        self.w_: np.ndarray | None = None
        self.b_: float = 0.0
        self.history_: dict[str, list] = {"loss": [], "w": [], "b": []}
        self.n_iter_: int = 0

    # ------------------------------------------------------------------ #
    # Utilitas matematika
    # ------------------------------------------------------------------ #
    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        """Sigmoid yang stabil secara numerik (tidak overflow untuk |z| besar)."""
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))

    def _penalty_value(self, w: np.ndarray) -> float:
        """Nilai R(w)."""
        w2 = np.sum(w ** 2)
        w1 = np.sum(np.abs(w))
        if self.penalty is None:
            return 0.0
        if self.penalty == "l2":
            return self.lam / 2 * w2
        if self.penalty == "l1":
            return self.lam * w1
        a = self.l1_ratio  # elasticnet
        return self.lam * (a * w1 + (1 - a) / 2 * w2)

    def _penalty_grad(self, w: np.ndarray) -> np.ndarray:
        """Gradien (atau subgradien untuk L1) dari R(w) terhadap w."""
        if self.penalty is None:
            return np.zeros_like(w)
        if self.penalty == "l2":
            return self.lam * w
        if self.penalty == "l1":
            return self.lam * np.sign(w)
        a = self.l1_ratio
        return self.lam * (a * np.sign(w) + (1 - a) * w)

    def _loss(self, X, y, sw=None) -> float:
        eps = 1e-12
        sw = 1.0 if sw is None else sw
        p = np.clip(self._sigmoid(X @ self.w_ + self.b_), eps, 1 - eps)
        log_loss = -np.mean(sw * (y * np.log(p) + (1 - y) * np.log(1 - p)))
        return log_loss + self._penalty_value(self.w_)

    def _sample_weight(self, y):
        """Bobot per sampel dari class_weight (dinormalisasi rata-rata 1)."""
        if self.class_weight is None:
            return np.ones_like(y)
        sw = np.where(y == 1, self.class_weight[1], self.class_weight[0]).astype(float)
        return sw / sw.mean()

    # ------------------------------------------------------------------ #
    # API utama
    # ------------------------------------------------------------------ #
    def fit(self, X, y) -> "LogisticRegression":
        X, y = self._check_X(X), np.asarray(y, dtype=float).ravel()
        if X.shape[0] != y.shape[0]:
            raise ValueError("Jumlah baris X dan y tidak sama")
        sw = self._sample_weight(y)
        rng = np.random.default_rng(self.random_state)
        self.w_ = np.zeros(X.shape[1])
        self.b_ = 0.0
        self.history_ = {"loss": [], "w": [], "b": []}
        n = X.shape[0]
        batch = n if self.batch_size is None else self.batch_size
        m = np.zeros(X.shape[1] + 1)  # momen 1 Adam
        v = np.zeros(X.shape[1] + 1)   # momen 2 Adam
        t = 0
        prev_loss = np.inf

        for epoch in range(self.n_epochs):
            idx = rng.permutation(n)
            for start in range(0, n, batch):
                j = idx[start:start + batch]
                Xb, yb = X[j], y[j]
                err = (self._sigmoid(Xb @ self.w_ + self.b_) - yb) * sw[j]
                dw = Xb.T @ err / len(j) + self._penalty_grad(self.w_)
                db = err.mean()
                if self.optimizer == "adam":
                    t += 1
                    g = np.append(dw, db)
                    m = self.beta1 * m + (1 - self.beta1) * g
                    v = self.beta2 * v + (1 - self.beta2) * g * g
                    langkah = self.lr * (m / (1 - self.beta1 ** t)) / (
                        np.sqrt(v / (1 - self.beta2 ** t)) + self.adam_eps)
                    self.w_ -= langkah[:-1]
                    self.b_ -= langkah[-1]
                else:
                    self.w_ -= self.lr * dw
                    self.b_ -= self.lr * db
            loss = self._loss(X, y, sw)
            self.history_["loss"].append(loss)
            self.history_["w"].append(self.w_.copy())
            self.history_["b"].append(self.b_)
            if self.verbose and epoch % 100 == 0:
                print(f"epoch {epoch:4d} | loss {loss:.5f}")
            if abs(prev_loss - loss) < self.tol:
                break
            prev_loss = loss
        self.n_iter_ = epoch + 1
        return self

    def predict_proba(self, X) -> np.ndarray:
        """Probabilitas kelas 1 (phishing), shape (n,)."""
        self._check_fitted()
        X = self._check_X(X)
        return self._sigmoid(X @ self.w_ + self.b_)

    def predict(self, X, threshold: float = 0.5) -> np.ndarray:
        """Label 0/1. Threshold bisa diubah (dipakai di bonus cost-sensitive)."""
        return (self.predict_proba(X) >= threshold).astype(int)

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
    def load(cls, path) -> "LogisticRegression":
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

    def _check_fitted(self) -> None:
        if self.w_ is None:
            raise RuntimeError("Model belum di-fit")

    def __repr__(self) -> str:
        return (f"LogisticRegression(penalty={self.penalty!r}, lam={self.lam}, "
                f"l1_ratio={self.l1_ratio}, lr={self.lr}, n_epochs={self.n_epochs}, "
                f"batch_size={self.batch_size})")
