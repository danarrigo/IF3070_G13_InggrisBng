"""Transformasi fitur untuk klasifikasi phishing. Semua statistik dipelajari di fit()."""
import pickle
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


class Binning:
    """Quantile binning: angka kontinu -> nomor kelompok. NaN tetap NaN."""

    def __init__(self, n_bins=10, maks_diskret=20):
        self.n_bins = n_bins
        self.maks_diskret = maks_diskret

    def fit(self, df):
        self.batas_ = {}
        for kolom in df.columns:
            nilai = df[kolom].dropna()
            if (nilai % 1 == 0).all() and nilai.nunique() <= self.maks_diskret:
                continue                                   # sudah diskret
            posisi = np.linspace(0, 1, self.n_bins + 1)[1:-1]
            self.batas_[kolom] = np.unique(nilai.quantile(posisi).values)
        return self

    def transform(self, df):
        df = df.copy()
        for kolom, batas in self.batas_.items():
            kode = np.searchsorted(batas, df[kolom].values, side='right').astype(float)
            df[kolom] = np.where(df[kolom].isna(), np.nan, kode)
        return df


class FiturLinear:
    """Fitur asli (log1p + median + standarisasi) digabung one-hot hasil binning."""

    def __init__(self, n_bins=10, min_frek=10):
        self.n_bins = n_bins
        self.min_frek = min_frek

    def _log(self, df):
        return df.assign(**{k: np.log1p(df[k]) for k in self.binning_.batas_})

    def fit(self, df):
        self.binning_ = Binning(self.n_bins).fit(df)
        dasar = self._log(df)
        self.imputer_ = SimpleImputer(strategy='median').fit(dasar)
        self.scaler_ = StandardScaler().fit(self.imputer_.transform(dasar))

        kelompok = self.binning_.transform(df)
        self.kategori_ = {}
        for kolom in kelompok.columns:
            if kelompok[kolom].nunique() > 2:              # fitur 0/1 tidak perlu one-hot
                frek = kelompok[kolom].value_counts()
                self.kategori_[kolom] = sorted(frek[frek >= self.min_frek].index)
        return self

    def transform(self, df):
        dasar = self.scaler_.transform(self.imputer_.transform(self._log(df)))
        kelompok = self.binning_.transform(df)
        onehot = [(kelompok[k].values == v).astype(float)
                  for k, nilai in self.kategori_.items() for v in nilai]
        return np.column_stack([dasar] + onehot)


    
class FiturAsli:
    """Tanpa transformasi (Decision Tree dan Naive Bayes dasar)."""

    def fit(self, df):
        return self

    def transform(self, df):
        return df


class FiturNB:
    """Binning lalu membuang fitur yang tumpang tindih (Naive Bayes)."""

    def __init__(self, n_bins=30, buang=()):
        self.n_bins = n_bins
        self.buang = list(buang)

    def fit(self, df):
        self.binning_ = Binning(self.n_bins).fit(df)
        return self

    def transform(self, df):
        return self.binning_.transform(df).drop(columns=self.buang)


class ModelLengkap:
    """Transformasi fitur + model, sehingga semua algoritma dipakai dengan cara yang sama."""

    def __init__(self, fitur, model):
        self.fitur = fitur
        self.model = model

    def fit(self, df, y):
        self.fitur.fit(df)                         # statistik hanya dari data yang diberikan
        self.model.fit(self.fitur.transform(df), np.asarray(y))
        return self

    def predict_proba(self, df):
        """Peluang phishing, shape (n,)."""
        p = self.model.predict_proba(self.fitur.transform(df))
        return p[:, 1] if p.ndim == 2 else p       # LogReg 1 dimensi; NB dan DTL 2 dimensi

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, 'rb') as f:
            return pickle.load(f)