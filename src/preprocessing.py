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

class BinningMDLP(Binning):
    """Diskretisasi supervised MDLP (metode di luar materi kelas).

    Setiap kolom kontinu diurutkan, lalu dipotong rekursif di titik yang memaksimalkan
    information gain terhadap kelas. Potongan diterima hanya jika
        Gain > [log2(N-1) + delta] / N,
        delta = log2(3^k - 2) - [k*E(S) - k1*E(S1) - k2*E(S2)]
    (kriteria Minimum Description Length), sehingga jumlah bin ditentukan oleh data.

    Referensi: U. M. Fayyad dan K. B. Irani, "Multi-interval discretization of
    continuous-valued attributes for classification learning," Proc. 13th IJCAI,
    1022-1027, 1993.
    """

    def __init__(self, maks_diskret=20):
        self.maks_diskret = maks_diskret

    @staticmethod
    def _H(c):
        c = np.asarray(c, float)
        p = c / c.sum(axis=-1, keepdims=True)
        with np.errstate(divide='ignore', invalid='ignore'):
            lg = np.where(p > 0, np.log2(p), 0.0)
        return -(p * lg).sum(axis=-1)

    def fit(self, df, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        yi = np.searchsorted(self.classes_, y)
        self.batas_ = {}
        for kolom in df.columns:
            nilai = df[kolom].to_numpy(float)
            ada = ~np.isnan(nilai)
            v, lab = nilai[ada], yi[ada]
            if (v % 1 == 0).all() and np.unique(v).size <= self.maks_diskret:
                continue   # sudah diskret
            urut = np.argsort(v, kind='stable')
            cuts = []
            self._mdlp(v[urut], lab[urut], cuts)
            self.batas_[kolom] = np.array(sorted(cuts))
        return self

    def _mdlp(self, v, lab, cuts):
        n, k = len(v), len(self.classes_)
        titik = np.flatnonzero(v[:-1] < v[1:]) + 1
        if n < 2 or titik.size == 0:
            return
        cum = np.cumsum(np.eye(k)[lab], axis=0)
        total = cum[-1]
        kiri = cum[titik - 1]
        kanan = total - kiri
        nl = titik.astype(float)
        e_split = (nl * self._H(kiri) + (n - nl) * self._H(kanan)) / n
        i = int(np.argmin(e_split))
        t = titik[i]
        ent = self._H(total[None, :])[0]
        gain = ent - e_split[i]
        k0, k1, k2 = (np.count_nonzero(total), np.count_nonzero(kiri[i]),
                      np.count_nonzero(kanan[i]))
        delta = np.log2(3 ** k0 - 2) - (k0 * ent
                                        - k1 * self._H(kiri[i][None])[0]
                                        - k2 * self._H(kanan[i][None])[0])
        if gain <= (np.log2(n - 1) + delta) / n:  # kriteria MDL: tolak potongan
            return
        cuts.append((v[t - 1] + v[t]) / 2)
        self._mdlp(v[:t], lab[:t], cuts)
        self._mdlp(v[t:], lab[t:], cuts)


class FiturNBMDLP:
    """Seperti FiturNB, tetapi binning supervised (MDLP). Butuh y saat fit."""
    butuh_y = True

    def __init__(self, buang=()):
        self.buang = list(buang)

    def fit(self, df, y):
        self.binning_ = BinningMDLP().fit(df, y)
        return self

    def transform(self, df):
        return self.binning_.transform(df).drop(columns=self.buang)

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
            if kelompok[kolom].nunique() > 2:  # fitur 0/1 tidak perlu one-hot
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
        y = np.asarray(y)
        if getattr(self.fitur, 'butuh_y', False):
            self.fitur.fit(df, y)           # statistik hanya dari data yang diberikan
        else:
            self.fitur.fit(df)
        self.model.fit(self.fitur.transform(df), y)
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