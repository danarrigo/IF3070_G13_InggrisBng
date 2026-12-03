"""
Decision Tree Learning from scratch (NumPy saja) dengan algoritma ID3 yang diperluas.

Kriteria pemilihan atribut (S = sampel di node, S_v = sampel di cabang v):

    H(S)    = - sum_c p(c) * log2 p(c)
    Gain(A) = H(S) - sum_v (|S_v| / |S|) * H(S_v)

Di setiap node dipilih atribut dengan information gain terbesar, lalu pohon dibangun
secara rekursif sampai kondisi berhenti terpenuhi.

Perluasan dari ID3 dasar:
- Atribut numerik     : split biner (<= threshold), kandidat threshold adalah titik tengah
                        dua nilai berurutan yang berbeda.
- Atribut kategorikal : satu cabang untuk setiap kategori.
- Nilai kosong        : numerik diisi median data latih, kategorikal menjadi kategori None.
- Pre-pruning         : max_depth, min_samples_split, min_samples_leaf, min_gain.
- Post-pruning (bonus): Cost-Complexity Pruning (CCP) memangkas node dengan alpha terkecil
                        selama alpha <= ccp_alpha (N = jumlah sampel di akar):

    alpha(t) = (error(t) - error(T_t)) / (N * (|daun(T_t)| - 1))

  error = jumlah sampel yang salah diklasifikasikan, bukan entropy seperti di scikit-learn.

Referensi:
- N. U. Maulidevi, "IF3270 DTL-03: Basic DTL Algorithm (ID3)," YouTube, 2021,
  https://www.youtube.com/watch?v=uSTgx9NiEHQ
- N. U. Maulidevi, "IF3270 DTL-04: Information Gain," YouTube, 2021,
  https://www.youtube.com/watch?v=aVE7xQJNuCA
- N. U. Maulidevi, "IF3270 Issues in DTL-02: Continuous-valued Attribute," YouTube, 2021,
  https://www.youtube.com/watch?v=7x-62Kqj04k
- N. U. Maulidevi, "IF3270 Issues in DTL-03: Missing Attribute Values," YouTube, 2021,
  https://www.youtube.com/watch?v=ZR7l0FYZLF8
- J. R. Quinlan, "Induction of Decision Trees," Machine Learning, vol. 1, hlm. 81-106, 1986.
- T. M. Mitchell, "Machine Learning," McGraw-Hill, 1997, Bab 3.
- L. Breiman, J. H. Friedman, R. A. Olshen, dan C. J. Stone, "Classification and Regression
  Trees," Wadsworth, 1984 (Cost-Complexity Pruning).
"""

import pickle
from dataclasses import dataclass, field
from numbers import Real

import numpy as np


@dataclass
class Node:
    probabilities: np.ndarray
    sample_count: int
    feature_index: int = None
    threshold: float = None
    information_gain: float = 0.0
    children: dict = field(default_factory=dict)


class DecisionTree:
    def __init__(
        self,
        min_samples_split=2,
        max_depth=8,
        min_samples_leaf=5,
        min_gain=1e-12,
        ccp_alpha=0.0,
        categorical_features=None,
    ):
        if min_samples_split < 2 or min_samples_leaf < 1 or min_gain < 0 or ccp_alpha < 0:
            raise ValueError('Invalid splitting parameters.')

        if max_depth is not None and max_depth < 0:
            raise ValueError('max_depth must be nonnegative or None.')

        self.min_samples_split = min_samples_split
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_gain = min_gain
        self.ccp_alpha = ccp_alpha
        self.categorical_features = categorical_features
        self.root = None

    def fit(self, X, y):
        columns = self.prepare_features(X, fitting=True)
        labels = np.asarray(y).reshape(-1)

        if len(labels) == 0 or len(columns[0]) != len(labels):
            raise ValueError('X and y must have matching, nonempty rows.')

        if any(self.is_missing(label) for label in labels):
            raise ValueError('Target labels cannot be missing.')

        self.classes_, labels = np.unique(labels, return_inverse=True)
        self.root = self.build_tree(columns, labels)

        if self.ccp_alpha > 0:
            self.prune_ccp(self.ccp_alpha)

        return self

    def build_tree(self, columns, labels, depth=0):
        counts = np.bincount(labels, minlength=len(self.classes_))
        probabilities = counts / len(labels)
        node = Node(probabilities, len(labels))

        if np.count_nonzero(counts) == 1:
            return node

        if len(labels) < self.min_samples_split:
            return node

        if self.max_depth is not None and depth >= self.max_depth:
            return node

        best = self.best_split(columns, labels)

        if best is None:
            return node

        node.feature_index, node.threshold, node.information_gain = best
        groups = self.split(columns[node.feature_index], node.threshold)

        for branch, indices in groups.items():
            child_columns = [column[indices] for column in columns]
            child_labels = labels[indices]

            node.children[branch] = self.build_tree(
                child_columns, child_labels, depth + 1
            )

        return node

    def best_split(self, columns, labels):
        best = None
        best_gain = self.min_gain
        parent_entropy = self.entropy(labels)

        for feature_index, column in enumerate(columns):
            if self.numeric_features[feature_index]:
                candidate = self.numeric_split(column, labels, parent_entropy)
            else:
                candidate = self.categorical_split(column, labels)

            if candidate is None:
                continue

            gain, threshold = candidate

            if gain > best_gain:
                best_gain = gain
                best = feature_index, threshold, gain

        return best

    def numeric_split(self, column, labels, parent_entropy):
        order = np.argsort(column, kind='stable')
        values = column[order]
        labels = labels[order]

        cuts = np.flatnonzero(values[:-1] < values[1:]) + 1
        sample_count = len(labels)

        valid_cuts = (
            (cuts >= self.min_samples_leaf)
            & (sample_count - cuts >= self.min_samples_leaf)
        )
        cuts = cuts[valid_cuts]

        if len(cuts) == 0:
            return None

        # Cumulative counts evaluate every threshold without rescanning the rows.
        class_indicators = np.eye(len(self.classes_), dtype=int)[labels]
        cumulative_counts = np.cumsum(class_indicators, axis=0)

        left_counts = cumulative_counts[cuts - 1]
        right_counts = cumulative_counts[-1] - left_counts

        left_entropy = self.entropy_from_counts(left_counts)
        right_entropy = self.entropy_from_counts(right_counts)

        weighted_entropy = (
            cuts * left_entropy
            + (sample_count - cuts) * right_entropy
        ) / sample_count

        gains = parent_entropy - weighted_entropy
        gains = np.round(gains, 12)
        best_index = np.argmax(gains)
        cut = cuts[best_index]

        lower = values[cut - 1]
        upper = values[cut]
        threshold = lower / 2 + upper / 2

        if not lower <= threshold < upper:
            threshold = lower

        return gains[best_index], threshold

    def categorical_split(self, column, labels):
        groups = self.category_groups(column)

        if len(groups) < 2:
            return None

        if any(len(indices) < self.min_samples_leaf for indices in groups.values()):
            return None

        label_groups = [labels[indices] for indices in groups.values()]
        gain = self.information_gain(labels, *label_groups)

        return gain, None

    def split(self, column, threshold):
        if threshold is None:
            return self.category_groups(column)

        left = column <= threshold
        right = ~left

        return {True: left, False: right}

    def entropy(self, labels):
        counts = np.unique(labels, return_counts=True)[1]
        return self.entropy_from_counts(counts)

    def information_gain(self, labels, *groups):
        parent_entropy = self.entropy(labels)
        weighted_entropy = sum(
            len(group) / len(labels) * self.entropy(group)
            for group in groups
        )

        return parent_entropy - weighted_entropy

    def prepare_features(self, X, fitting=False):
        names = list(X.columns) if hasattr(X, 'columns') else None
        X = np.asarray(X, dtype=object)

        if X.ndim != 2 or X.shape[1] == 0:
            raise ValueError('X must be a two-dimensional array with features.')

        if fitting:
            self.feature_names = names if names is not None else list(range(X.shape[1]))
            self.numeric_features = []
            self.fill_values = []
        elif X.shape[1] != len(self.feature_names) or (
            names is not None and names != self.feature_names
        ):
            raise ValueError('Prediction features must match training features.')

        categorical = set() if self.categorical_features is None else set(
            self.categorical_features
        )
        columns = []

        for feature_index, column in enumerate(X.T):
            values = [None if self.is_missing(value) else value for value in column]

            if fitting:
                numeric = self.is_numeric_feature(values, feature_index, categorical)
                self.numeric_features.append(numeric)

            if self.numeric_features[feature_index]:
                values = self.prepare_numeric_feature(values, feature_index, fitting)
            else:
                values = np.asarray(values, dtype=object)

                if fitting:
                    self.fill_values.append(None)

            columns.append(values)

        return columns

    def is_numeric_feature(self, values, feature_index, categorical):
        if feature_index in categorical:
            return False

        if self.feature_names[feature_index] in categorical:
            return False

        return all(
            isinstance(value, (Real, np.bool_))
            for value in values
            if value is not None
        )

    def prepare_numeric_feature(self, values, feature_index, fitting):
        values = np.asarray(values, dtype=float)
        known = np.isfinite(values)

        if fitting:
            fill_value = np.median(values[known]) if known.any() else 0.0
            self.fill_values.append(fill_value)

        values[~known] = self.fill_values[feature_index]

        return values

    # ---- implementasi optimasi bonus: Cost-Complexity Pruning ----
    @staticmethod
    def _node_error(node):
        """Jumlah sampel yang salah jika node ini dijadikan daun."""
        return node.sample_count * (1.0 - node.probabilities.max())

    def _subtree_stats(self, node):
        """(jumlah daun, total error daun) dari subtree di node."""
        if not node.children:
            return 1, self._node_error(node)
        leaves, err = 0, 0.0
        for child in node.children.values():
            l, e = self._subtree_stats(child)
            leaves += l
            err += e
        return leaves, err

    def _weakest_link(self, node, best=None):
        """Node internal dengan alpha efektif terkecil:
        alpha(t) = (R(t) - R(T_t)) / (|daun(T_t)| - 1)."""
        if not node.children:
            return best
        leaves, subtree_err = self._subtree_stats(node)
        alpha = (self._node_error(node) - subtree_err) / (
            self.root.sample_count * (leaves - 1))
        if best is None or alpha <= best[0]:   # seri -> pilih yang lebih dalam
            best = (alpha, node)
        for child in node.children.values():
            best = self._weakest_link(child, best)
        return best

    def prune_ccp(self, ccp_alpha):
        """Cost-Complexity Pruning (Breiman dkk., 1984, Bab 3).

        Untuk setiap node internal t dengan subtree T_t, alpha efektif adalah
            alpha(t) = (R(t) - R(T_t)) / (|daun(T_t)| - 1)
        dengan R(.) = error klasifikasi (proporsi sampel salah). Ini kenaikan error per daun
        yang dihemat jika T_t diganti satu daun. Node dengan alpha terkecil (weakest link)
        dipangkas berulang selama alpha-nya <= ccp_alpha. ccp_alpha lebih besar berarti
        pohon lebih kecil: bias naik, varians turun, sehingga overfitting berkurang.
        """
        if self.root is None:
            raise ValueError('Call fit before pruning.')
        while self.root.children:
            alpha, node = self._weakest_link(self.root)
            if alpha > ccp_alpha:
                break
            node.children = {}
            node.feature_index = None
            node.threshold = None
            node.information_gain = 0.0
        return self

    def predict(self, X):
        probabilities = self.predict_proba(X)
        class_indices = np.argmax(probabilities, axis=1)

        return self.classes_[class_indices]

    def predict_proba(self, X):
        if self.root is None:
            raise ValueError('Call fit before prediction.')

        columns = self.prepare_features(X)
        probabilities = []

        for row in zip(*columns):
            leaf = self.find_leaf(row, self.root)
            probabilities.append(leaf.probabilities)

        return np.asarray(probabilities).reshape(-1, len(self.classes_))

    def find_leaf(self, row, node):
        if not node.children:
            return node

        value = row[node.feature_index]

        if node.threshold is None:
            branch = value
        else:
            branch = value <= node.threshold

        child = node.children.get(branch)

        # Unseen categories use the current node's class distribution.
        if child is None:
            return node

        return self.find_leaf(row, child)

    def print_tree(self, node=None, depth=0, max_depth=None):
        if self.root is None:
            raise ValueError('Call fit before printing.')

        node = self.root if node is None else node
        prefix = '|   ' * depth

        if not node.children:
            label = self.classes_[np.argmax(node.probabilities)]
            print(f'{prefix}class: {label} (n={node.sample_count})')
            return

        if max_depth is not None and depth >= max_depth:
            print(f'{prefix}...')
            return

        feature = self.feature_names[node.feature_index]

        for branch, child in node.children.items():
            if node.threshold is None:
                condition = f'== {branch!r}'
            else:
                operator = '<=' if branch else '>'
                condition = f'{operator} {node.threshold:.6g}'

            print(f'{prefix}{feature} {condition}')
            self.print_tree(child, depth + 1, max_depth)

    def save(self, path):
        if self.root is None:
            raise ValueError('Call fit before saving.')

        with open(path, 'wb') as file:
            pickle.dump(self, file)

    @staticmethod
    def load(path):
        with open(path, 'rb') as file:
            return pickle.load(file)

    @staticmethod
    def is_missing(value):
        if value is None:
            return True

        try:
            return bool(value != value)
        except TypeError:
            return True

    @staticmethod
    def category_groups(column):
        groups = {}

        for index, value in enumerate(column):
            groups.setdefault(value, []).append(index)

        return {
            value: np.asarray(indices)
            for value, indices in groups.items()
        }

    @staticmethod
    def entropy_from_counts(counts):
        counts = np.asarray(counts, dtype=float)
        totals = counts.sum(axis=-1, keepdims=True)

        probabilities = np.divide(
            counts, totals,
            out=np.zeros_like(counts),
            where=totals > 0,
        )

        log_probabilities = np.log2(
            probabilities,
            out=np.zeros_like(probabilities),
            where=probabilities > 0,
        )

        return -(probabilities * log_probabilities).sum(axis=-1)
