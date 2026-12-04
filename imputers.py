import numpy as np  # noqa: F401
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler

KNN_NEIGHBORS = 5

class ScaledKNNImputer:
    """Standardise -> KNN impute -> back to original units."""

    def __init__(self, n_neighbors=5):
        self.n_neighbors = n_neighbors

    def fit(self, X):
        self.sc = StandardScaler().fit(X)
        self.knn = KNNImputer(n_neighbors=self.n_neighbors,
                              weights="distance").fit(self.sc.transform(X))
        return self

    def transform(self, X):
        return self.sc.inverse_transform(self.knn.transform(self.sc.transform(X)))


def make_imputer(strategy):
    if strategy == "mean":
        return SimpleImputer(strategy="mean")
