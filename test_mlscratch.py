"""Check each implementation against scikit-learn.  Run: pytest -q"""
import numpy as np
from sklearn import datasets, decomposition, linear_model
from sklearn.preprocessing import StandardScaler

import mlscratch as ms


def test_linear_regression_matches_sklearn():
    X, y = datasets.make_regression(200, 5, noise=10, random_state=0)
    ours = ms.LinearRegression(alpha=1.0).fit(X, y)
    ref = linear_model.Ridge(alpha=1.0).fit(X, y)
    assert np.allclose(ours.coef_, ref.coef_, atol=1e-6)


def test_logistic_regression_accuracy():
    X, y = datasets.load_breast_cancer(return_X_y=True)
    X = StandardScaler().fit_transform(X)
    acc = (ms.LogisticRegression(lr=0.5, epochs=3000).fit(X, y).predict(X) == y).mean()
    assert acc > 0.97


def test_knn():
    X, y = datasets.load_iris(return_X_y=True)
    assert (ms.KNNClassifier(k=5).fit(X, y).predict(X) == y).mean() > 0.95


def test_kmeans_finds_blobs():
    X, _ = datasets.make_blobs(300, centers=3, cluster_std=0.5, random_state=0)
    km = ms.KMeans(k=3).fit(X)
    assert len(np.unique(km.predict(X))) == 3


def test_pca_matches_sklearn():
    X, _ = datasets.load_iris(return_X_y=True)
    ours = ms.PCA(2).fit(X)
    ref = decomposition.PCA(2).fit(X)
    assert np.allclose(ours.explained_variance_ratio_, ref.explained_variance_ratio_, atol=1e-6)
