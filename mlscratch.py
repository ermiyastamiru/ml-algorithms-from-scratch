"""Classic ML algorithms implemented with NumPy only."""
import numpy as np


class LinearRegression:
    """Ordinary least squares with optional L2 (ridge) penalty, solved in closed form."""

    def __init__(self, alpha=0.0):
        self.alpha = alpha

    def fit(self, X, y):
        Xb = np.c_[np.ones(len(X)), X]
        reg = self.alpha * np.eye(Xb.shape[1])
        reg[0, 0] = 0  # don't penalize the intercept
        w = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y)
        self.intercept_, self.coef_ = w[0], w[1:]
        return self

    def predict(self, X):
        return X @ self.coef_ + self.intercept_


class LogisticRegression:
    """Binary logistic regression trained with batch gradient descent."""

    def __init__(self, lr=0.1, epochs=2000, l2=0.0):
        self.lr, self.epochs, self.l2 = lr, epochs, l2

    @staticmethod
    def _sigmoid(z):
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def fit(self, X, y):
        n, d = X.shape
        self.coef_, self.intercept_ = np.zeros(d), 0.0
        for _ in range(self.epochs):
            p = self._sigmoid(X @ self.coef_ + self.intercept_)
            grad_w = X.T @ (p - y) / n + self.l2 * self.coef_
            grad_b = np.mean(p - y)
            self.coef_ -= self.lr * grad_w
            self.intercept_ -= self.lr * grad_b
        return self

    def predict_proba(self, X):
        return self._sigmoid(X @ self.coef_ + self.intercept_)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


class KNNClassifier:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X, self.y = np.asarray(X), np.asarray(y)
        return self

    def predict(self, X):
        d = ((X[:, None, :] - self.X[None, :, :]) ** 2).sum(-1)  # squared distances
        nn = np.argsort(d, axis=1)[:, : self.k]
        return np.array([np.bincount(row).argmax() for row in self.y[nn]])


class KMeans:
    """K-means with k-means++ initialization."""

    def __init__(self, k=3, iters=100, seed=0):
        self.k, self.iters, self.rng = k, iters, np.random.default_rng(seed)

    def _init(self, X):
        centers = [X[self.rng.integers(len(X))]]
        for _ in range(1, self.k):
            d = np.min(((X[:, None] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
            centers.append(X[self.rng.choice(len(X), p=d / d.sum())])
        return np.array(centers)

    def fit(self, X):
        self.centers_ = self._init(X)
        for _ in range(self.iters):
            labels = self.predict(X)
            new = np.array([X[labels == j].mean(0) if np.any(labels == j) else self.centers_[j] for j in range(self.k)])
            if np.allclose(new, self.centers_):
                break
            self.centers_ = new
        self.inertia_ = float(((X - self.centers_[self.predict(X)]) ** 2).sum())
        return self

    def predict(self, X):
        return ((X[:, None] - self.centers_[None]) ** 2).sum(-1).argmin(1)


class PCA:
    def __init__(self, n_components=2):
        self.n = n_components

    def fit(self, X):
        self.mean_ = X.mean(0)
        _, s, vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        self.components_ = vt[: self.n]
        self.explained_variance_ratio_ = (s**2 / (s**2).sum())[: self.n]
        return self

    def transform(self, X):
        return (X - self.mean_) @ self.components_.T
