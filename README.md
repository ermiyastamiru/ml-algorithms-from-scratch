# ML Algorithms from Scratch

Core machine-learning algorithms implemented with **NumPy only**, so the math is visible, and verified against **scikit-learn** with unit tests.

| Algorithm | Key idea | Verified against |
|---|---|---|
| Linear / Ridge regression | closed-form normal equations with L2 penalty | sklearn Ridge coefficients |
| Logistic regression | sigmoid + cross-entropy, batch gradient descent | >97% accuracy on breast-cancer data |
| k-Nearest Neighbours | vectorized distances + majority vote | >95% on Iris |
| K-means | k-means++ init, Lloyd iterations | recovers 3 synthetic blobs |
| PCA | SVD of the centred data matrix | sklearn explained-variance ratios |

## Usage
```python
import numpy as np
from mlscratch import KMeans, PCA

X = np.random.randn(500, 4)
labels = KMeans(k=3).fit(X).predict(X)
X2 = PCA(2).fit(X).transform(X)
```

## Tests
```bash
pip install -r requirements.txt
pytest -q
```

## Next
- [ ] Decision tree and random forest
- [ ] Gaussian Naive Bayes
- [ ] A tiny autograd engine + MLP
