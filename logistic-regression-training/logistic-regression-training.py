import numpy as np


def _sigmoid(z):
  z = np.asarray(z, dtype=float)
  return np.where(z >= 0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


def train_logistic_regression(X, y, lr=0.1, steps=500):
  X = np.asarray(X, dtype=float)
  y = np.asarray(y, dtype=float)
  N, D = X.shape

  w = np.zeros(D, dtype=float)
  b = 0.0

  for _ in range(steps):
    z = X @ w + b
    p = _sigmoid(z)

    error = p - y
    dw = (X.T @ error) / N
    db = np.mean(error)

    w -= lr * dw
    b -= lr * db

  return w, float(b)
