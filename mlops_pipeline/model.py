"""Class-weighted logistic regression with an explicit NumPy implementation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


@dataclass
class LogisticModel:
    weights: np.ndarray
    bias: float
    input_names: list[str]

    @classmethod
    def fit(
        cls,
        x: np.ndarray,
        y: np.ndarray,
        *,
        input_names: list[str],
        l2: float = 1e-2,
        learning_rate: float = 0.1,
        steps: int = 800,
    ) -> "LogisticModel":
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n, d = x.shape
        pos = float(y.sum())
        neg = float(n - pos)
        weights = np.where(y > 0.5, neg / max(pos, 1.0), 1.0)
        weights /= weights.sum()

        theta = np.zeros(d + 1)
        m = np.zeros(d + 1)
        v = np.zeros(d + 1)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for step in range(1, steps + 1):
            w, b = theta[:-1], theta[-1]
            prob = _sigmoid(x @ w + b)
            g = weights * (prob - y)
            grad = np.concatenate([x.T @ g + l2 * w, [float(g.sum())]])
            m = beta1 * m + (1.0 - beta1) * grad
            v = beta2 * v + (1.0 - beta2) * grad**2
            m_hat = m / (1.0 - beta1**step)
            v_hat = v / (1.0 - beta2**step)
            theta -= learning_rate * m_hat / (np.sqrt(v_hat) + eps)
        return cls(weights=theta[:-1], bias=float(theta[-1]), input_names=list(input_names))

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        return _sigmoid(x @ self.weights + self.bias)

    def predict(self, x: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(x) >= threshold).astype(np.int64)

    def to_dict(self) -> dict:
        return {
            "type": "logistic_regression",
            "input_names": self.input_names,
            "weights": self.weights.tolist(),
            "bias": float(self.bias),
            "threshold": 0.5,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LogisticModel":
        if data.get("type") != "logistic_regression":
            raise ValueError("unsupported model type")
        return cls(
            weights=np.asarray(data["weights"], dtype=np.float64),
            bias=float(data["bias"]),
            input_names=list(data["input_names"]),
        )
