"""Feature matrix construction and train-only standardisation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .sensors import WindowRow

STATS = ("mean", "std", "min", "max", "count")


def base_feature_names(devices: list[str]) -> list[str]:
    return [f"{device}_{stat}" for device in sorted(devices) for stat in STATS]


def missing_indicator_names(devices: list[str]) -> list[str]:
    return [f"{device}_missing" for device in sorted(devices)]


@dataclass
class FeatureStats:
    """Standardisation statistics fitted on the training split only."""

    feature_names: list[str]
    mean: np.ndarray
    std: np.ndarray
    devices: list[str]

    @property
    def output_names(self) -> list[str]:
        return [*self.feature_names, *missing_indicator_names(self.devices)]

    @classmethod
    def fit(cls, rows: list[WindowRow], devices: list[str]) -> "FeatureStats":
        names = base_feature_names(devices)
        raw = np.array([[row.features.get(name, float("nan")) for name in names] for row in rows], dtype=np.float64)
        mean = np.zeros(len(names))
        std = np.ones(len(names))
        for j in range(len(names)):
            col = raw[:, j]
            finite = col[np.isfinite(col)]
            if finite.size:
                mean[j] = float(finite.mean())
                sd = float(finite.std())
                std[j] = sd if sd > 1e-8 else 1.0
        return cls(feature_names=names, mean=mean, std=std, devices=sorted(devices))

    def transform(self, rows: list[WindowRow]) -> np.ndarray:
        raw = np.array(
            [[row.features.get(name, float("nan")) for name in self.feature_names] for row in rows],
            dtype=np.float64,
        )
        missing = ~np.isfinite(raw)
        z = (raw - self.mean[None, :]) / self.std[None, :]
        z = np.where(missing, 0.0, z)
        indicators = []
        for device in self.devices:
            cols = [i for i, name in enumerate(self.feature_names) if name.startswith(f"{device}_")]
            indicators.append(missing[:, cols].any(axis=1).astype(np.float64))
        if indicators:
            z = np.hstack([z, np.column_stack(indicators)])
        return z

    def to_dict(self) -> dict:
        return {
            "feature_names": self.feature_names,
            "output_names": self.output_names,
            "devices": self.devices,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FeatureStats":
        return cls(
            feature_names=list(data["feature_names"]),
            mean=np.asarray(data["mean"], dtype=np.float64),
            std=np.asarray(data["std"], dtype=np.float64),
            devices=list(data["devices"]),
        )
