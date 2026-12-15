"""End-to-end local pipeline: collect -> store -> sync -> train -> evaluate -> publish."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np

from .features import FeatureStats
from .metrics import binary_metrics
from .model import LogisticModel
from .sensors import (
    DEVICES,
    collect_to_store,
    load_readings,
    simulate_streams,
    sync_windows,
)
from .storage import ObjectStore

DEVICE_NAMES = [name for name, *_ in DEVICES]


@dataclass
class PipelineConfig:
    duration_s: float = 1800.0
    window_s: float = 10.0
    batch_size: int = 200
    train_fraction: float = 0.7
    seed: int = 0
    version: str = "v1"
    l2: float = 1e-2
    learning_rate: float = 0.1
    steps: int = 800


@dataclass
class PipelineResult:
    version: str
    n_windows: int
    n_train: int
    n_test: int
    metrics: dict[str, dict[str, float]]
    raw_keys: list[str]
    model_key: str
    metrics_key: str
    manifest_key: str
    manifest: dict[str, Any] = field(default_factory=dict)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def train_from_windows(rows, *, l2: float, learning_rate: float, steps: int):
    if not rows:
        raise ValueError("no windows to train on")
    y = np.array([row.label if row.label is not None else 0 for row in rows], dtype=np.float64)
    stats = FeatureStats.fit(rows, DEVICE_NAMES)
    x = stats.transform(rows)
    model = LogisticModel.fit(
        x, y, input_names=stats.output_names, l2=l2, learning_rate=learning_rate, steps=steps
    )
    return stats, model


def score_with(model: LogisticModel, stats: FeatureStats, rows) -> np.ndarray:
    return model.predict_proba(stats.transform(rows))


def run_pipeline(store: ObjectStore, config: PipelineConfig | None = None, *, verbose: bool = False) -> PipelineResult:
    cfg = config or PipelineConfig()
    # 1. Simulated devices -> partitioned raw JSONL in object storage.
    readings, fault_windows = simulate_streams(cfg.duration_s, seed=cfg.seed)
    raw_keys = collect_to_store(store, readings, batch_size=cfg.batch_size)
    if verbose:
        print(f"collected {sum(len(v) for v in readings.values())} readings in {len(raw_keys)} raw objects")

    # 2. Read the raw objects back and synchronise the asynchronous devices.
    loaded = load_readings(store)
    rows = sync_windows(loaded, window_s=cfg.window_s, duration_s=cfg.duration_s, fault_windows=fault_windows)
    n_rows = len(rows)
    n_train = int(n_rows * cfg.train_fraction)
    train_rows, test_rows = rows[:n_train], rows[n_train:]
    if verbose:
        print(f"synced {n_rows} windows ({n_train} train / {n_rows - n_train} held-out, time-ordered split)")

    # 3. Fit preprocessing and model on the training split only.
    stats, model = train_from_windows(
        train_rows, l2=cfg.l2, learning_rate=cfg.learning_rate, steps=cfg.steps
    )
    y_train = np.array([row.label for row in train_rows], dtype=np.float64)
    y_test = np.array([row.label for row in test_rows], dtype=np.float64)
    metrics = {
        "train": binary_metrics(y_train, score_with(model, stats, train_rows)),
        "test": binary_metrics(y_test, score_with(model, stats, test_rows)),
    }

    # 4. Publish model, metrics and manifest.
    model_payload = json.dumps(
        {"model": model.to_dict(), "preprocessing": stats.to_dict()}, indent=2
    ).encode("utf-8")
    metrics_payload = json.dumps(metrics, indent=2).encode("utf-8")
    model_key = f"models/{cfg.version}/model.json"
    metrics_key = f"models/{cfg.version}/metrics.json"
    manifest_key = f"models/{cfg.version}/manifest.json"
    manifest = {
        "version": cfg.version,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": asdict(cfg),
        "n_windows": n_rows,
        "n_train": n_train,
        "n_test": n_rows - n_train,
        "raw_source": "raw/",
        "n_raw_objects": len(raw_keys),
        "test_metrics": metrics["test"],
        "artifacts": {
            model_key: _sha256(model_payload),
            metrics_key: _sha256(metrics_payload),
        },
    }
    store.put_bytes(model_key, model_payload)
    store.put_bytes(metrics_key, metrics_payload)
    store.put_bytes(manifest_key, (json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    return PipelineResult(
        version=cfg.version,
        n_windows=n_rows,
        n_train=n_train,
        n_test=n_rows - n_train,
        metrics=metrics,
        raw_keys=raw_keys,
        model_key=model_key,
        metrics_key=metrics_key,
        manifest_key=manifest_key,
        manifest=manifest,
    )


def load_published_model(store: ObjectStore, version: str) -> tuple[LogisticModel, FeatureStats]:
    payload = json.loads(store.get_bytes(f"models/{version}/model.json").decode("utf-8"))
    return LogisticModel.from_dict(payload["model"]), FeatureStats.from_dict(payload["preprocessing"])


def verify_manifest(store: ObjectStore, version: str) -> bool:
    """Check that published artifact checksums still match the manifest."""
    manifest = json.loads(store.get_bytes(f"models/{version}/manifest.json").decode("utf-8"))
    for key, expected in manifest.get("artifacts", {}).items():
        if _sha256(store.get_bytes(key)) != expected:
            return False
    return True
