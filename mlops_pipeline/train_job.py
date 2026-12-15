"""Training job following the SageMaker training-container contract.

Reads ``train.csv`` / ``test.csv`` from ``SM_CHANNEL_TRAIN`` (or ``--train-dir``)
and writes ``model.json`` and ``metrics.json`` to ``SM_MODEL_DIR`` (or
``--model-dir``).  The same module is used by the local demo and tests.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):  # allow ``python mlops_pipeline/train_job.py``
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from mlops_pipeline.features import FeatureStats
    from mlops_pipeline.io_utils import read_windows_csv
    from mlops_pipeline.metrics import binary_metrics
    from mlops_pipeline.model import LogisticModel
    from mlops_pipeline.pipeline import DEVICE_NAMES, score_with
else:
    from .features import FeatureStats
    from .io_utils import read_windows_csv
    from .metrics import binary_metrics
    from .model import LogisticModel
    from .pipeline import DEVICE_NAMES, score_with


def run_train_job(
    train_dir: str | Path,
    model_dir: str | Path,
    *,
    l2: float = 1e-2,
    learning_rate: float = 0.1,
    steps: int = 800,
    threshold: float = 0.5,
) -> dict:
    train_dir = Path(train_dir)
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    train_rows, _ = read_windows_csv(train_dir / "train.csv")
    test_rows, _ = read_windows_csv(train_dir / "test.csv")
    if not train_rows or not test_rows:
        raise ValueError("train.csv and test.csv must be non-empty")
    for name, rows in (("train", train_rows), ("test", test_rows)):
        missing = sum(1 for row in rows if row.label is None)
        if missing:
            raise ValueError(f"{name}.csv has {missing} unlabelled windows; refusing to train")
        labels = {int(row.label) for row in rows}
        if labels != {0, 1}:
            raise ValueError(
                f"{name}.csv must contain both normal (0) and fault (1) labels; got {sorted(labels)}"
            )
    y_train = np.array([row.label for row in train_rows], dtype=np.float64)
    y_test = np.array([row.label for row in test_rows], dtype=np.float64)
    stats = FeatureStats.fit(train_rows, DEVICE_NAMES)
    x_train = stats.transform(train_rows)
    model = LogisticModel.fit(
        x_train, y_train, input_names=stats.output_names, l2=l2, learning_rate=learning_rate, steps=steps
    )
    metrics = {
        "train": binary_metrics(y_train, score_with(model, stats, train_rows), threshold),
        "test": binary_metrics(y_test, score_with(model, stats, test_rows), threshold),
    }
    (model_dir / "model.json").write_text(
        json.dumps({"model": model.to_dict(), "preprocessing": stats.to_dict()}, indent=2) + "\n",
        encoding="utf-8",
    )
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train logistic model from synced window CSVs")
    parser.add_argument("--train-dir", default=os.environ.get("SM_CHANNEL_TRAIN"))
    parser.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    parser.add_argument("--l2", type=float, default=1e-2)
    parser.add_argument("--steps", type=int, default=800)
    args = parser.parse_args(argv)
    if not args.train_dir:
        parser.error("--train-dir or SM_CHANNEL_TRAIN is required")
    metrics = run_train_job(args.train_dir, args.model_dir, l2=args.l2, steps=args.steps)
    print(json.dumps(metrics["test"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
