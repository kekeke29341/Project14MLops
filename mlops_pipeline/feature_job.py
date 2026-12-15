"""Feature-sync job: raw device JSONL -> time-aligned train/test CSVs.

Runs locally or as a SageMaker Processing job:

    python -m mlops_pipeline.feature_job \
        --raw-dir /opt/ml/processing/input/raw \
        --labels-json /opt/ml/processing/input/labels.json \
        --out-dir /opt/ml/processing/output \
        --window-s 10
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .features import base_feature_names
from .io_utils import write_windows_csv
from .sensors import load_local_readings, sync_windows


def run_feature_job(raw_dir: str | Path, out_dir: str | Path, *, window_s: float = 10.0, labels_json: str | Path | None = None, train_fraction: float = 0.7) -> dict:
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    readings = load_local_readings(raw_dir)
    fault_windows = None
    if labels_json is not None and Path(labels_json).exists():
        fault_windows = [tuple(x) for x in json.loads(Path(labels_json).read_text(encoding="utf-8"))]
    max_ts = max((r.ts for samples in readings.values() for r in samples), default=0.0)
    duration_s = max_ts + 1.0 if max_ts > 0 else None
    rows = sync_windows(readings, window_s=window_s, duration_s=duration_s, fault_windows=fault_windows)
    n_train = int(len(rows) * train_fraction)
    names = base_feature_names(list(readings.keys()))
    write_windows_csv(out_dir / "train.csv", rows[:n_train], names)
    write_windows_csv(out_dir / "test.csv", rows[n_train:], names)
    summary = {
        "n_windows": len(rows),
        "n_train": n_train,
        "n_test": len(rows) - n_train,
        "features": names,
    }
    (out_dir / "feature_job_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Synchronise multi-device readings into train/test CSVs")
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--labels-json", default=None)
    parser.add_argument("--window-s", type=float, default=10.0)
    parser.add_argument("--train-fraction", type=float, default=0.7)
    args = parser.parse_args(argv)
    summary = run_feature_job(
        args.raw_dir,
        args.out_dir,
        window_s=args.window_s,
        labels_json=args.labels_json,
        train_fraction=args.train_fraction,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
