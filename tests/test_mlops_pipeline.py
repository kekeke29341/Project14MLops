import io
import json

import numpy as np
import pytest

from mlops_pipeline.features import FeatureStats, base_feature_names
from mlops_pipeline.io_utils import write_readings_jsonl
from mlops_pipeline.metrics import binary_metrics
from mlops_pipeline.model import LogisticModel
from mlops_pipeline.pipeline import (
    DEVICE_NAMES,
    PipelineConfig,
    load_published_model,
    run_pipeline,
    verify_manifest,
)
from mlops_pipeline.sagemaker_spec import build_pipeline_spec, write_pipeline_spec
from mlops_pipeline.storage import LocalObjectStore, S3ObjectStore
from mlops_pipeline.sensors import (
    Reading,
    collect_to_store,
    load_local_readings,
    load_readings,
    simulate_streams,
    sync_windows,
)
from mlops_pipeline.feature_job import run_feature_job
from mlops_pipeline.train_job import run_train_job


class FakeBody:
    def __init__(self, data: bytes):
        self._data = data

    def read(self) -> bytes:
        return self._data


class FakeS3Client:
    def __init__(self):
        self.objects = {}
        self.put_calls = []

    def put_object(self, Bucket, Key, Body):
        self.objects[(Bucket, Key)] = Body
        self.put_calls.append((Bucket, Key))

    def get_object(self, Bucket, Key):
        return {"Body": FakeBody(self.objects[(Bucket, Key)])}

    def list_objects_v2(self, Bucket, Prefix="", MaxKeys=1000, ContinuationToken=None):
        keys = sorted(k for (b, k) in self.objects if b == Bucket and k.startswith(Prefix))
        start = int(ContinuationToken or 0)
        page = keys[start : start + 2]
        truncated = start + 2 < len(keys)
        result = {"Contents": [{"Key": k} for k in page], "IsTruncated": truncated}
        if truncated:
            result["NextContinuationToken"] = str(start + 2)
        return result


def test_local_object_store_roundtrip_and_guard(tmp_path):
    store = LocalObjectStore(tmp_path / "store")
    store.put_bytes("raw/a.jsonl", b"hello")
    store.put_bytes("models/v1/model.json", b"{}")
    assert store.get_bytes("raw/a.jsonl") == b"hello"
    assert store.list("raw/") == ["raw/a.jsonl"]
    assert store.list() == ["models/v1/model.json", "raw/a.jsonl"]
    assert store.exists("models/v1/model.json")
    assert not store.exists("missing")
    with pytest.raises(ValueError):
        store.put_bytes("../escape.txt", b"x")
    with pytest.raises(KeyError):
        store.get_bytes("missing")


def test_s3_object_store_roundtrip_with_prefix_and_pagination():
    client = FakeS3Client()
    store = S3ObjectStore("bucket", prefix="exp1", client=client)
    for i in range(5):
        store.put_bytes(f"raw/file{i}.jsonl", f"data{i}".encode())
    assert store.get_bytes("raw/file0.jsonl") == b"data0"
    assert client.put_calls[0] == ("bucket", "exp1/raw/file0.jsonl")
    keys = store.list("raw/")
    assert keys == [f"raw/file{i}.jsonl" for i in range(5)]
    assert store.exists("raw/file4.jsonl")
    assert not store.exists("raw/file9.jsonl")


def test_simulate_collect_and_load_roundtrip(tmp_path):
    readings, faults = simulate_streams(120.0, seed=0)
    assert len(faults) >= 0
    assert set(readings) == set(DEVICE_NAMES)
    assert all(len(samples) > 0 for samples in readings.values())
    # Determinism
    again, faults2 = simulate_streams(120.0, seed=0)
    assert faults == faults2
    assert readings["temperature"][0].ts == again["temperature"][0].ts

    store = LocalObjectStore(tmp_path / "store")
    keys = collect_to_store(store, readings, batch_size=50)
    assert all(key.startswith("raw/date=2026-01-01/hour=00/device=") for key in keys)
    loaded = load_readings(store)
    assert set(loaded) == set(DEVICE_NAMES)
    assert len(loaded["vibration"]) == len(readings["vibration"])


def test_sync_windows_aligns_devices_and_labels():
    readings = {
        "temperature": [Reading(0.2, "temperature", 24.0), Reading(11.5, "temperature", 24.5)],
        "vibration": [Reading(0.1, "vibration", 0.20), Reading(0.2, "vibration", 0.22)],
        "current": [Reading(0.3, "current", 3.0)],
    }
    rows = sync_windows(readings, window_s=10.0, duration_s=20.0, fault_windows=[(10.0, 20.0)])
    assert len(rows) == 2
    assert rows[0].window_start == 0.0 and rows[0].window_end == 10.0
    assert rows[0].label == 0 and rows[1].label == 1
    assert rows[0].features["temperature_mean"] == pytest.approx(24.0)
    assert np.isnan(rows[1].features["vibration_mean"])  # no vibration reading in window 1
    stats = FeatureStats.fit(rows[:1], DEVICE_NAMES)
    z = stats.transform(rows)
    assert z.shape == (2, len(stats.output_names))
    # missing indicator for vibration is set in window 1 only
    names = stats.output_names
    assert z[0, names.index("vibration_missing")] == 0.0
    assert z[1, names.index("vibration_missing")] == 1.0


def test_feature_job_and_train_job_contract(tmp_path):
    readings, faults = simulate_streams(900.0, seed=2)
    raw_dir = tmp_path / "raw"
    for device, samples in readings.items():
        write_readings_jsonl(raw_dir / f"device={device}" / "part-0000.jsonl", samples)
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(json.dumps(faults), encoding="utf-8")

    out_dir = tmp_path / "features"
    summary = run_feature_job(raw_dir, out_dir, window_s=10.0, labels_json=labels_path)
    assert summary["n_windows"] > 20
    assert (out_dir / "train.csv").exists() and (out_dir / "test.csv").exists()
    assert len(load_local_readings(raw_dir)["current"]) == len(readings["current"])

    model_dir = tmp_path / "model"
    metrics = run_train_job(out_dir, model_dir, steps=400)
    assert (model_dir / "model.json").exists()
    assert (model_dir / "metrics.json").exists()
    assert metrics["test"]["auroc"] > 0.7
    payload = json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
    assert payload["model"]["type"] == "logistic_regression"


def test_logistic_model_and_metrics():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 2))
    y = (x[:, 0] - 0.5 * x[:, 1] > 0).astype(float)
    model = LogisticModel.fit(x, y, input_names=["a", "b"], steps=500)
    probs = model.predict_proba(x)
    metrics = binary_metrics(y, probs)
    assert metrics["accuracy"] > 0.9 and metrics["auroc"] > 0.95
    restored = LogisticModel.from_dict(model.to_dict())
    np.testing.assert_allclose(restored.predict_proba(x), probs)


def test_pipeline_end_to_end_with_local_store(tmp_path):
    store = LocalObjectStore(tmp_path / "store")
    cfg = PipelineConfig(duration_s=1200.0, window_s=10.0, seed=0, version="v-test")
    result = run_pipeline(store, cfg)
    assert result.n_train + result.n_test == result.n_windows
    assert result.n_windows > 30
    assert result.n_test > 0
    assert result.metrics["test"]["auroc"] > 0.75
    assert verify_manifest(store, "v-test")
    assert store.exists("models/v-test/model.json")
    model, stats = load_published_model(store, "v-test")
    assert len(model.weights) == len(stats.output_names)
    # Tampering with an artifact breaks the manifest check.
    store.put_bytes(result.model_key, store.get_bytes(result.model_key) + b" ")
    assert not verify_manifest(store, "v-test")


def test_sagemaker_spec_and_cli(tmp_path):
    spec = build_pipeline_spec(bucket="my-bucket", account_id="123456789012")
    assert spec["pipeline_name"] == "sensor-fault-pipeline"
    names = [step["name"] for step in spec["steps"]]
    assert names == ["SyncAndFeatures", "TrainFaultClassifier", "RegisterModel"]
    proc, train, register = spec["steps"]
    assert proc["type"] == "ProcessingStep" and train["type"] == "TrainingStep"
    assert train["depends_on"] == ["SyncAndFeatures"]
    assert "s3://my-bucket/raw/" in [inp["source"] for inp in proc["inputs"]]
    assert register["depends_on"] == ["TrainFaultClassifier"]
    assert "123456789012" in spec["role_arn"]
    out = write_pipeline_spec(tmp_path / "pipeline.json", bucket="b")
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["steps"][0]["name"] == "SyncAndFeatures"


def test_feature_job_requires_labels_and_runs_as_script(tmp_path):
    import subprocess
    import sys

    readings, faults = simulate_streams(120.0, seed=0)
    raw_dir = tmp_path / "raw"
    for device, samples in readings.items():
        write_readings_jsonl(raw_dir / f"device={device}" / "part-0000.jsonl", samples)
    with pytest.raises(ValueError):
        run_feature_job(raw_dir, tmp_path / "out", labels_json=None)
    with pytest.raises(FileNotFoundError):
        run_feature_job(raw_dir, tmp_path / "out", labels_json=tmp_path / "missing.json")
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps(faults), encoding="utf-8")
    script = subprocess.run(
        [sys.executable, "mlops_pipeline/feature_job.py", "--help"],
        capture_output=True, text=True, cwd=str(__import__("pathlib").Path(__file__).resolve().parents[1]),
    )
    assert script.returncode == 0
    train_script = subprocess.run(
        [sys.executable, "mlops_pipeline/train_job.py", "--help"],
        capture_output=True, text=True, cwd=str(__import__("pathlib").Path(__file__).resolve().parents[1]),
    )
    assert train_script.returncode == 0
    # Training refuses a CSV whose labels are all zero / missing.
    out_dir = tmp_path / "feat"
    run_feature_job(raw_dir, out_dir, labels_json=labels)
    train_csv = out_dir / "train.csv"
    header, *rows = train_csv.read_text(encoding="utf-8").splitlines()
    label_idx = header.split(",").index("label")
    for i, line in enumerate(rows):
        cols = line.split(",")
        cols[label_idx] = "0"
        rows[i] = ",".join(cols)
    train_csv.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        run_train_job(out_dir, tmp_path / "model", steps=10)
