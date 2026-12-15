"""Simulated multi-device sensor streams and time-window synchronisation.

Three devices (temperature, vibration, current) sample asynchronously at
different rates.  ``collect_to_store`` writes each device's readings as
newline-delimited JSON under a date/hour partitioned prefix, mirroring how
edge collectors usually land raw data in a data lake.  ``load_readings`` reads
them back and ``sync_windows`` aligns all devices onto common time windows.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable

import numpy as np

from .storage import ObjectStore

DEVICES = (
    # name, nominal rate (Hz), base value, noise std, fault shift
    ("temperature", 0.5, 24.0, 0.4, 0.18),
    ("vibration", 4.0, 0.20, 0.03, 0.012),
    ("current", 1.0, 3.0, 0.08, 0.035),
)
SAMPLE_PERIOD_S = {"temperature": 2.0, "vibration": 0.25, "current": 1.0}


@dataclass(frozen=True)
class Reading:
    ts: float  # seconds since stream start
    device: str
    value: float

    def to_json(self) -> str:
        return json.dumps({"ts": round(self.ts, 3), "device": self.device, "value": round(self.value, 5)})


def simulate_streams(
    duration_s: float = 1800.0,
    *,
    seed: int = 0,
    fault_windows: list[tuple[float, float]] | None = None,
) -> tuple[dict[str, list[Reading]], list[tuple[float, float]]]:
    """Generate asynchronous readings and ground-truth fault intervals."""
    rng = np.random.default_rng(seed)
    if fault_windows is None:
        fault_windows = []
        t = 240.0
        while t + 120.0 < duration_s - 60.0:
            length = float(rng.uniform(90.0, 180.0))
            fault_windows.append((t, min(t + length, duration_s - 30.0)))
            t += length + float(rng.uniform(150.0, 260.0))

    def in_fault(ts: float) -> bool:
        return any(lo <= ts < hi for lo, hi in fault_windows)

    readings: dict[str, list[Reading]] = {}
    for name, _hz, base, noise, shift in DEVICES:
        period = SAMPLE_PERIOD_S[name]
        samples: list[Reading] = []
        n = int(duration_s / period)
        for i in range(n):
            # Jittered sampling: devices are not synchronised with each other.
            ts = i * period + float(rng.uniform(0.0, period * 0.4))
            if ts >= duration_s:
                break
            level = base + (shift if in_fault(ts) else 0.0)
            # Slow drift plus measurement noise.
            drift = 0.6 * noise * math.sin(ts / 140.0 + base * 1.7)
            value = float(level + drift + rng.normal(0.0, noise))
            samples.append(Reading(ts=ts, device=name, value=value))
        readings[name] = samples
    return readings, fault_windows


def raw_key(device: str, batch_index: int, *, date: str = "2026-01-01") -> str:
    hour = "00"
    return f"raw/date={date}/hour={hour}/device={device}/part-{batch_index:04d}.jsonl"


def collect_to_store(
    store: ObjectStore,
    readings: dict[str, list[Reading]],
    *,
    batch_size: int = 200,
    date: str = "2026-01-01",
) -> list[str]:
    """Write each device's readings to partitioned JSONL objects; return keys."""
    written: list[str] = []
    for device, samples in readings.items():
        for batch_index, start in enumerate(range(0, len(samples), batch_size)):
            chunk = samples[start : start + batch_size]
            payload = ("\n".join(r.to_json() for r in chunk) + "\n").encode("utf-8")
            key = raw_key(device, batch_index, date=date)
            store.put_bytes(key, payload)
            written.append(key)
    return written


def load_readings(store: ObjectStore, prefix: str = "raw/") -> dict[str, list[Reading]]:
    readings: dict[str, list[Reading]] = {}
    for key in store.list(prefix):
        if not key.endswith(".jsonl"):
            continue
        for line in store.get_bytes(key).decode("utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            readings.setdefault(row["device"], []).append(
                Reading(ts=float(row["ts"]), device=row["device"], value=float(row["value"]))
            )
    for device in readings:
        readings[device].sort(key=lambda r: r.ts)
    return readings


@dataclass
class WindowRow:
    window_start: float
    window_end: float
    features: dict[str, float]
    label: int | None = None


def _stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "count": float(arr.size),
    }


def sync_windows(
    readings: dict[str, list[Reading]],
    *,
    window_s: float = 10.0,
    duration_s: float | None = None,
    fault_windows: Iterable[tuple[float, float]] | None = None,
) -> list[WindowRow]:
    """Bucket asynchronous device readings into common time windows.

    Each window has fixed feature names ``<device>_<stat>``.  A device with no
    reading in a window produces NaN statistics; downstream feature building
    imputes them and adds an explicit missing indicator.
    """
    all_ts = [r.ts for samples in readings.values() for r in samples]
    if not all_ts:
        return []
    end = float(duration_s) if duration_s is not None else float(max(all_ts))
    n_windows = int(math.ceil(end / window_s))
    faults = list(fault_windows) if fault_windows is not None else []

    def bucket(ts: float) -> int:
        return min(int(ts // window_s), n_windows - 1)

    per_device_bins: dict[str, dict[int, list[float]]] = {
        device: {} for device in readings
    }
    for device, samples in readings.items():
        for r in samples:
            per_device_bins[device].setdefault(bucket(r.ts), []).append(r.value)

    rows: list[WindowRow] = []
    for w in range(n_windows):
        lo, hi = w * window_s, (w + 1) * window_s
        features: dict[str, float] = {}
        complete = False
        for device in sorted(per_device_bins):
            values = per_device_bins[device].get(w, [])
            if values:
                complete = True
                for stat, value in _stats(values).items():
                    features[f"{device}_{stat}"] = value
            else:
                for stat in ("mean", "std", "min", "max", "count"):
                    features[f"{device}_{stat}"] = float("nan")
        if not complete:
            continue  # skip empty clock gaps before the first reading
        label = None
        if fault_windows is not None:
            # Window is positive when the majority of its span lies in a fault.
            overlap = 0.0
            for f_lo, f_hi in faults:
                overlap += max(0.0, min(hi, f_hi) - max(lo, f_lo))
            label = int(overlap >= 0.5 * (hi - lo))
        rows.append(WindowRow(window_start=lo, window_end=hi, features=features, label=label))
    return rows


def feature_names(rows: list[WindowRow]) -> list[str]:
    if not rows:
        return []
    return list(rows[0].features.keys())


def synthetic_date_label(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def load_local_readings(root: str | Path) -> dict[str, list[Reading]]:
    """Read every ``*.jsonl`` file under ``root`` into device -> readings."""
    root = Path(root)
    readings: dict[str, list[Reading]] = {}
    for path in sorted(root.rglob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            readings.setdefault(row["device"], []).append(
                Reading(ts=float(row["ts"]), device=row["device"], value=float(row["value"]))
            )
    for device in readings:
        readings[device].sort(key=lambda r: r.ts)
    return readings
