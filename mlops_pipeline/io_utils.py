"""CSV and JSON helpers for passing synced windows between pipeline stages."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from .sensors import Reading, WindowRow


def write_readings_jsonl(path: str | Path, samples: list[Reading]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for reading in samples:
            fh.write(reading.to_json() + "\n")


def read_readings_jsonl(path: str | Path) -> list[Reading]:
    out: list[Reading] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        out.append(Reading(ts=float(row["ts"]), device=row["device"], value=float(row["value"])))
    return out


def write_windows_csv(path: str | Path, rows: list[WindowRow], feature_names: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ["window_start", "window_end", "label", *feature_names]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for row in rows:
            values = []
            for name in feature_names:
                value = row.features.get(name, float("nan"))
                values.append("" if value != value else repr(float(value)))
            writer.writerow([repr(row.window_start), repr(row.window_end), "" if row.label is None else int(row.label), *values])
    (path.parent / (path.stem + ".schema.json")).write_text(
        json.dumps({"feature_names": feature_names}, indent=2) + "\n", encoding="utf-8"
    )


def read_windows_csv(path: str | Path) -> tuple[list[WindowRow], list[str]]:
    path = Path(path)
    schema_path = path.parent / (path.stem + ".schema.json")
    if schema_path.exists():
        names = json.loads(schema_path.read_text(encoding="utf-8"))["feature_names"]
    else:
        with path.open(encoding="utf-8", newline="") as fh:
            header = next(csv.reader(fh))
        names = header[3:]
    rows: list[WindowRow] = []
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for record in reader:
            features = {}
            for name in names:
                raw = record[name]
                features[name] = float("nan") if raw == "" else float(raw)
            label_raw = record["label"]
            rows.append(
                WindowRow(
                    window_start=float(record["window_start"]),
                    window_end=float(record["window_end"]),
                    features=features,
                    label=None if label_raw == "" else int(label_raw),
                )
            )
    return rows, names
