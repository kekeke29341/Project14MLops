"""Object storage abstraction with local-filesystem and Amazon S3 backends.

The pipeline only talks to ``ObjectStore``.  The local backend is used by the
demo and the tests; ``S3ObjectStore`` speaks the same interface with
``put_object`` / ``get_object`` / ``list_objects_v2`` from boto3.
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import Protocol


class ObjectStore(Protocol):
    def put_bytes(self, key: str, data: bytes) -> None: ...
    def get_bytes(self, key: str) -> bytes: ...
    def list(self, prefix: str = "") -> list[str]: ...
    def exists(self, key: str) -> bool: ...


class LocalObjectStore:
    """Filesystem-backed store rooted at ``root`` (keys are relative POSIX paths)."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        key = key.lstrip("/")
        path = (self.root / key).resolve()
        if self.root.resolve() not in path.parents and path != self.root.resolve():
            raise ValueError(f"key escapes store root: {key!r}")
        return path

    def put_bytes(self, key: str, data: bytes) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(path)

    def get_bytes(self, key: str) -> bytes:
        path = self._path(key)
        if not path.is_file():
            raise KeyError(key)
        return path.read_bytes()

    def list(self, prefix: str = "") -> list[str]:
        prefix = prefix.lstrip("/")
        keys: list[str] = []
        for path in self.root.rglob("*"):
            if not path.is_file() or path.suffix == ".tmp":
                continue
            rel = path.relative_to(self.root).as_posix()
            if rel.startswith(prefix):
                keys.append(rel)
        return sorted(keys)

    def exists(self, key: str) -> bool:
        try:
            return self._path(key).is_file()
        except ValueError:
            return False


class S3ObjectStore:
    """Amazon S3 backend using boto3 (inject a client for tests)."""

    def __init__(self, bucket: str, *, prefix: str = "", client=None) -> None:
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        if client is None:
            try:
                import boto3  # type: ignore[import-not-found]
            except ImportError as exc:  # pragma: no cover - dependency hint
                raise RuntimeError("boto3 is required for S3ObjectStore: pip install boto3") from exc
            client = boto3.client("s3")
        self.client = client

    def _key(self, key: str) -> str:
        key = key.lstrip("/")
        return f"{self.prefix}/{key}" if self.prefix else key

    def put_bytes(self, key: str, data: bytes) -> None:
        self.client.put_object(Bucket=self.bucket, Key=self._key(key), Body=data)

    def get_bytes(self, key: str) -> bytes:
        response = self.client.get_object(Bucket=self.bucket, Key=self._key(key))
        body = response["Body"]
        return body.read() if hasattr(body, "read") else bytes(body)

    def list(self, prefix: str = "") -> list[str]:
        full_prefix = self._key(prefix)
        strip = len(self.prefix) + 1 if self.prefix else 0
        keys: list[str] = []
        token = None
        while True:
            kwargs = {
                "Bucket": self.bucket,
                "Prefix": full_prefix,
                "MaxKeys": 1000,
            }
            if token:
                kwargs["ContinuationToken"] = token
            response = self.client.list_objects_v2(**kwargs)
            for item in response.get("Contents", []):
                key = item["Key"]
                keys.append(key[strip:] if strip else key)
            if not response.get("IsTruncated"):
                break
            token = response.get("NextContinuationToken")
        return sorted(keys)

    def exists(self, key: str) -> bool:
        return self._key(key) in [self._key(k) for k in self.list(key)]
