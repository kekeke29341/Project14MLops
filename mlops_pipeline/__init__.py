"""Reference MLOps pipeline: multi-device collection, S3-style storage, training, SageMaker contracts."""

from .features import FeatureStats
from .model import LogisticModel
from .pipeline import (
    DEVICE_NAMES,
    PipelineConfig,
    PipelineResult,
    load_published_model,
    run_pipeline,
    verify_manifest,
)
from .sagemaker_spec import build_pipeline_spec, write_pipeline_spec
from .sensors import Reading, collect_to_store, load_readings, simulate_streams, sync_windows
from .storage import LocalObjectStore, ObjectStore, S3ObjectStore

__all__ = [
    "DEVICE_NAMES",
    "FeatureStats",
    "LocalObjectStore",
    "LogisticModel",
    "ObjectStore",
    "PipelineConfig",
    "PipelineResult",
    "Reading",
    "S3ObjectStore",
    "build_pipeline_spec",
    "collect_to_store",
    "load_published_model",
    "load_readings",
    "run_pipeline",
    "simulate_streams",
    "sync_windows",
    "verify_manifest",
    "write_pipeline_spec",
]
