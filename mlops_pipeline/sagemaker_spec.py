"""SageMaker Pipeline definition as a JSON-serialisable specification.

``build_pipeline_spec`` produces the steps (Processing -> Training -> Register
model) with placeholders for account-specific container images and the
execution role.  The local demo and CI do not need an AWS account; the
resulting JSON documents exactly which scripts and S3 URIs a real SageMaker
Pipeline would use, and ``create_pipeline`` (optional, requires the
``sagemaker`` SDK) materialises the same steps through the SDK.
"""
from __future__ import annotations

import json
from pathlib import Path


def build_pipeline_spec(
    *,
    bucket: str = "mlops-sensor-data",
    region: str = "ap-northeast-1",
    account_id: str = "<ACCOUNT_ID>",
    role_arn: str | None = None,
    pipeline_name: str = "sensor-fault-pipeline",
    processing_image: str | None = None,
    training_image: str | None = None,
    instance_type: str = "ml.m5.large",
) -> dict:
    role = role_arn or f"arn:aws:iam::{account_id}:role/SageMakerExecutionRole"
    processing_image = processing_image or (
        f"{account_id}.dkr.ecr.{region}.amazonaws.com/sagemaker-scikit-learn:1.2-1-cpu-py3"
    )
    training_image = training_image or processing_image
    raw_uri = f"s3://{bucket}/raw/"
    labels_uri = f"s3://{bucket}/labels/labels.json"
    feature_uri = f"s3://{bucket}/features/"
    model_uri = f"s3://{bucket}/models/"

    return {
        "pipeline_name": pipeline_name,
        "region": region,
        "role_arn": role,
        "parameters": {
            "WindowSeconds": {"type": "Float", "default": 10.0},
            "TrainFraction": {"type": "Float", "default": 0.7},
            "ModelVersion": {"type": "String", "default": "v1"},
        },
        "steps": [
            {
                "name": "SyncAndFeatures",
                "type": "ProcessingStep",
                "image_uri": processing_image,
                "instance_type": instance_type,
                "entrypoint": "python -m mlops_pipeline.feature_job",
                "arguments": [
                    "--raw-dir", "/opt/ml/processing/input/raw",
                    "--labels-json", "/opt/ml/processing/input/labels/labels.json",
                    "--out-dir", "/opt/ml/processing/output",
                    "--window-s", "10.0",
                ],
                "inputs": [
                    {"source": raw_uri, "destination": "/opt/ml/processing/input/raw"},
                    {"source": labels_uri, "destination": "/opt/ml/processing/input/labels/labels.json"},
                ],
                "outputs": [
                    {"source": "/opt/ml/processing/output", "destination": feature_uri},
                ],
            },
            {
                "name": "TrainFaultClassifier",
                "type": "TrainingStep",
                "depends_on": ["SyncAndFeatures"],
                "image_uri": training_image,
                "instance_type": instance_type,
                "entrypoint": "python -m mlops_pipeline.train_job",
                "hyperparameters": {"l2": "0.01", "steps": "800"},
                "environment": {
                    "SM_CHANNEL_TRAIN": "/opt/ml/input/data/train",
                    "SM_MODEL_DIR": "/opt/ml/model",
                },
                "inputs": [
                    {"channel": "train", "source": feature_uri},
                ],
                "outputs": [
                    {"source": "/opt/ml/model", "destination": f"{model_uri}{{ModelVersion}}/"},
                ],
            },
            {
                "name": "RegisterModel",
                "type": "ModelStep",
                "depends_on": ["TrainFaultClassifier"],
                "model_package_group_name": "sensor-fault-classifier",
                "model_data": f"{model_uri}{{ModelVersion}}/",
                "inference_entrypoint": "python -m mlops_pipeline.train_job",
            },
        ],
        "artifacts": {
            "raw_prefix": "raw/",
            "features_prefix": "features/",
            "models_prefix": "models/",
        },
    }


def write_pipeline_spec(path: str | Path, **kwargs) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(build_pipeline_spec(**kwargs), indent=2) + "\n", encoding="utf-8")
    return path


def create_pipeline(spec: dict):
    """Build a ``sagemaker.workflow.pipeline.Pipeline`` with the processing step.

    Requires the optional ``sagemaker`` SDK and real AWS configuration; this
    function is not exercised by the unit tests.  Only the ProcessingStep is
    materialised here because training/model steps need an account-specific
    container image; their structure is fully described in the JSON spec and
    in ``deploy/README.md``.
    """
    try:
        from sagemaker.processing import ProcessingInput, ProcessingOutput, ScriptProcessor
        from sagemaker.workflow.pipeline import Pipeline
        from sagemaker.workflow.steps import ProcessingStep, TrainingStep
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("pip install 'sagemaker>=2.200' to create the pipeline in AWS") from exc
    steps_spec = {step["name"]: step for step in spec["steps"]}
    proc_spec = steps_spec["SyncAndFeatures"]
    processor = ScriptProcessor(
        image_uri=proc_spec["image_uri"],
        role=spec["role_arn"],
        instance_count=1,
        instance_type=proc_spec["instance_type"],
        command=["python"],
    )
    processing = ProcessingStep(
        name=proc_spec["name"],
        processor=processor,
        code="mlops_pipeline/feature_job.py",
        inputs=[
            ProcessingInput(source=item["source"], destination=item["destination"])
            for item in proc_spec["inputs"]
        ],
        outputs=[
            ProcessingOutput(source=item["source"], destination=item["destination"])
            for item in proc_spec["outputs"]
        ],
    )
    return Pipeline(name=spec["pipeline_name"], steps=[processing])
