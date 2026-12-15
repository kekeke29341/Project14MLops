"""CLI: local demo, inference check and SageMaker pipeline spec."""
from __future__ import annotations

import argparse
from pathlib import Path

from .pipeline import (
    PipelineConfig,
    load_published_model,
    run_pipeline,
    verify_manifest,
)
from .sagemaker_spec import write_pipeline_spec
from .sensors import simulate_streams, sync_windows
from .storage import LocalObjectStore


def demo_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the local end-to-end pipeline")
    parser.add_argument("--root", default="artifacts/demo_store")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--version", default="v1")
    parser.add_argument("--duration-s", type=float, default=1800.0)
    parser.add_argument("--window-s", type=float, default=10.0)
    args = parser.parse_args(argv)
    store = LocalObjectStore(args.root)
    cfg = PipelineConfig(
        duration_s=args.duration_s,
        window_s=args.window_s,
        seed=args.seed,
        version=args.version,
    )
    result = run_pipeline(store, cfg, verbose=True)
    print("\nheld-out (time-ordered) metrics:")
    for key in ("accuracy", "precision", "recall", "f1", "auroc"):
        print(f"  {key:9s} {result.metrics['test'][key]:.3f}")
    print(f"  windows   {result.n_test} test / {result.n_train} train")
    print(f"manifest checksum ok: {verify_manifest(store, args.version)}")
    print(f"artifacts under: {Path(args.root) / 'models' / args.version}")

    # Show the published model loading back and scoring a fresh stream.
    model, stats = load_published_model(store, args.version)
    readings, faults = simulate_streams(cfg.duration_s, seed=args.seed + 99)
    rows = sync_windows(readings, window_s=cfg.window_s, duration_s=cfg.duration_s, fault_windows=faults)
    probs = model.predict_proba(stats.transform(rows))
    print(f"fresh stream scored: {len(rows)} windows, mean probability {probs.mean():.3f}")
    return 0


def sagemaker_spec_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write the SageMaker pipeline specification JSON")
    parser.add_argument("--out", default="deploy/sagemaker_pipeline.json")
    parser.add_argument("--bucket", default="mlops-sensor-data")
    parser.add_argument("--region", default="ap-northeast-1")
    parser.add_argument("--account-id", default="<ACCOUNT_ID>")
    args = parser.parse_args(argv)
    path = write_pipeline_spec(
        args.out, bucket=args.bucket, region=args.region, account_id=args.account_id
    )
    print(f"wrote {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    import sys

    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "sagemaker-spec":
        return sagemaker_spec_main(argv[1:])
    if argv and argv[0] == "demo":
        return demo_main(argv[1:])
    return demo_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
