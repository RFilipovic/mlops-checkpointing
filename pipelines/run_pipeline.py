"""Compile the pipeline and (optionally) submit a run.

python -m pipelines.run_pipeline --compile-only
python -m pipelines.run_pipeline --host http://localhost:8080 --epochs 10
"""

from __future__ import annotations

import argparse
from pathlib import Path

from kfp import compiler

from pipelines.pipeline import ckpt_pipeline

PACKAGE = Path(__file__).with_name("pipeline.yaml")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="http://localhost:8080", help="KFP API (make port-forward)")
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--experiment", default="mlops-ckpt")
    ap.add_argument("--dataset", default="cifar10", choices=["cifar10", "mnist", "fake"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--ckpt-every-n-steps", type=int, default=100)
    ap.add_argument("--no-ckpt", action="store_true", help="baseline run without checkpointing")
    ap.add_argument("--max-steps-per-epoch", type=int, default=0)
    a = ap.parse_args()

    compiler.Compiler().compile(ckpt_pipeline, str(PACKAGE))
    print(f"compiled {PACKAGE}")
    if a.compile_only:
        return

    import kfp

    client = kfp.Client(host=a.host)
    run = client.create_run_from_pipeline_package(
        str(PACKAGE),
        arguments={
            "dataset": a.dataset,
            "epochs": a.epochs,
            "ckpt_every_n_steps": a.ckpt_every_n_steps,
            "ckpt_enabled": not a.no_ckpt,
            "max_steps_per_epoch": a.max_steps_per_epoch,
        },
        experiment_name=a.experiment,
        enable_caching=False,
    )
    print(f"run id: {run.run_id}")
    print(f"UI:     {a.host}/#/runs/details/{run.run_id}")


if __name__ == "__main__":
    main()
