# mlops-ckpt — Kubeflow pipeline with PyTorch checkpointing on kind

A PyTorch job (small CNN, CIFAR-10, CPU) runs as a Kubeflow Trainer `TrainJob` inside a
Kubeflow Pipelines run. It saves checkpoints **inside the training loop**, makes them
durable in S3 storage, and resumes from the latest one when its pod is killed, crashes, or
its node disappears. Design: [PLAN.md](PLAN.md). Deviations: [docs/DECISIONS.md](docs/DECISIONS.md).
What we measured: [docs/checkpointing-notes.md](docs/checkpointing-notes.md).

> Storage is **SeaweedFS** (S3-compatible), not MinIO: MinIO's images are no longer
> published (see DECISIONS D1). Everything still goes through the plain S3 API (boto3).

## Requirements

Linux, Docker, ~16 GB RAM (Kubeflow + training use ~5–6 GB), ~15 GB free disk, `make`,
Python 3.11+. `kind` and `kubectl` are downloaded into `.bin/` by `make tools`; no Helm needed.

## Quickstart

```bash
make venv                # local Python env (tests, pipeline submission)
make test                # unit tests + lint, no cluster needed

make cluster-up          # kind: 1 control-plane + 2 workers
make build-images        # build mlops-ckpt/app:0.1.0, kind load into all nodes
make deploy-storage      # SeaweedFS + buckets checkpoints/datasets/models   (phase 1)
make storage-check       #   -> a pod uploads + downloads a file
make deploy-kubeflow     # KFP 2.18 standalone + Trainer v2.3 + our runtime   (phase 2)

make port-forward        # in a second terminal: KFP UI http://localhost:8080
make kfp-hello           #   -> hello-world pipeline + trivial TrainJob succeed
make run-pipeline        # prepare_data -> train -> evaluate                 (phase 5)
```

Repeatable acceptance tests (output of our runs is in `docs/runs/`):

```bash
make prepare-data DATASET=mnist     # standalone jobs need the dataset in S3 (the pipeline does it itself)
scripts/resume_test.sh              # phase 4: one TrainJob interrupted with graceful/force/kill/node
scripts/pipeline_test.sh            # phase 5: reference + interrupted pipeline run, compares test accuracy
```

CIFAR-10 is downloaded from its Hugging Face mirror (sha256-pinned) because the original
server is too slow — see DECISIONS D7.

`make all` runs cluster-up → build-images → deploy-storage → storage-check → deploy-kubeflow.
`make cluster-down` deletes everything.

**Pausing overnight:** `make cluster-stop` stops the three kind containers (frees ~3 GB RAM,
keeps everything); `make cluster-start` brings it back and waits until it is ready (1–3 min).

## Watching a resume

```bash
make train JOB_ID=demo EPOCHS=10      # standalone TrainJob (no pipeline)
make logs                             # JSON progress + CHECKPOINT_SAVED lines
make interrupt MODE=graceful          # kubectl delete pod -> SIGTERM -> save -> exit 143
make logs                             # new pod: RESUMED_FROM step=<step saved on SIGTERM>
make status                           # TrainJobs, pods, files in s3://checkpoints
```

Interrupt modes (`scripts/interrupt.sh`):

| MODE | What happens | Expected resume point |
|---|---|---|
| `graceful` | `kubectl delete pod` → SIGTERM, 60 s grace | the step at which SIGTERM arrived |
| `force` | `--grace-period=0 --force` | in our runs: the exact step (kubelet still sends SIGTERM; see notes) |
| `kill` | SIGKILL of the process on the node (hard crash) | last periodic checkpoint |
| `node` | `docker stop` the worker running the pod | last periodic checkpoint, on the other worker |

After `MODE=node`, bring the worker back with `docker start <node>` (the script prints it).

**Baseline without checkpointing** (phase 3): `make train JOB_ID=base CKPT_ENABLED=false`, then
interrupt: the new pod logs `step` counting from 0 again.

**Pipeline with interruptions** (phase 5): `make run-pipeline`, then during the train step run
`make interrupt` 2–3 times (any mode). The run still succeeds; compare the `test_accuracy`
metric of the `evaluate` step with an uninterrupted run.

Useful knobs (env vars of `train.py`, or `make train VAR=...`): `DATASET=cifar10|mnist|fake`,
`EPOCHS`, `CKPT_EVERY_N_STEPS` (default 100), `MAX_STEPS_PER_EPOCH` (cap for quick runs),
`CKPT_ENABLED`.

## Where things are

| Path | What |
|---|---|
| `training/train.py` | training loop: resume on start, periodic + epoch-end + SIGTERM saves |
| `training/checkpoint.py` | atomic local write → S3 upload → `latest.json`, sha256 verify, fallback, retention |
| `training/trainjob.py` | create/attach/wait for a TrainJob (used by the pipeline and `make train`) |
| `training/tests/` | checkpoint unit tests + an interrupted-vs-straight training test (moto S3) |
| `pipelines/` | KFP components and pipeline (`run_pipeline.py` compiles + submits) |
| `infra/` | kind config, storage, Kubeflow kustomizations, TrainingRuntime + RBAC, pinned versions |
| `infra/credentials.env` | the one place the demo S3 credentials live (`make secrets`) |

Checkpoint layout: `s3://checkpoints/<JOB_ID>/{ckpt-<step>.pt, ckpt-<step>.json, latest.json, best.pt, best.json}`;
the final model goes to `s3://models/<JOB_ID>/model.pt`. In a pipeline, `JOB_ID` is the run UUID.
