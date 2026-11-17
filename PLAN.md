# PLAN — MLOps Pipeline on Kubernetes with Checkpointing (Seminar)

> Single source of truth for the coding agent. Read fully before writing code. Work phase by phase; each phase has acceptance criteria.

## 1. Goal

Set up a working MLOps pipeline on a local Kubernetes cluster using Kubeflow, in which a PyTorch training job:
- saves checkpoints during training (save logic lives **inside the training loop**, standard PyTorch practice),
- persists those checkpoints to storage that survives pod/node loss,
- automatically resumes from the latest checkpoint when the training pod is killed and restarted.

That is the whole scope. No custom schedulers, no metadata services, no adaptive policies.

---

## 2. Technology stack and rationale

| Layer | Technology | Why |
|---|---|---|
| Local Kubernetes | **kind** | Lightweight multi-node cluster in Docker; used in Kubeflow docs; easy to tear down and recreate. |
| Manifests | `kubectl` + **kustomize**, **Helm** for MinIO | Kubeflow ships kustomize manifests; MinIO has a simple Helm chart. |
| Pipeline orchestration | **Kubeflow Pipelines (KFP) v2, standalone install** | Defines the ML workflow (prepare data → train → evaluate). Standalone avoids the full Kubeflow platform (Istio, Dex, dashboard), which is too heavy for a laptop. |
| Training jobs | **Kubeflow Trainer** (`TrainJob`, v2). Fallback: Training Operator v1 `PyTorchJob` | Kubernetes-native PyTorch jobs with restart behaviour — the job is recreated when its pod dies, which is what makes resume possible. |
| ML framework | **PyTorch (CPU)** | Checkpointing via `torch.save` / `torch.load` of model + optimizer + epoch, following the MachineLearningMastery example "Managing a PyTorch Training Process with Checkpoints and Early Stopping". |
| Model / data | Small CNN on **CIFAR-10** (MNIST for smoke tests) | Trains in minutes on CPU; long enough to interrupt mid-run. |
| Checkpoint storage | **MinIO** (S3-compatible) | Survives pod and node loss; same S3 API as real cloud storage. Also used for datasets and the final model. |
| Fast local storage | `emptyDir` or a PVC mounted at `/ckpt` | Write locally first, then upload — shows the difference between local and durable storage. |
| S3 client | **boto3** | Simple, standard. |
| Images | Docker, loaded with `kind load docker-image` | No external registry needed. |

**Version policy:** do not hard-code versions from memory. Check the official docs for the current stable versions and install commands of Kubeflow Pipelines, Kubeflow Trainer and MinIO, pin them in `infra/versions.env`, and note the choices in `docs/DECISIONS.md`.

**Resource assumption:** laptop with ~16 GB RAM, no GPU. Everything CPU-only. Cluster: 1 control-plane + 2 workers.

---

## 3. Architecture

```
user ──kfp SDK──▶ Kubeflow Pipelines
                   pipeline: prepare_data → train → evaluate
                                         │
                                         ▼
                              TrainJob (PyTorch pod)
                              train.py
                               ├─ on start: load latest checkpoint from MinIO (if any)
                               ├─ every N epochs/steps: save to /ckpt, upload to MinIO
                               └─ on SIGTERM: save + upload, then exit
                                         │
                                         ▼
                              MinIO: s3://checkpoints/<job_id>/
```

### Checkpoint flow
1. **Save** — every N steps or every epoch: write `{model, optimizer, scheduler, epoch, step, rng states, best_metric}` to `/ckpt/tmp.pt`, then atomically rename to `/ckpt/ckpt-<step>.pt`.
2. **Upload** — upload to `s3://checkpoints/<job_id>/ckpt-<step>.pt`, then write/overwrite `s3://checkpoints/<job_id>/latest.json` pointing to it (`{"step", "file", "sha256", "created_at"}`). `latest.json` is written **only after** the upload succeeds, so it never points to a partial file.
3. **Retention** — keep the last 3 checkpoints in MinIO, delete older ones. Additionally keep `best.pt` (by validation loss) for evaluation.
4. **Interrupt** — Kubernetes sends SIGTERM before killing a pod. The handler sets a flag; after the current step the loop saves, uploads and exits non-zero so the job restarts. Set `terminationGracePeriodSeconds` to e.g. 60.
5. **Resume** — on startup read `latest.json`; if present, download, verify sha256, load state and continue from the saved step. If missing or corrupt, fall back to the previous checkpoint, or start from scratch.

`JOB_ID` must be stable across restarts — pass it as an env var from the pipeline (derived from the pipeline run ID), never from the pod name.

---

## 4. Repository structure

```
mlops-ckpt/
├── PLAN.md
├── README.md                 # quickstart
├── Makefile
├── docs/
│   └── DECISIONS.md          # versions chosen, deviations from plan
├── infra/
│   ├── versions.env
│   ├── kind-config.yaml
│   ├── kubeflow/
│   │   ├── pipelines/        # KFP standalone kustomization
│   │   └── trainer/          # Kubeflow Trainer kustomization
│   ├── minio/values.yaml     # creates buckets: checkpoints, datasets, models
│   └── scripts/
│       ├── cluster-up.sh
│       └── cluster-down.sh
├── training/
│   ├── Dockerfile            # PyTorch CPU + boto3
│   ├── train.py              # training loop with checkpoint save/load
│   ├── checkpoint.py         # save/load/upload/download/latest/retention helpers
│   ├── model.py
│   ├── data.py
│   └── tests/
│       └── test_checkpoint.py
├── pipelines/
│   ├── components/
│   │   ├── prepare_data.py   # put CIFAR-10 into s3://datasets (skip if present)
│   │   ├── train.py          # create TrainJob with JOB_ID, wait for completion
│   │   └── evaluate.py       # load best.pt from MinIO, report test accuracy
│   ├── pipeline.py
│   └── run_pipeline.py       # compile + submit
└── scripts/
    └── interrupt.sh          # kill the training pod (graceful or forced) to test resume
```

---

## 5. Training code requirements

- `checkpoint.py` is a small helper module (not a framework):
  - `save_checkpoint(state, step)` — atomic local write + upload + update `latest.json` + retention
  - `load_latest_checkpoint()` — returns state dict or `None`
  - sha256 verification on download
- `train.py`:
  - config from env vars: `JOB_ID`, `S3_ENDPOINT`, `S3_ACCESS_KEY`, `S3_SECRET_KEY`, `EPOCHS`, `CKPT_EVERY_N_STEPS`
  - fixed seeds; restore RNG states on resume
  - SIGTERM handler as described above
  - log one JSON line every N steps: `step, epoch, loss, time`, plus explicit log lines `CHECKPOINT_SAVED step=...` and `RESUMED_FROM step=...`
  - training length configurable (aim for ~15–20 min total so it can be interrupted)
- Unit tests:
  - save → load gives identical model/optimizer state
  - corrupted checkpoint file is detected (checksum) and skipped
  - `latest.json` is never updated if upload fails

---

## 6. Phases

### Phase 1 — Cluster + MinIO
- kind cluster (1 control-plane + 2 workers), MinIO with buckets `checkpoints`, `datasets`, `models`.
- **Done when:** MinIO console reachable via port-forward; a pod can upload/download a file.

### Phase 2 — Kubeflow
- Install KFP standalone and Kubeflow Trainer.
- **Done when:** KFP UI reachable; a hello-world pipeline succeeds; a trivial TrainJob completes.

### Phase 3 — Training job without checkpointing
- Build training image, run it as a TrainJob.
- **Done when:** job completes; killing the pod restarts training from step 0 (baseline behaviour, documented in README).

### Phase 4 — Checkpointing in the training loop
- Implement `checkpoint.py`, integrate into `train.py`, add unit tests.
- **Done when:**
  - `kubectl delete pod` (graceful) → job restarts and logs `RESUMED_FROM step=X` where X is the step saved on SIGTERM.
  - `kubectl delete pod --grace-period=0 --force` → resumes from the last periodic checkpoint.
  - Deleting the kind worker node that runs the pod (`docker stop <node>`) → pod is rescheduled on the other worker and resumes from MinIO.

### Phase 5 — Full Kubeflow pipeline
- `prepare_data → train → evaluate` pipeline with checkpointing enabled.
- **Done when:** the pipeline finishes successfully even if the training pod is killed 2–3 times during the train step, and evaluate reports accuracy similar to an uninterrupted run.

### Phase 6 — Documentation
- README: setup from scratch, how to run the pipeline, how to interrupt and observe resume.
- Short notes in `docs/` on what was learned about saving/loading checkpoints in this setup (where they are stored, local vs MinIO, what happens on graceful vs forced kill vs node loss, rough save/upload/restore times from the logs).

---

## 7. Makefile targets

```
make cluster-up / cluster-down
make deploy-minio
make deploy-kubeflow
make build-images        # build + kind load
make test
make train               # standalone TrainJob (for testing outside the pipeline)
make interrupt MODE=graceful|force|node
make run-pipeline
make port-forward        # KFP UI, MinIO console
```

---

## 8. Conventions

- Python 3.11+, type hints, `ruff`, `pytest`.
- No hard-coded endpoints or credentials; use env vars and Kubernetes Secrets (demo credentials kept in one place).
- Namespaces: `kubeflow` (as Kubeflow requires), `minio`, `ckpt-jobs`.
- Any deviation from this plan (e.g. falling back to `PyTorchJob`) goes into `docs/DECISIONS.md` with the reason.
- Keep it simple. No extra services beyond what is listed here.
