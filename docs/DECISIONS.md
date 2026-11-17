# Decisions and deviations from PLAN.md

Versions were checked against the upstream release pages on 2026-11-01 and pinned in
`infra/versions.env`.

## Versions

| Component | Version | Notes |
|---|---|---|
| kind | v0.33.0 | latest release |
| Kubernetes (kind node) | v1.36.4 | one minor behind kind's default (v1.37.0) to stay inside what KFP/Argo are tested against |
| kubectl | v1.37.2 | `stable.txt`; also provides kustomize (v5.8.1) |
| Kubeflow Pipelines | 2.18.0 | standalone, `env/platform-agnostic` |
| Kubeflow Trainer | v2.3.0 | `overlays/manager` (includes JobSet v0.12.0) |
| SeaweedFS | 4.51 (digest-pinned) | same image KFP 2.18 uses |
| PyTorch / torchvision | 2.15.0 / 0.29.2 (CPU wheels) | |
| kfp SDK | 2.18.0 | matches the backend |
| Python (image) | 3.12 | plan says 3.11+ |

## D1 — SeaweedFS instead of MinIO

**Plan:** MinIO via Helm.
**Done:** SeaweedFS (S3 gateway) via a plain kustomize manifest in namespace `storage`.
**Why:** the MinIO community project is archived; its images can no longer be pulled
(`minio/minio` on Docker Hub: "repository does not exist"; `quay.io/minio/minio`: 401), and
the last Helm chart (5.4.0) is from December 2024. Kubeflow Pipelines itself switched its
artifact store from MinIO to SeaweedFS, so this follows upstream. The training code talks
plain S3 through boto3, so nothing in the checkpoint logic changed; switching back to any
S3 store only means editing `infra/credentials.env`.
**Consequences:** no Helm needed. The "MinIO console" is replaced by the SeaweedFS filer
browser on port 8888 (`make port-forward`). `make deploy-minio` still exists as an alias.

## D2 — Infrastructure pinned to the control-plane node

Storage, KFP and the Trainer/JobSet controllers get a nodeSelector + toleration for the
control-plane node; training pods select `mlops-ckpt/role=training` (the two workers).
Otherwise "stop the worker running the training pod" (Phase 4) could also take the
checkpoint store down, which would test something else. On a real cluster the storage would
be external/replicated instead.

## D3 — Own `TrainingRuntime` instead of the built-in `torch-distributed`

`infra/jobs/training-runtime.yaml` (namespace `ckpt-jobs`) sets what resume needs:
`restartPolicy: Never` (every restart is a fresh pod with an empty `/ckpt`, so resume must
come from S3), `backoffLimit: 10`, `terminationGracePeriodSeconds: 60`, and 30 s
not-ready/unreachable tolerations so a pod on a dead node is replaced after ~30 s instead of
5 min. The built-in runtimes are therefore not installed.

## D4 — The `train` pipeline step creates a TrainJob and waits

The step runs `training/trainjob.py`: it creates TrainJob `train-<run-id>` in `ckpt-jobs`
(RBAC in `infra/jobs/rbac.yaml`) and polls until `Complete`/`Failed`. Creation is idempotent
(409 → attach), so the step has `set_retry(3)` and a retry re-attaches to the same job.
`JOB_ID` = KFP pipeline run UUID (`dsl.PIPELINE_JOB_ID_PLACEHOLDER`).

## D5 — One container image

`training/Dockerfile` builds one image used by the training pod and all pipeline steps
(lightweight components with `base_image=` and `install_kfp_package=False`), so nothing is
pip-installed at run time. It runs as root because the KFP launcher writes artifacts below
`/`.

## D6 — Small additions beyond the plan

- `make interrupt MODE=kill`: SIGKILL of the training process from the node (a real crash
  with no chance to save). `MODE=force` turned out not to be a crash: the API object is
  removed at once, but the kubelet still sends SIGTERM first, and our save (~0.1 s for a
  2.3 MB checkpoint) finished in time — the new pod resumed from the exact step.
- Each checkpoint gets a sidecar `ckpt-<step>.json` (`step, file, sha256, created_at`) so the
  fallback to older checkpoints can verify them, not only the one `latest.json` points to.
- `DATASET=fake` (random images, no download) for tests and fast cluster checks.
- The DataLoader gets its own per-epoch RNG generator so that a resumed run is bit-identical
  to an uninterrupted one (`num_workers=0`); covered by `training/tests/test_train_resume.py`.
- Checkpoints are loaded with `torch.load(weights_only=True)`.

## D7 — CIFAR-10 comes from the Hugging Face mirror

The original CIFAR-10 server (cs.toronto.edu) delivered ~70 KB/s and the download inside
the cluster stalled for good at 60 of 170 MB. `prepare_data` now downloads the two Parquet
files of `uoft-cs/cifar10` from Hugging Face (~4 MB/s, under a minute), checks their pinned
sha256, and converts them to torchvision's `cifar-10-batches-py` layout, so the training code
still uses `torchvision.datasets.CIFAR10` (a small subclass skips torchvision's md5 check of
the *original* pickles, which a conversion cannot reproduce). This adds `pyarrow` to the
image. MNIST still uses torchvision's own download.

## D8 — Test scripts

`scripts/resume_test.sh` (phase 4: one TrainJob, interrupted with every mode) and
`scripts/pipeline_test.sh` (phase 5: a reference pipeline run and an interrupted one side by
side) make the acceptance checks repeatable. Their output from our runs is in `docs/runs/`.

## D9 — SeaweedFS volume limits raised

With default settings SeaweedFS has 8 volume slots and every bucket (collection) reserves 7
volumes on first write, so the third bucket (`models`) failed with "No writable volumes and
no free volumes left" and both phase-5 runs failed in `evaluate`. The deployment now runs
with `-master.volumeSizeLimitMB=128 -volume.max=100`. Changing it restarted the storage pod;
all data on the PVC survived. The two runs were then finished with KFP's retry.
