# What we learned about checkpointing in this setup

Measured on 2026-11-01 on one laptop (12 cores, 16 GB RAM) with kind (1 control-plane + 2
workers), Kubeflow Pipelines 2.18, Kubeflow Trainer v2.3 and SeaweedFS as S3 storage. Raw
output: [runs/phase4-resume-test.log](runs/phase4-resume-test.log) (MNIST, one TrainJob,
four interrupt types) and [runs/phase5-pipeline-test.log](runs/phase5-pipeline-test.log)
(CIFAR-10, two full pipeline runs).

## Where checkpoints live

| Place | What | Survives |
|---|---|---|
| `/ckpt` in the pod (`emptyDir`) | the newest checkpoint only | nothing: every restart is a new pod (`restartPolicy: Never`), so it starts empty |
| `s3://checkpoints/<JOB_ID>/` | last 3 `ckpt-<step>.pt` + `.json` sidecars, `latest.json`, `best.pt` + `best.json` | pod deletion, crashes, loss of a worker node |
| `s3://models/<JOB_ID>/model.pt` | final model written by the `evaluate` step | |

The local copy only pays off when the *same* pod reads it again. With `restartPolicy: Never`
that never happens, so every resume in our tests came from S3 (`source=s3` in the logs).
The code still checks the local copy first (verified by sha256), which would help with
`restartPolicy: OnFailure`, where the container restarts inside the same pod.

The storage runs on the control-plane node on purpose (DECISIONS D2): if it lived on the
worker we stop, the node-loss test would destroy the checkpoints too. On a real cluster the
same job is done by storage outside the training nodes.

## What a checkpoint contains

`{model, optimizer, scheduler, rng_torch, epoch, batch_in_epoch, step, best_val_loss}` —
2.3 MB for our CNN. Saving `batch_in_epoch` plus a sampler that shuffles with a per-epoch
seed means a resumed run continues *inside* an epoch with exactly the batches it had not
seen yet. With the global RNG state restored, an interrupted run ends with the same weights
as an uninterrupted one (checked in `training/tests/test_train_resume.py`; it needs a
DataLoader with its own generator, otherwise creating the loader iterator on resume shifts
the RNG and the runs drift apart).

## Cost

From 121 saves and 3+4 restores in the logs:

| Operation | Median | Max |
|---|---|---|
| save locally (`torch.save` + fsync + atomic rename) | 0.016 s | 0.029 s |
| upload (`.pt` + sidecar + `latest.json`) | 0.052 s | 0.366 s |
| restore (download + sha256 + `torch.load`) | 0.03 s | 0.04 s |

With a checkpoint every 100 steps (~38 s of CIFAR-10 training at 0.38 s/step) the overhead
is about 0.2 %. For this model size checkpointing is practically free; the interval is a
trade-off between lost work after a crash and overhead, and here it could be much shorter.

## Graceful vs forced vs crash vs node loss

| Interrupt | Resumed from | Work lost | Time to resume |
|---|---|---|---|
| `kubectl delete pod` (SIGTERM, 60 s grace) | the step where SIGTERM arrived (198; 328 in the pipeline) | none | 16 s |
| `delete --grace-period=0 --force` | also the exact step (243; 731 in the pipeline) | none | 27–41 s |
| SIGKILL of the process (`MODE=kill`) | last periodic checkpoint (300; 500 in the pipeline) | up to 100 steps (~40–80 here) | 46 s |
| worker node stopped (`docker stop`) | last checkpoint (400), on the other worker | up to 100 steps | 136 s |

Observations:

- **Graceful:** the SIGTERM handler only sets a flag; the loop finishes the current step,
  saves, uploads and exits with 143. That takes well under a second here, far below the
  60 s grace period.
- **Force is not a crash.** `--force --grace-period=0` removes the Pod object at once, but
  the kubelet still sends SIGTERM to the container, and our ~0.1 s save beat the kill
  every time. To test a real crash you need SIGKILL (`MODE=kill`). The process runs as
  PID 1 in its container, and PID 1 ignores SIGKILL sent from inside the container, so the
  script sends it from the node.
- **Crash:** the newest *durable* checkpoint wins. `latest.json` is written only after the
  `.pt` and its sidecar are uploaded, so a crash in the middle of an upload leaves
  `latest.json` pointing at the previous complete checkpoint (unit tests cover this,
  corrupt files, and missing sidecars).
- **Node loss:** most of the 136 s is Kubernetes noticing the node is gone (~40 s until
  NotReady) plus our 30 s eviction toleration (the default is 300 s, which would make this
  ~6 min), then Job backoff. The new pod lands on the other worker and pulls the
  checkpoint from S3.
- **Restarts get slower:** the Job's backoff doubles after each failure (10 s, 20 s, 40 s,
  …), which explains the growing "time to resume" in a run with several interrupts.
  `backoffLimit: 10` bounds how many interrupts a single TrainJob survives.
- **Same JOB_ID = same job.** Resubmitting an old `JOB_ID` with more epochs continued from
  its last checkpoint (`RESUMED_FROM step=1266 epoch=3`). That is why `JOB_ID` comes from
  the pipeline run ID and never from the pod name.

## End-to-end result (phase 5)

Two `prepare_data → train → evaluate` runs on CIFAR-10, 10 epochs, side by side:

| Run | Interrupts | Final step | Test accuracy |
|---|---|---|---|
| reference | none | 3520 | 85.38 % |
| interrupted | graceful + SIGKILL + force | 3520 | 85.46 % |

Same number of steps, and the accuracy difference is noise. Both runs first failed in
`evaluate`, because the storage server had run out of volume slots for the `models` bucket
(DECISIONS D9). After fixing the storage config, KFP's *retry* re-ran only the failed step:
the `train` step found its TrainJob already `Complete` and returned at once. Retries are
safe because creating the TrainJob is idempotent.
