"""PyTorch training loop with checkpointing inside the loop.

Config comes from env vars (see Config.from_env). Log lines worth grepping for:
  RESUMED_FROM step=...        training continued from a checkpoint
  CHECKPOINT_SAVED step=...    a checkpoint is durable in S3 (latest.json updated)
  SIGTERM_RECEIVED step=...    Kubernetes asked us to stop
  TRAINING_COMPLETE ...        all epochs done
Every LOG_EVERY_N_STEPS steps one JSON line: {"step", "epoch", "loss", "time", ...}.

Exit codes: 0 = done, 143 = stopped by SIGTERM (after saving), so the Job restarts us.
"""

from __future__ import annotations

import json
import logging
import math
import os
import signal
import sys
import time
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader, Sampler

import data
from checkpoint import CheckpointManager, CheckpointUploadError, make_s3_client
from model import SmallCNN

log = logging.getLogger("train")
EXIT_SIGTERM = 143


def _env_bool(name: str, default: bool) -> bool:
    return os.environ.get(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Config:
    job_id: str
    dataset: str = "cifar10"
    epochs: int = 10
    batch_size: int = 128
    lr: float = 0.05
    seed: int = 42
    ckpt_enabled: bool = True
    ckpt_every_n_steps: int = 100
    ckpt_bucket: str = "checkpoints"
    ckpt_local_dir: str = "/ckpt"
    keep_last: int = 3
    log_every_n_steps: int = 20
    max_steps_per_epoch: int = 0  # 0 = full epoch; >0 caps it (quick runs)
    data_dir: str = "/data"
    num_workers: int = 2
    torch_threads: int = 4

    @classmethod
    def from_env(cls) -> Config:
        env = os.environ
        job_id = env.get("JOB_ID", "")
        if not job_id:
            sys.exit("JOB_ID must be set (stable across restarts, never the pod name)")
        return cls(
            job_id=job_id,
            dataset=env.get("DATASET", cls.dataset),
            epochs=int(env.get("EPOCHS", cls.epochs)),
            batch_size=int(env.get("BATCH_SIZE", cls.batch_size)),
            lr=float(env.get("LR", cls.lr)),
            seed=int(env.get("SEED", cls.seed)),
            ckpt_enabled=_env_bool("CKPT_ENABLED", cls.ckpt_enabled),
            ckpt_every_n_steps=int(env.get("CKPT_EVERY_N_STEPS", cls.ckpt_every_n_steps)),
            ckpt_bucket=env.get("CKPT_BUCKET", cls.ckpt_bucket),
            ckpt_local_dir=env.get("CKPT_LOCAL_DIR", cls.ckpt_local_dir),
            keep_last=int(env.get("KEEP_LAST", cls.keep_last)),
            log_every_n_steps=int(env.get("LOG_EVERY_N_STEPS", cls.log_every_n_steps)),
            max_steps_per_epoch=int(env.get("MAX_STEPS_PER_EPOCH", cls.max_steps_per_epoch)),
            data_dir=env.get("DATA_DIR", cls.data_dir),
            num_workers=int(env.get("NUM_WORKERS", cls.num_workers)),
            torch_threads=int(env.get("TORCH_THREADS", cls.torch_threads)),
        )


class ResumableSampler(Sampler[int]):
    """Shuffles with a per-epoch seed, so the order of an epoch is reproducible and a
    resumed run can skip exactly the batches it already trained on."""

    def __init__(self, n: int, seed: int, batch_size: int) -> None:
        self.n, self.seed, self.batch_size = n, seed, batch_size
        self.epoch, self.start_batch = 0, 0

    def set_epoch(self, epoch: int, start_batch: int = 0) -> None:
        self.epoch, self.start_batch = epoch, start_batch

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        perm = torch.randperm(self.n, generator=g).tolist()
        return iter(perm[self.start_batch * self.batch_size :])

    def __len__(self) -> int:
        return max(0, self.n - self.start_batch * self.batch_size)


class StopFlag:
    """SIGTERM only sets a flag; the loop saves and exits at the next step boundary."""

    def __init__(self) -> None:
        self.requested = False
        self.at: float | None = None

    def install(self) -> None:
        signal.signal(signal.SIGTERM, self._handle)

    def _handle(self, signum, frame) -> None:  # noqa: ARG002
        if not self.requested:
            self.requested, self.at = True, time.time()
            print("SIGTERM_RECEIVED", flush=True)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader) -> tuple[float, float]:
    model.eval()
    loss_sum, correct, n = 0.0, 0, 0
    for x, y in loader:
        out = model(x)
        loss_sum += nn.functional.cross_entropy(out, y, reduction="sum").item()
        correct += (out.argmax(1) == y).sum().item()
        n += y.numel()
    return loss_sum / max(n, 1), correct / max(n, 1)


def jlog(**kw) -> None:
    print(json.dumps({"time": round(time.time(), 3), **kw}), flush=True)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = Config.from_env()
    stop = StopFlag()
    stop.install()
    torch.set_num_threads(cfg.torch_threads)
    torch.manual_seed(cfg.seed)
    jlog(event="start", config=asdict(cfg), pod=os.environ.get("HOSTNAME"))

    s3 = make_s3_client() if (cfg.ckpt_enabled or cfg.dataset != "fake") else None
    root = data.fetch_dataset(cfg.dataset, s3, cfg.data_dir)
    train_ds, val_ds, _ = data.build_datasets(cfg.dataset, root)

    model = SmallCNN(in_channels=data.num_channels(cfg.dataset))
    opt = torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)

    steps_per_epoch = math.ceil(len(train_ds) / cfg.batch_size)
    if cfg.max_steps_per_epoch:
        steps_per_epoch = min(steps_per_epoch, cfg.max_steps_per_epoch)

    # ----- resume -----
    epoch, batch_in_epoch, step, best_val = 0, 0, 0, math.inf
    ckpt = None
    if cfg.ckpt_enabled:
        ckpt = CheckpointManager(s3, cfg.job_id, cfg.ckpt_bucket, cfg.ckpt_local_dir, cfg.keep_last)
        res = ckpt.load_latest()
        if res is not None:
            st = res.state
            model.load_state_dict(st["model"])
            opt.load_state_dict(st["optimizer"])
            sched.load_state_dict(st["scheduler"])
            torch.set_rng_state(st["rng_torch"])
            epoch, batch_in_epoch, step = st["epoch"], st["batch_in_epoch"], st["step"]
            best_val = st["best_val_loss"]
            print(
                f"RESUMED_FROM step={step} epoch={epoch} batch={batch_in_epoch} "
                f"source={res.source} key={res.key} restore_s={res.restore_s:.3f}",
                flush=True,
            )
        else:
            print("NO_CHECKPOINT starting from scratch", flush=True)

    if epoch >= cfg.epochs:
        print(f"TRAINING_COMPLETE step={step} (already finished before this start)", flush=True)
        return 0

    def snapshot() -> dict:
        return {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "rng_torch": torch.get_rng_state(),
            "epoch": epoch,
            "batch_in_epoch": batch_in_epoch,
            "step": step,
            "best_val_loss": best_val,
        }

    def save(reason: str) -> None:
        if ckpt is None:
            return
        try:
            r = ckpt.save(snapshot(), step)
        except CheckpointUploadError as e:
            print(f"CHECKPOINT_UPLOAD_FAILED step={step} reason={reason} error={e}", flush=True)
            return
        print(
            f"CHECKPOINT_SAVED step={step} epoch={epoch} batch={batch_in_epoch} reason={reason} "
            f"size_mb={r.size_bytes / 1e6:.2f} save_s={r.save_s:.3f} upload_s={r.upload_s:.3f}",
            flush=True,
        )

    def exit_on_stop() -> int:
        save("sigterm")
        dt = time.time() - (stop.at or time.time())
        print(f"EXITING_AFTER_SIGTERM step={step} seconds_since_signal={dt:.2f}", flush=True)
        return EXIT_SIGTERM

    sampler = ResumableSampler(len(train_ds), cfg.seed, cfg.batch_size)
    loader_kw = dict(batch_size=cfg.batch_size, num_workers=cfg.num_workers)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)
    loss_fn = nn.CrossEntropyLoss()

    while epoch < cfg.epochs:
        sampler.set_epoch(epoch, batch_in_epoch)
        # Own generator per epoch: creating the loader iterator must not consume the global
        # RNG, otherwise a resumed run would drift from an uninterrupted one.
        gen = torch.Generator().manual_seed(cfg.seed * 1000 + epoch)
        train_loader = DataLoader(train_ds, sampler=sampler, generator=gen, **loader_kw)
        model.train()
        t_last = time.perf_counter()
        if batch_in_epoch < steps_per_epoch:
            for x, y in train_loader:
                if stop.requested:
                    return exit_on_stop()
                loss = loss_fn(model(x), y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                step += 1
                batch_in_epoch += 1
                if step % cfg.log_every_n_steps == 0:
                    now = time.perf_counter()
                    jlog(
                        step=step,
                        epoch=epoch,
                        loss=round(loss.item(), 4),
                        lr=round(sched.get_last_lr()[0], 5),
                        s_per_step=round((now - t_last) / cfg.log_every_n_steps, 4),
                    )
                    t_last = now
                if stop.requested:
                    return exit_on_stop()
                if step % cfg.ckpt_every_n_steps == 0:
                    save("periodic")
                if batch_in_epoch >= steps_per_epoch:
                    break

        val_loss, val_acc = evaluate(model, val_loader)
        sched.step()
        jlog(event="epoch_end", epoch=epoch, step=step, val_loss=round(val_loss, 4), val_acc=round(val_acc, 4))
        epoch, batch_in_epoch = epoch + 1, 0
        if ckpt is not None and val_loss < best_val:
            best_val = val_loss
            ckpt.save_best(
                {
                    "model": model.state_dict(),
                    "dataset": cfg.dataset,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "step": step,
                },
                val_loss,
                step,
            )
            print(f"BEST_SAVED step={step} val_loss={val_loss:.4f} val_acc={val_acc:.4f}", flush=True)
        save("epoch_end")
        if stop.requested:
            dt = time.time() - (stop.at or time.time())
            print(f"EXITING_AFTER_SIGTERM step={step} seconds_since_signal={dt:.2f}", flush=True)
            return EXIT_SIGTERM

    print(f"TRAINING_COMPLETE step={step} best_val_loss={best_val:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
