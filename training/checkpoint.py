"""Checkpoint save/load helpers: local atomic write -> S3 upload -> latest.json pointer.

Layout in the bucket (one prefix per training job):

    s3://<bucket>/<job_id>/ckpt-00001200.pt     checkpoint file
    s3://<bucket>/<job_id>/ckpt-00001200.json   sidecar: {step, file, sha256, created_at}
    s3://<bucket>/<job_id>/latest.json          pointer to the newest complete checkpoint
    s3://<bucket>/<job_id>/best.pt + best.json  best model by validation loss

Write order is file -> sidecar -> latest.json, so latest.json never points at a
partial upload. Readers verify sha256 before trusting a file.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

log = logging.getLogger(__name__)

LATEST = "latest.json"
BEST = "best.pt"
BEST_META = "best.json"


class CheckpointUploadError(RuntimeError):
    """The checkpoint is saved locally but could not be made durable in S3."""


@dataclass
class SaveResult:
    step: int
    key: str
    sha256: str
    size_bytes: int
    save_s: float
    upload_s: float


@dataclass
class LoadResult:
    state: dict[str, Any]
    step: int
    source: str  # "local" or "s3"
    key: str
    restore_s: float


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ckpt_name(step: int) -> str:
    return f"ckpt-{step:08d}.pt"


def make_s3_client(endpoint: str | None = None):
    """boto3 S3 client configured from env vars (S3_ENDPOINT, S3_ACCESS_KEY, S3_SECRET_KEY)."""
    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3",
        endpoint_url=endpoint or os.environ["S3_ENDPOINT"],
        aws_access_key_id=os.environ["S3_ACCESS_KEY"],
        aws_secret_access_key=os.environ["S3_SECRET_KEY"],
        region_name=os.environ.get("S3_REGION", "us-east-1"),
        config=Config(
            s3={"addressing_style": "path"},
            retries={"max_attempts": 5, "mode": "standard"},
            connect_timeout=5,
            read_timeout=60,
        ),
    )


class CheckpointManager:
    def __init__(
        self,
        s3,
        job_id: str,
        bucket: str = "checkpoints",
        local_dir: str | Path = "/ckpt",
        keep_last: int = 3,
    ) -> None:
        if not job_id or "/" in job_id:
            raise ValueError(f"invalid job_id: {job_id!r}")
        self.s3 = s3
        self.job_id = job_id
        self.bucket = bucket
        self.local_dir = Path(local_dir)
        self.local_dir.mkdir(parents=True, exist_ok=True)
        self.keep_last = keep_last

    # ---------- keys ----------
    def key(self, name: str) -> str:
        return f"{self.job_id}/{name}"

    # ---------- save ----------
    def _write_local(self, state: dict[str, Any], name: str) -> tuple[Path, float]:
        t0 = time.perf_counter()
        tmp = self.local_dir / f".tmp-{name}"
        final = self.local_dir / name
        torch.save(state, tmp)
        with open(tmp, "rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp, final)  # atomic on POSIX: readers see old or new, never partial
        return final, time.perf_counter() - t0

    def _put_json(self, name: str, obj: dict[str, Any]) -> None:
        self.s3.put_object(
            Bucket=self.bucket,
            Key=self.key(name),
            Body=json.dumps(obj).encode(),
            ContentType="application/json",
        )

    def save(self, state: dict[str, Any], step: int) -> SaveResult:
        """Save locally, upload, then move latest.json. Raises CheckpointUploadError if
        the upload fails; latest.json is left untouched in that case."""
        name = ckpt_name(step)
        path, save_s = self._write_local(state, name)
        digest = sha256_file(path)
        meta = {
            "step": step,
            "file": name,
            "sha256": digest,
            "created_at": datetime.now(UTC).isoformat(),
        }
        t0 = time.perf_counter()
        try:
            self.s3.upload_file(str(path), self.bucket, self.key(name))
            self._put_json(name.removesuffix(".pt") + ".json", meta)
        except Exception as e:  # noqa: BLE001 - any upload failure means "not durable"
            raise CheckpointUploadError(f"upload of {name} failed: {e}") from e
        # Only now is the checkpoint complete in S3: publish it.
        try:
            self._put_json(LATEST, meta)
        except Exception as e:  # noqa: BLE001
            raise CheckpointUploadError(f"updating {LATEST} failed: {e}") from e
        upload_s = time.perf_counter() - t0

        self._apply_retention(keep_local=path)
        return SaveResult(step, self.key(name), digest, path.stat().st_size, save_s, upload_s)

    def save_best(self, state: dict[str, Any], metric: float, step: int) -> None:
        path, _ = self._write_local(state, BEST)
        digest = sha256_file(path)
        self.s3.upload_file(str(path), self.bucket, self.key(BEST))
        self._put_json(BEST_META, {"step": step, "metric": metric, "sha256": digest})

    def _list_ckpt_keys(self) -> list[str]:
        keys: list[str] = []
        paginator = self.s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=self.key("ckpt-")):
            keys += [o["Key"] for o in page.get("Contents", []) if o["Key"].endswith(".pt")]
        return sorted(keys)  # zero-padded step -> lexical order == step order

    def _apply_retention(self, keep_local: Path) -> None:
        # S3: keep the newest `keep_last` checkpoints (and their sidecars).
        try:
            for key in self._list_ckpt_keys()[: -self.keep_last]:
                self.s3.delete_object(Bucket=self.bucket, Key=key)
                self.s3.delete_object(Bucket=self.bucket, Key=key.removesuffix(".pt") + ".json")
        except Exception as e:  # noqa: BLE001 - retention is best effort
            log.warning("retention failed: %s", e)
        # Local: only the newest checkpoint is needed for a fast restart.
        for p in self.local_dir.glob("ckpt-*.pt"):
            if p != keep_local:
                p.unlink(missing_ok=True)

    # ---------- load ----------
    def _get_json(self, name: str) -> dict[str, Any] | None:
        try:
            obj = self.s3.get_object(Bucket=self.bucket, Key=self.key(name))
        except self.s3.exceptions.NoSuchKey:
            return None
        except Exception as e:  # noqa: BLE001
            if getattr(e, "response", {}).get("Error", {}).get("Code") in ("404", "NoSuchKey"):
                return None
            raise
        return json.loads(obj["Body"].read())

    def _try_load(self, meta: dict[str, Any]) -> LoadResult | None:
        t0 = time.perf_counter()
        name, want = meta["file"], meta["sha256"]
        local = self.local_dir / name
        source = "local"
        if not (local.exists() and sha256_file(local) == want):
            source = "s3"
            try:
                tmp = self.local_dir / f".dl-{name}"
                self.s3.download_file(self.bucket, self.key(name), str(tmp))
                os.replace(tmp, local)
            except Exception as e:  # noqa: BLE001
                log.warning("download of %s failed: %s", name, e)
                return None
            got = sha256_file(local)
            if got != want:
                log.warning("CHECKPOINT_CORRUPT file=%s expected=%s got=%s", name, want, got)
                local.unlink(missing_ok=True)
                return None
        try:
            state = torch.load(local, map_location="cpu", weights_only=True)
        except Exception as e:  # noqa: BLE001
            log.warning("CHECKPOINT_CORRUPT file=%s unreadable: %s", name, e)
            return None
        return LoadResult(state, int(meta["step"]), source, self.key(name), time.perf_counter() - t0)

    def load_latest(self) -> LoadResult | None:
        """Newest verified checkpoint, falling back to older ones; None if nothing usable."""
        tried: set[str] = set()
        latest = self._get_json(LATEST)
        if latest:
            tried.add(latest["file"])
            if res := self._try_load(latest):
                return res
            log.warning("latest checkpoint %s unusable, trying older ones", latest["file"])
        for key in reversed(self._list_ckpt_keys()):
            name = key.rsplit("/", 1)[1]
            if name in tried:
                continue
            meta = self._get_json(name.removesuffix(".pt") + ".json")
            if meta is None:  # no sidecar -> upload never completed, can't verify
                continue
            if res := self._try_load(meta):
                return res
        return None

    def load_best(self) -> dict[str, Any] | None:
        meta = self._get_json(BEST_META)
        if meta is None:
            return None
        res = self._try_load({"file": BEST, "sha256": meta["sha256"], "step": meta["step"]})
        return res.state if res else None
