"""Unit tests for checkpoint.py against an in-memory S3 (moto)."""

from __future__ import annotations

import json

import boto3
import pytest
import torch
from moto import mock_aws

from checkpoint import LATEST, CheckpointManager, CheckpointUploadError, ckpt_name
from model import SmallCNN

BUCKET = "checkpoints"
JOB = "job-123"


@pytest.fixture
def s3():
    with mock_aws():
        client = boto3.client("s3", region_name="us-east-1")
        client.create_bucket(Bucket=BUCKET)
        yield client


def make_state(seed: int = 0, step: int = 10) -> dict:
    torch.manual_seed(seed)
    model = SmallCNN(in_channels=3, width=8)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    # one step so the optimizer has momentum buffers worth checking
    model(torch.randn(4, 3, 32, 32)).sum().backward()
    opt.step()
    return {
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "rng_torch": torch.get_rng_state(),
        "epoch": 1,
        "batch_in_epoch": 3,
        "step": step,
        "best_val_loss": 1.5,
    }


def assert_nested_equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_nested_equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            assert_nested_equal(x, y)
    else:
        assert a == b


def latest_json(s3) -> dict | None:
    try:
        return json.loads(s3.get_object(Bucket=BUCKET, Key=f"{JOB}/{LATEST}")["Body"].read())
    except s3.exceptions.NoSuchKey:
        return None


def test_save_then_load_roundtrip(s3, tmp_path):
    mgr = CheckpointManager(s3, JOB, BUCKET, tmp_path / "a")
    state = make_state(step=10)
    res = mgr.save(state, step=10)
    assert res.key == f"{JOB}/{ckpt_name(10)}"
    assert latest_json(s3)["file"] == ckpt_name(10)

    # A fresh pod: empty local dir, so it must come from S3.
    loaded = CheckpointManager(s3, JOB, BUCKET, tmp_path / "b").load_latest()
    assert loaded is not None and loaded.source == "s3" and loaded.step == 10
    assert_nested_equal(state, loaded.state)


def test_load_prefers_verified_local_copy(s3, tmp_path):
    mgr = CheckpointManager(s3, JOB, BUCKET, tmp_path)
    mgr.save(make_state(), step=5)
    loaded = mgr.load_latest()
    assert loaded.source == "local"


def test_no_checkpoint_returns_none(s3, tmp_path):
    assert CheckpointManager(s3, JOB, BUCKET, tmp_path).load_latest() is None


def test_corrupted_latest_is_detected_and_skipped(s3, tmp_path):
    mgr = CheckpointManager(s3, JOB, BUCKET, tmp_path / "a")
    good = make_state(seed=1, step=10)
    mgr.save(good, step=10)
    mgr.save(make_state(seed=2, step=20), step=20)

    # Corrupt the newest file in S3 (bytes changed, latest.json still points to it).
    key = f"{JOB}/{ckpt_name(20)}"
    blob = bytearray(s3.get_object(Bucket=BUCKET, Key=key)["Body"].read())
    blob[len(blob) // 2] ^= 0xFF
    s3.put_object(Bucket=BUCKET, Key=key, Body=bytes(blob))

    loaded = CheckpointManager(s3, JOB, BUCKET, tmp_path / "b").load_latest()
    assert loaded is not None and loaded.step == 10  # fell back to the previous one
    assert_nested_equal(good, loaded.state)


def test_all_corrupted_returns_none(s3, tmp_path):
    mgr = CheckpointManager(s3, JOB, BUCKET, tmp_path / "a")
    mgr.save(make_state(), step=10)
    s3.put_object(Bucket=BUCKET, Key=f"{JOB}/{ckpt_name(10)}", Body=b"garbage")
    assert CheckpointManager(s3, JOB, BUCKET, tmp_path / "b").load_latest() is None


def test_latest_not_updated_when_upload_fails(s3, tmp_path, monkeypatch):
    mgr = CheckpointManager(s3, JOB, BUCKET, tmp_path)
    mgr.save(make_state(step=10), step=10)
    before = latest_json(s3)

    def boom(*a, **kw):
        raise ConnectionError("network down")

    monkeypatch.setattr(s3, "upload_file", boom)
    with pytest.raises(CheckpointUploadError):
        mgr.save(make_state(step=20), step=20)
    assert latest_json(s3) == before  # still points at step 10


def test_latest_not_written_when_first_upload_fails(s3, tmp_path, monkeypatch):
    monkeypatch.setattr(s3, "upload_file", lambda *a, **kw: (_ for _ in ()).throw(TimeoutError()))
    with pytest.raises(CheckpointUploadError):
        CheckpointManager(s3, JOB, BUCKET, tmp_path).save(make_state(), step=1)
    assert latest_json(s3) is None


def test_partial_upload_without_sidecar_is_ignored(s3, tmp_path):
    """A .pt that landed without its sidecar (crash mid-save) must not be used."""
    mgr = CheckpointManager(s3, JOB, BUCKET, tmp_path / "a")
    mgr.save(make_state(step=10), step=10)
    s3.put_object(Bucket=BUCKET, Key=f"{JOB}/{ckpt_name(30)}", Body=b"half a file")
    s3.delete_object(Bucket=BUCKET, Key=f"{JOB}/{LATEST}")  # force the fallback scan
    loaded = CheckpointManager(s3, JOB, BUCKET, tmp_path / "b").load_latest()
    assert loaded.step == 10


def test_retention_keeps_last_three(s3, tmp_path):
    mgr = CheckpointManager(s3, JOB, BUCKET, tmp_path, keep_last=3)
    for step in (10, 20, 30, 40, 50):
        mgr.save(make_state(step=step), step=step)
    keys = sorted(o["Key"] for o in s3.list_objects_v2(Bucket=BUCKET, Prefix=f"{JOB}/ckpt-")["Contents"])
    assert keys == sorted(f"{JOB}/ckpt-{s:08d}.{ext}" for s in (30, 40, 50) for ext in ("pt", "json"))
    assert [p.name for p in tmp_path.glob("ckpt-*.pt")] == [ckpt_name(50)]


def test_best_roundtrip(s3, tmp_path):
    mgr = CheckpointManager(s3, JOB, BUCKET, tmp_path / "a")
    assert mgr.load_best() is None
    state = {"model": make_state()["model"], "val_loss": 0.7}
    mgr.save_best(state, 0.7, step=100)
    assert_nested_equal(state, CheckpointManager(s3, JOB, BUCKET, tmp_path / "b").load_best())


def test_invalid_job_id(s3, tmp_path):
    with pytest.raises(ValueError):
        CheckpointManager(s3, "a/b", BUCKET, tmp_path)
