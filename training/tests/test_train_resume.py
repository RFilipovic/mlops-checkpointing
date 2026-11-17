"""End-to-end check of train.py's resume logic on the `fake` dataset (no cluster needed):
a run interrupted by SIGTERM and restarted ends with exactly the same weights as an
uninterrupted run."""

from __future__ import annotations

import os
import signal
import threading

import boto3
import pytest
import torch
from moto import mock_aws

import train
from checkpoint import CheckpointManager


@pytest.fixture
def env(tmp_path, monkeypatch):
    with mock_aws():
        s3 = boto3.client("s3", region_name="us-east-1")
        s3.create_bucket(Bucket="checkpoints")
        monkeypatch.setattr(train, "make_s3_client", lambda: s3)
        base = {
            "DATASET": "fake",
            "EPOCHS": "2",
            "BATCH_SIZE": "64",
            "MAX_STEPS_PER_EPOCH": "8",
            "CKPT_EVERY_N_STEPS": "3",
            "LOG_EVERY_N_STEPS": "100",
            "NUM_WORKERS": "0",
            "TORCH_THREADS": "1",
            "DATA_DIR": str(tmp_path / "data"),
        }
        for k, v in base.items():
            monkeypatch.setenv(k, v)
        yield s3, tmp_path, monkeypatch


def final_weights(s3, job_id, tmp_path):
    res = CheckpointManager(s3, job_id, "checkpoints", tmp_path / "verify").load_latest()
    return res.step, res.state["model"]


def test_sigterm_then_resume_matches_uninterrupted(env, capsys):
    s3, tmp, mp = env

    mp.setenv("JOB_ID", "straight")
    mp.setenv("CKPT_LOCAL_DIR", str(tmp / "c1"))
    assert train.main() == 0
    step_a, w_a = final_weights(s3, "straight", tmp)

    # Interrupted run: SIGTERM ourselves after the 5th optimizer step.
    mp.setenv("JOB_ID", "interrupted")
    mp.setenv("CKPT_LOCAL_DIR", str(tmp / "c2"))
    real_step = torch.optim.SGD.step
    calls = {"n": 0}

    def step_and_maybe_signal(self, *a, **kw):
        out = real_step(self, *a, **kw)
        calls["n"] += 1
        if calls["n"] == 5:
            os.kill(os.getpid(), signal.SIGTERM)
        return out

    mp.setattr(torch.optim.SGD, "step", step_and_maybe_signal)
    assert threading.current_thread() is threading.main_thread()
    assert train.main() == train.EXIT_SIGTERM
    out = capsys.readouterr().out
    assert "SIGTERM_RECEIVED" in out and "CHECKPOINT_SAVED step=5 " in out
    mp.setattr(torch.optim.SGD, "step", real_step)

    # "New pod": fresh local dir, so the state must come from S3.
    mp.setenv("CKPT_LOCAL_DIR", str(tmp / "c3"))
    assert train.main() == 0
    out = capsys.readouterr().out
    assert "RESUMED_FROM step=5 " in out and "source=s3" in out

    step_b, w_b = final_weights(s3, "interrupted", tmp)
    assert step_a == step_b == 16
    for k in w_a:
        assert torch.allclose(w_a[k].float(), w_b[k].float(), atol=1e-6), k


def test_restart_after_completion_is_noop(env, capsys):
    s3, tmp, mp = env
    mp.setenv("JOB_ID", "done")
    mp.setenv("CKPT_LOCAL_DIR", str(tmp / "c"))
    assert train.main() == 0
    assert train.main() == 0
    assert "already finished" in capsys.readouterr().out
