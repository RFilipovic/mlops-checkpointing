"""Create a Kubeflow Trainer TrainJob for train.py and wait for it.

Used by the KFP `train` component (in-cluster) and by `make train` (from your machine):

    python training/trainjob.py submit --job-id demo-1 --epochs 3 --wait
    python training/trainjob.py delete --job-id demo-1
"""

from __future__ import annotations

import argparse
import re
import sys
import time

GROUP, VERSION, PLURAL = "trainer.kubeflow.org", "v1alpha1", "trainjobs"
NAMESPACE = "ckpt-jobs"
RUNTIME = "torch-ckpt"


def trainjob_name(job_id: str) -> str:
    """Stable, DNS-safe TrainJob name for a JOB_ID (same JOB_ID -> same TrainJob)."""
    s = re.sub(r"[^a-z0-9-]+", "-", job_id.lower()).strip("-")
    return f"train-{s}"[:40].rstrip("-")


def build_trainjob(job_id: str, env: dict[str, str], image: str | None = None) -> dict:
    trainer: dict = {"env": [{"name": k, "value": str(v)} for k, v in {"JOB_ID": job_id, **env}.items()]}
    if image:
        trainer["image"] = image
    return {
        "apiVersion": f"{GROUP}/{VERSION}",
        "kind": "TrainJob",
        "metadata": {
            "name": trainjob_name(job_id),
            "namespace": NAMESPACE,
            "labels": {"mlops-ckpt/job-id": trainjob_name(job_id).removeprefix("train-")},
        },
        "spec": {"runtimeRef": {"name": RUNTIME, "kind": "TrainingRuntime"}, "trainer": trainer},
    }


def _clients():
    from kubernetes import client, config

    try:
        config.load_incluster_config()
    except config.ConfigException:
        config.load_kube_config()
    return client.CustomObjectsApi(), client.CoreV1Api()


def submit(job_id: str, env: dict[str, str], image: str | None = None) -> str:
    """Create the TrainJob, or reuse it if it already exists (e.g. the pipeline step was retried)."""
    from kubernetes.client.exceptions import ApiException

    custom, _ = _clients()
    body = build_trainjob(job_id, env, image)
    name = body["metadata"]["name"]
    try:
        custom.create_namespaced_custom_object(GROUP, VERSION, NAMESPACE, PLURAL, body)
        print(f"created TrainJob {NAMESPACE}/{name} for JOB_ID={job_id}", flush=True)
    except ApiException as e:
        if e.status != 409:
            raise
        print(f"TrainJob {NAMESPACE}/{name} already exists, attaching to it", flush=True)
    return name


def wait(name: str, poll_s: float = 10.0, timeout_s: float = 6 * 3600) -> None:
    """Block until the TrainJob is Complete (return) or Failed (raise).
    Prints every new training pod it sees, so restarts are visible in the pipeline logs."""
    custom, core = _clients()
    seen: dict[str, str] = {}
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        tj = custom.get_namespaced_custom_object(GROUP, VERSION, NAMESPACE, PLURAL, name)
        pods = core.list_namespaced_pod(NAMESPACE, label_selector=f"jobset.sigs.k8s.io/jobset-name={name}")
        for p in sorted(pods.items, key=lambda p: p.metadata.creation_timestamp):
            phase = p.status.phase
            if seen.get(p.metadata.name) != phase:
                seen[p.metadata.name] = phase
                print(f"pod {p.metadata.name} on {p.spec.node_name or '-'}: {phase}", flush=True)
        conds = {c["type"]: c for c in tj.get("status", {}).get("conditions", [])}
        if conds.get("Complete", {}).get("status") == "True":
            print(f"TrainJob {name} complete after {len(seen)} pod(s)", flush=True)
            return
        if conds.get("Failed", {}).get("status") == "True":
            raise RuntimeError(f"TrainJob {name} failed: {conds['Failed'].get('message')}")
        time.sleep(poll_s)
    raise TimeoutError(f"TrainJob {name} did not finish within {timeout_s}s")


def delete(job_id: str) -> None:
    custom, _ = _clients()
    custom.delete_namespaced_custom_object(GROUP, VERSION, NAMESPACE, PLURAL, trainjob_name(job_id))


def _cli() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("submit")
    s.add_argument("--job-id", required=True)
    s.add_argument("--wait", action="store_true")
    s.add_argument("--image")
    s.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="extra env for train.py, e.g. --env EPOCHS=3 --env DATASET=mnist",
    )
    d = sub.add_parser("delete")
    d.add_argument("--job-id", required=True)
    a = ap.parse_args()
    if a.cmd == "delete":
        delete(a.job_id)
        return 0
    env = dict(kv.split("=", 1) for kv in a.env)
    name = submit(a.job_id, env, a.image)
    if a.wait:
        wait(name)
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
