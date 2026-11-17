"""Phase 2 check: submit a one-step hello-world pipeline and wait for it."""

import sys

import kfp
from kfp import dsl

sys.path.insert(0, ".")
from pipelines.components.common import IMAGE  # noqa: E402


@dsl.component(base_image=IMAGE, install_kfp_package=False)
def hello(name: str) -> str:
    msg = f"hello {name}"
    print(msg)
    return msg


@dsl.pipeline(name="hello-world")
def hello_pipeline(name: str = "kubeflow"):
    hello(name=name).set_caching_options(False)


if __name__ == "__main__":
    client = kfp.Client(host=sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080")
    run = client.create_run_from_pipeline_func(hello_pipeline, arguments={}, experiment_name="smoke")
    res = client.wait_for_run_completion(run.run_id, timeout=900)
    state = res.state
    print(f"hello-world run {run.run_id}: {state}")
    sys.exit(0 if state == "SUCCEEDED" else 1)
