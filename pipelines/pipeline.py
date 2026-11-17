"""prepare_data -> train (TrainJob with checkpointing) -> evaluate."""

from kfp import dsl, kubernetes

from pipelines.components.common import S3_ENV, S3_SECRET
from pipelines.components.evaluate import evaluate
from pipelines.components.prepare_data import prepare_data
from pipelines.components.train import train


def _s3(task):
    kubernetes.use_secret_as_env(task, secret_name=S3_SECRET, secret_key_to_env=S3_ENV)
    return task


@dsl.pipeline(name="mlops-ckpt", description="PyTorch training with checkpoint/resume on Kubeflow")
def ckpt_pipeline(
    dataset: str = "cifar10",
    epochs: int = 10,
    ckpt_every_n_steps: int = 100,
    ckpt_enabled: bool = True,
    max_steps_per_epoch: int = 0,
):
    data_task = _s3(prepare_data(dataset=dataset))
    data_task.set_cpu_limit("1").set_memory_limit("2Gi")

    train_task = train(
        # Pipeline run UUID: stable for the whole run, never the pod name.
        job_id=dsl.PIPELINE_JOB_ID_PLACEHOLDER,
        dataset_uri=data_task.output,
        dataset=dataset,
        epochs=epochs,
        ckpt_every_n_steps=ckpt_every_n_steps,
        ckpt_enabled=ckpt_enabled,
        max_steps_per_epoch=max_steps_per_epoch,
    )
    # This step only waits; if its own pod dies, the retry re-attaches to the same TrainJob.
    train_task.set_caching_options(False).set_retry(3).set_cpu_limit("500m").set_memory_limit("512Mi")

    eval_task = _s3(evaluate(job_id=train_task.output, dataset=dataset))
    eval_task.set_caching_options(False).set_cpu_limit("2").set_memory_limit("2Gi")
