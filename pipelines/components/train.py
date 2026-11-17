from kfp import dsl

from pipelines.components.common import IMAGE


@dsl.component(base_image=IMAGE, install_kfp_package=False)
def train(
    job_id: str,
    dataset_uri: str,
    dataset: str,
    epochs: int,
    ckpt_every_n_steps: int,
    ckpt_enabled: bool,
    max_steps_per_epoch: int,
) -> str:
    """Create a TrainJob for this pipeline run and wait until it finishes.

    JOB_ID is the pipeline run ID, so it stays the same however often the training pod
    (or this step) is restarted; restarted pods resume from s3://checkpoints/<JOB_ID>/.
    """
    import trainjob

    print(f"dataset: {dataset_uri}", flush=True)
    env = {
        "DATASET": dataset,
        "EPOCHS": epochs,
        "CKPT_EVERY_N_STEPS": ckpt_every_n_steps,
        "CKPT_ENABLED": str(ckpt_enabled).lower(),
        "MAX_STEPS_PER_EPOCH": max_steps_per_epoch,
    }
    name = trainjob.submit(job_id, {k: str(v) for k, v in env.items()})
    trainjob.wait(name)
    return job_id
