from kfp import dsl

from pipelines.components.common import IMAGE


@dsl.component(base_image=IMAGE, install_kfp_package=False)
def evaluate(job_id: str, dataset: str, metrics: dsl.Output[dsl.Metrics]) -> float:
    """Load best.pt from s3://checkpoints/<job_id>/, report test accuracy, publish the
    model to s3://models/<job_id>/model.pt."""
    import tempfile

    import torch
    from torch.utils.data import DataLoader

    import data
    from checkpoint import CheckpointManager, make_s3_client
    from model import SmallCNN
    from train import evaluate as run_eval

    s3 = make_s3_client()
    tmp = tempfile.mkdtemp()
    best = CheckpointManager(s3, job_id, local_dir=f"{tmp}/ckpt").load_best()
    if best is None:
        raise RuntimeError(f"no best.pt for job {job_id}")

    root = data.fetch_dataset(dataset, s3, f"{tmp}/data")
    _, _, test_ds = data.build_datasets(dataset, root)
    model = SmallCNN(in_channels=data.num_channels(dataset))
    model.load_state_dict(best["model"])
    torch.set_num_threads(2)
    test_loss, test_acc = run_eval(model, DataLoader(test_ds, batch_size=256))
    print(f"TEST step={best['step']} loss={test_loss:.4f} accuracy={test_acc:.4f}", flush=True)

    path = f"{tmp}/model.pt"
    torch.save({"model": best["model"], "dataset": dataset, "test_accuracy": test_acc}, path)
    s3.upload_file(path, "models", f"{job_id}/model.pt")

    metrics.log_metric("test_accuracy", test_acc)
    metrics.log_metric("test_loss", test_loss)
    metrics.log_metric("best_val_loss", float(best["val_loss"]))
    metrics.log_metric("best_step", int(best["step"]))
    return test_acc
