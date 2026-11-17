"""Datasets: stored once in s3://datasets/<name>.tar.gz, cached per pod under DATA_DIR.

DATASET can be:
  cifar10 - the real workload
  mnist   - quicker smoke test
  fake    - random images, no download at all (unit tests, quick cluster checks)
"""

from __future__ import annotations

import logging
import tarfile
import tempfile
from pathlib import Path

import torch
from torch.utils.data import Dataset, Subset
from torchvision import datasets, transforms

log = logging.getLogger(__name__)

DATASETS_BUCKET = "datasets"
VAL_FRACTION = 0.1
SPLIT_SEED = 1234  # fixed so train/val split is identical across restarts

_INFO = {
    "cifar10": {"channels": 3, "mean": (0.4914, 0.4822, 0.4465), "std": (0.2470, 0.2435, 0.2616)},
    "mnist": {"channels": 1, "mean": (0.1307,), "std": (0.3081,)},
    "fake": {"channels": 3, "mean": (0.5, 0.5, 0.5), "std": (0.5, 0.5, 0.5)},
}


def num_channels(name: str) -> int:
    return _INFO[name]["channels"]


def dataset_key(name: str) -> str:
    return f"{name}.tar.gz"


# CIFAR-10 mirror on Hugging Face (same 50k/10k images as the original). The original
# server (cs.toronto.edu) runs at ~70 KB/s and stalled our downloads; see DECISIONS D7.
_HF_CIFAR10 = "https://huggingface.co/datasets/uoft-cs/cifar10/resolve/main/plain_text/{split}-00000-of-00001.parquet"
_HF_CIFAR10_SHA256 = {
    "train": "8428b53a88a11ac374111006708df51469e315a22ac6d66470afd9c78d2ae883",
    "test": "841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de",
}
_CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


class _CIFAR10(datasets.CIFAR10):
    """torchvision CIFAR10 that accepts our converted batch files (it normally checks the
    md5 of the original pickles, which a conversion cannot reproduce)."""

    def _check_integrity(self) -> bool:
        base = Path(self.root) / self.base_folder
        return all((base / name).exists() for name, _ in self.train_list + self.test_list)

    def _load_meta(self) -> None:
        import pickle

        with open(Path(self.root) / self.base_folder / self.meta["filename"], "rb") as f:
            self.classes = pickle.load(f, encoding="latin1")[self.meta["key"]]
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}


def _download_cifar10_hf(root: Path) -> None:
    """Download the parquet files, verify sha256, write torchvision's cifar-10-batches-py layout."""
    import hashlib
    import io
    import pickle
    import urllib.request

    import numpy as np
    import pyarrow.parquet as pq
    from PIL import Image

    out = root / "cifar-10-batches-py"
    out.mkdir(parents=True, exist_ok=True)
    for split, sha in _HF_CIFAR10_SHA256.items():
        path = root / f"{split}.parquet"
        log.info("downloading CIFAR-10 %s split from Hugging Face", split)
        with urllib.request.urlopen(_HF_CIFAR10.format(split=split), timeout=60) as r, open(path, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != sha:
            raise RuntimeError(f"CIFAR-10 {split} checksum mismatch: {got}")
        table = pq.read_table(path).to_pydict()
        imgs = np.stack(
            [np.asarray(Image.open(io.BytesIO(i["bytes"])).convert("RGB")) for i in table["img"]]
        )  # N, 32, 32, 3
        data = imgs.transpose(0, 3, 1, 2).reshape(len(imgs), -1)  # torchvision stores N x 3072 (CHW)
        labels = [int(x) for x in table["label"]]
        path.unlink()
        if split == "test":
            batches = {"test_batch": (data, labels)}
        else:  # five train batches of 10k, like the original
            n = len(labels) // 5
            batches = {
                f"data_batch_{i + 1}": (data[i * n : (i + 1) * n], labels[i * n : (i + 1) * n]) for i in range(5)
            }
        for name, (d, lab) in batches.items():
            with open(out / name, "wb") as f:
                pickle.dump({"data": d, "labels": list(lab)}, f)
    with open(out / "batches.meta", "wb") as f:
        pickle.dump({"label_names": _CIFAR10_CLASSES}, f)


def _tv_dataset(name: str, root: Path, train: bool, tf, download: bool) -> Dataset:
    if name == "cifar10":
        if download and not (root / "cifar-10-batches-py" / "batches.meta").exists():
            _download_cifar10_hf(root)
        return _CIFAR10(str(root), train=train, transform=tf, download=False)
    if name == "mnist":
        return datasets.MNIST(str(root), train=train, transform=tf, download=download)
    raise ValueError(name)


def _exists(s3, bucket: str, key: str) -> bool:
    try:
        s3.head_object(Bucket=bucket, Key=key)
        return True
    except Exception:  # noqa: BLE001
        return False


def prepare_dataset(name: str, s3, bucket: str = DATASETS_BUCKET) -> str:
    """Download `name` from the internet once and store it in S3. Idempotent."""
    uri = f"s3://{bucket}/{dataset_key(name)}"
    if name == "fake":
        return uri
    if _exists(s3, bucket, dataset_key(name)):
        log.info("dataset already present: %s", uri)
        return uri
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "root"
        for train in (True, False):
            _tv_dataset(name, root, train, None, download=True)
        archive = Path(tmp) / dataset_key(name)
        with tarfile.open(archive, "w:gz") as tar:
            for p in root.iterdir():
                if p.suffix not in (".gz", ".tar") or p.is_dir():  # skip the downloaded archives
                    tar.add(p, arcname=p.name)
        s3.upload_file(str(archive), bucket, dataset_key(name))
    log.info("uploaded dataset: %s", uri)
    return uri


def fetch_dataset(name: str, s3, data_dir: str | Path, bucket: str = DATASETS_BUCKET) -> Path:
    """Make sure the extracted dataset is in data_dir (download from S3 if needed)."""
    root = Path(data_dir) / name
    marker = root / ".complete"
    if name == "fake" or marker.exists():
        return root
    root.mkdir(parents=True, exist_ok=True)
    archive = root / dataset_key(name)
    s3.download_file(bucket, dataset_key(name), str(archive))
    with tarfile.open(archive) as tar:
        tar.extractall(root, filter="data")
    archive.unlink()
    marker.touch()
    return root


def build_datasets(name: str, root: Path, augment: bool = True) -> tuple[Dataset, Dataset, Dataset]:
    """(train, val, test). Val is a fixed 10% slice of the official train split."""
    info = _INFO[name]
    norm = transforms.Normalize(info["mean"], info["std"])
    eval_tf = transforms.Compose([transforms.ToTensor(), norm])
    if name == "cifar10" and augment:
        train_tf = transforms.Compose(
            [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor(), norm]
        )
    else:
        train_tf = eval_tf

    if name == "fake":
        full_train = datasets.FakeData(2000, (3, 32, 32), 10, transform=train_tf, random_offset=0)
        full_eval = datasets.FakeData(2000, (3, 32, 32), 10, transform=eval_tf, random_offset=0)
        test = datasets.FakeData(500, (3, 32, 32), 10, transform=eval_tf, random_offset=10_000)
    else:
        full_train = _tv_dataset(name, root, True, train_tf, download=False)
        full_eval = _tv_dataset(name, root, True, eval_tf, download=False)
        test = _tv_dataset(name, root, False, eval_tf, download=False)

    n = len(full_train)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(SPLIT_SEED)).tolist()
    n_val = int(n * VAL_FRACTION)
    return Subset(full_train, perm[n_val:]), Subset(full_eval, perm[:n_val]), test
