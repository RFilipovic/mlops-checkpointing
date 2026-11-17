from kfp import dsl

from pipelines.components.common import IMAGE


@dsl.component(base_image=IMAGE, install_kfp_package=False)
def prepare_data(dataset: str) -> str:
    """Put the dataset into s3://datasets/<dataset>.tar.gz (skipped if already there)."""
    import logging

    from checkpoint import make_s3_client
    from data import prepare_dataset

    logging.basicConfig(level=logging.INFO)
    return prepare_dataset(dataset, make_s3_client())
