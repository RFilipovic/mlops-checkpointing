"""Shared settings for all pipeline components."""

# The app image (training/Dockerfile) already contains kfp, torch, boto3 and our modules.
IMAGE = "mlops-ckpt/app:0.1.0"
S3_SECRET = "s3-credentials"
S3_ENV = {"S3_ENDPOINT": "S3_ENDPOINT", "S3_ACCESS_KEY": "S3_ACCESS_KEY", "S3_SECRET_KEY": "S3_SECRET_KEY"}
