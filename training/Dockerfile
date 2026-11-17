# One image for the training job and the KFP pipeline steps (prepare_data/train/evaluate).
# Runs as root on purpose: the KFP v2 launcher writes artifacts under /minio, /s3, ... at the
# filesystem root.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

COPY requirements.txt /tmp/requirements.txt
RUN pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
        -r /tmp/requirements.txt

WORKDIR /app
COPY checkpoint.py data.py model.py train.py trainjob.py /app/
CMD ["python", "/app/train.py"]
