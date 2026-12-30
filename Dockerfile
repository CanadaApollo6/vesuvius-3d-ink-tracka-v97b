# Vesuvius Challenge $150,000 3D Ink Detection Prize — Track A v9.7b
# Clean-room reproducible CUDA container (single-cube independent inference <= 2.5 mm)
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime@sha256:77f17f843507062875ce8be2a6f76aa6aa3df7f9ef1e31d9d7432f4b0f563dee

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RUN apt-get update && apt-get install -y --no-install-recommends \
        git curl ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY src/ /app/src/
COPY inputs/ /app/inputs/
COPY provenance/ /app/provenance/
COPY training_regions.csv /app/training_regions.csv
COPY LICENSE NOTICE.md README.md SUBMISSION_WRITEUP.md Dockerfile SHA256SUMS.txt /app/

ENV PYTHONPATH=/app/src \
    TRACKA_ROOT=/app
ENTRYPOINT ["python", "/app/src/v9_runner.py"]
CMD ["--help"]
