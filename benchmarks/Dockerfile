FROM python:3.11-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends gcc libc6-dev \
 && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --no-cache-dir numpy zstandard safetensors \
 && python -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && python -m pip install --no-cache-dir --no-deps zipnn

WORKDIR /workspace
