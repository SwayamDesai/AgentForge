FROM python:3.12-slim-bookworm@sha256:8a7e7cc04fd3e2bd787f7f24e22d5d119aa590d429b50c95dfe12b3abe52f48b

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && pip install --no-cache-dir \
        pytest==8.4.1 \
        pytest-asyncio==1.1.0 \
        coverage==7.9.2 \
        ruff==0.12.3 \
        bandit==1.8.6

WORKDIR /workspace
