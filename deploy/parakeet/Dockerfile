FROM rust:1.90-slim-trixie@sha256:618466f4caae45cd6b7b6adfa98764ad462aacf67e7149c6d277c625da9f1282 AS builder

RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
      build-essential \
      ca-certificates \
      cmake \
      glslc \
      libvulkan-dev \
      ninja-build \
      spirv-headers \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN cargo build --locked --release

FROM python:3.11-slim-trixie@sha256:78b39ef14d8e2b4d71f8dc304f1328c37df95fe0ef99477c2ae6bd3d03784553

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
      ca-certificates \
      libgomp1 \
      libstdc++6 \
      libvulkan1 \
      mesa-vulkan-drivers \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir \
    fastapi==0.141.1 \
    numpy==2.4.6 \
    pydantic==2.13.4 \
    python-multipart==0.0.32 \
    uvicorn==0.52.2 \
    websockets==16.1.1

RUN useradd --uid 1000 --create-home app \
    && mkdir -p /app /models \
    && chown -R app:app /app

COPY --from=builder /build/target/release/parakeet-http-worker /app/parakeet-worker
COPY --chown=app:app server.py /app/server.py

USER app
EXPOSE 8004
ENTRYPOINT ["python3", "/app/server.py"]
