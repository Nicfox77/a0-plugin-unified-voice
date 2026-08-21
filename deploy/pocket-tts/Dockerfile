FROM python:3.11-slim-bookworm@sha256:d29f48a31a8b408ed19272ca1e7b10ebae13b240a27e862d3d4217c528e2e0c3

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/data/hf \
    HUGGINGFACE_HUB_CACHE=/data/hf/hub

RUN apt-get update \
    && apt-get install --yes --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --no-cache-dir \
      --index-url https://download.pytorch.org/whl/cpu \
      torch==2.8.0

COPY requirements.txt /tmp/requirements.txt
RUN python3 -m pip install --no-cache-dir -r /tmp/requirements.txt \
    && python3 -m pip install --no-cache-dir --no-deps pocket-tts==2.1.0 \
    && python3 -m pip check \
    && rm /tmp/requirements.txt

RUN useradd --uid 1000 --create-home app \
    && mkdir -p /app /data/hf /models/voices \
    && chown -R app:app /app /data

COPY --chown=app:app server.py /app/server.py

USER app
EXPOSE 8001
ENTRYPOINT ["python3", "/app/server.py"]

