# syntax=docker/dockerfile:1.7
# Two images from one file, matching the two processes of the GPU deployment (see README):
#   engine  maya3.server, the official GPU engine (CUDA 12.8, Python 3.12, torch 2.8.0+cu128)
#   api     this repo's adapter (CPU only, Python 3.12); the default target
# Build: docker build --target engine -t maya-engine .   and   docker build -t maya-api .
# Run both together with docker-compose.yml.

# ---------- engine source ----------
FROM alpine/git:latest AS engine-src
# Pin the engine to a commit so rebuilds are reproducible; bump deliberately.
ARG MAYA3_REF=c6b376868e268551d065c4206193e96257bef4a1
RUN git clone https://github.com/MayaResearch/maya2-native /src \
 && git -C /src checkout --quiet "$MAYA3_REF" \
 && rm -rf /src/.git

# ---------- engine ----------
FROM nvidia/cuda:12.8.1-base-ubuntu24.04 AS engine
# torch's cu128 wheels bundle the CUDA libraries; the host only needs the NVIDIA driver.
# gcc: triton compiles its kernel launchers at runtime.
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3.12 python3.12-venv gcc libc6-dev libsndfile1 ca-certificates \
 && rm -rf /var/lib/apt/lists/*

ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models
RUN python3.12 -m venv /opt/venv

# Editable install: the engine reads <repo>/configs at runtime, so the source tree stays in place.
COPY --from=engine-src /src /opt/maya3
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -e "/opt/maya3[server]" --extra-index-url https://download.pytorch.org/whl/cu128

# Model weights (~5.6 GB) download into HF_HOME on first start; mount a volume there to keep them.
RUN mkdir -p /models && chown ubuntu:ubuntu /models
USER ubuntu
WORKDIR /opt/maya3
EXPOSE 8080

# 503 while loading and warming up, 200 when ready. First start includes the weight download.
HEALTHCHECK --interval=15s --timeout=5s --start-period=15m --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=4).status != 200)"

# No authentication on this server: publish it only on a private network, never to clients.
ENTRYPOINT ["python", "-m", "maya3.server"]
CMD ["--ckpt", "maya-research/maya2-native", "--host", "0.0.0.0", "--port", "8080", \
     "--max-seats", "224", "--busy-frac", "0.6", "--ws-max-contexts", "8"]

# ---------- api build ----------
FROM python:3.12-slim AS api-build
COPY --from=ghcr.io/astral-sh/uv:0.9.26 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project
COPY main.py ./
COPY maya_tts ./maya_tts
COPY static ./static

# ---------- api ----------
FROM python:3.12-slim AS api
RUN useradd --system --uid 10001 --no-create-home app
COPY --from=api-build --chown=app:app /app /app
WORKDIR /app
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    MAYA_BACKEND=maya3 \
    HOST=0.0.0.0 \
    PORT=8000 \
    MAYA3_URL=ws://engine:8080/v1/tts/stream
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status != 200)"
CMD ["python", "main.py"]
