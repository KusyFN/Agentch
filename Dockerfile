# Stages:
#   base         - the minimal Agentch image (no optional dependencies). Unchanged contents.
#   diarization  - base + the pinned optional extra agentch[diarization] (sherpa-onnx). Built
#                  only when a build asks for `--target diarization`
#                  (docker-compose.diarization.yml does, for the worker only).
#   runtime      - the default final target: plain base. `docker build .` and the base
#                  docker-compose.yml build this, so the optional stage is skipped (BuildKit).
# No stage downloads model files; diarization models are operator-provided bind mounts.

FROM python:3.12-slim AS base

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 10001 agentch \
    && mkdir /data \
    && chown agentch:agentch /data \
    && chmod 700 /data

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY agentch ./agentch
RUN pip install --no-cache-dir .

USER agentch
# numpy's BLAS/OpenMP pools size themselves from the host CPU count, which a container
# CPU quota does not hide. Agentch's numpy work is elementwise, so one thread is enough
# and keeps the process count well under the Compose pids_limit.
ENV AGENTCH_DATA_DIR=/data \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1
VOLUME ["/data"]
EXPOSE 8080
CMD ["agentch", "serve", "--host", "0.0.0.0", "--port", "8080"]


FROM base AS diarization
# Installing needs root (site-packages is root-owned); the image runs as uid 10001 again below.
USER root
# The version pin lives in pyproject.toml ([project.optional-dependencies] diarization).
# sherpa-onnx must come from a prebuilt wheel (bundled onnxruntime): no compiler or other
# build dependency is installed, so an architecture without a wheel fails the build instead
# of compiling. The version is checked from package metadata only; the native module is not
# imported at build time and no model is fetched.
RUN pip install --no-cache-dir --only-binary=:all: ".[diarization]" \
    && python -c "import importlib.metadata as m, sys; v = m.version('sherpa-onnx'); print('sherpa-onnx', v); sys.exit(v != '1.13.7')" \
    && pip check
USER agentch


# Default final target: the plain base image, without the optional extra.
FROM base AS runtime
