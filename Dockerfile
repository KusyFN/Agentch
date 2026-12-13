# Stages:
#   base         - the minimal Agentch image (no optional dependencies). Unchanged contents.
#   diarization  - base + the pinned optional extra agentch[diarization] (sherpa-onnx). Built
#                  only when a build asks for `--target diarization`
#                  (docker-compose.diarization.yml does, for the worker only).
#   voice-reference-pilot
#                - diarization + the optional extra agentch[voice-references] (cryptography), for
#                  the offline operator CLI `agentch voice-reference-pilot` only. Built only by an
#                  explicit `--target voice-reference-pilot`; no Compose file, service or default
#                  build refers to it. See docs/voice-reference-pilot-image.md.
#   runtime      - the default final target: plain base. `docker build .` and the base
#                  docker-compose.yml build this, so the optional stages are skipped (BuildKit).
# No stage downloads model files; diarization and embedding models are operator-provided bind mounts.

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


FROM diarization AS voice-reference-pilot
USER root
# Reuses the diarization stage's pinned, wheel-only sherpa-onnx and adds the voice-references extra
# (lower bound in pyproject.toml). Wheels only, so no compiler is needed or installed. The build checks
# package metadata and imports the pure-Python pilot module (which loads cryptography's AESGCM binding);
# it neither runs the CLI nor imports the sherpa-onnx native module, and fetches no model or key.
RUN pip install --no-cache-dir --only-binary=:all: ".[diarization,voice-references]" \
    && python -I -c "import importlib.metadata as m, sys; s = m.version('sherpa-onnx'); c = m.version('cryptography'); print('sherpa-onnx', s, 'cryptography', c); sys.exit(s != '1.13.7' or int(c.split('.')[0]) < 46)" \
    && python -I -c "import agentch.voice_reference_pilot" \
    && pip check
USER agentch
# The inherited CMD would start the HTTP API; this image is for the operator CLI only. With no
# arguments it prints the CLI help and exits. EXPOSE 8080 is inherited metadata; never publish it
# (no -p or -P) for this image.
CMD ["agentch", "voice-reference-pilot", "--help"]


# Default final target: the plain base image, without the optional extra.
FROM base AS runtime
