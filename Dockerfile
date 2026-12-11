FROM python:3.12-slim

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
