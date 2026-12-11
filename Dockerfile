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
ENV AGENTCH_DATA_DIR=/data \
    PYTHONUNBUFFERED=1
VOLUME ["/data"]
EXPOSE 8080
CMD ["agentch", "serve", "--host", "0.0.0.0", "--port", "8080"]
