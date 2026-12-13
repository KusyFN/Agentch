# CI-ONLY test layer for .github/workflows/voice-reference-pilot-image-smoke.yml. Never pushed, never deployed.
#
# It starts from the locally built `voice-reference-pilot` image (passed as PILOT_IMAGE; there is no default, so a
# missing argument fails the build) and adds only what the synthetic chunk-hint tests need on top of it: pytest and the
# repository's tests/ directory. httpx is already a runtime dependency of the image (pyproject.toml) and is not
# reinstalled here. The repository Dockerfile, its stages and pyproject.toml are not touched.
#
# The build context is NOT the repository root: the workflow assembles a temporary directory holding only this file
# and a copy of tests/ (the root .dockerignore excludes tests/ from every production build and stays that way).
# No model, key, config, archive or recording is copied in; the tests synthesize tones under pytest's tmp_path.
ARG PILOT_IMAGE
FROM ${PILOT_IMAGE}

USER root
# Exact pin, wheels only. pytest is the only package added; `pip check` confirms it fits the pilot image's set.
RUN pip install --no-cache-dir --only-binary=:all: "pytest==8.3.5" \
    && python -I -c "import httpx, pytest, cryptography.hazmat.primitives.ciphers.aead" \
    && pip check
COPY tests /opt/agentch-tests/tests
USER agentch
WORKDIR /opt/agentch-tests
# Fail instead of skipping if the voice-references extra were missing (same switch as the regression workflow).
ENV AGENTCH_REQUIRE_VOICE_REFERENCES=1
# -B and no cache provider: the root file system is read-only. Passed tests' tmp_path trees are deleted as the run
# goes, so the /tmp tmpfs only needs room for a few synthetic worlds at a time.
CMD ["python", "-I", "-B", "-m", "pytest", "-p", "no:cacheprovider", "-q", "-rfEs", \
     "-o", "tmp_path_retention_policy=failed", "tests/test_voice_chunk_hint_pilot.py"]
