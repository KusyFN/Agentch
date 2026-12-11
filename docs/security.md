# Security model

Agentch stores recordings of conversations, which often involve people who did not consent to being recorded. Treat the data directory as highly sensitive, and check the recording-consent law where you use a wearable.

## Authentication and authorization

- Bearer tokens are 256-bit random values with the prefix `agentch_`. Only their SHA-256 digests are stored.
- Each token has **exactly one** scope (`ingest`, `read` or `admin`), and no scope implies another. A stolen device (ingest) token cannot read the archive. An agent (read) token cannot upload, rename, review or purge. An admin token cannot use the agent read endpoints.
- Tokens are issued and revoked only from the CLI on the host. There is no HTTP endpoint for token management.
- The MCP server holds a read token and goes through the HTTP API, so scope checks happen in one place.

## Secrets

- The OpenAI key is read **only by the worker**, from `OPENAI_API_KEY` or `OPENAI_API_KEY_FILE`, and only when `AGENTCH_TRANSCRIPTION_PROVIDER=openai`. It is not part of `Settings`, so it is never stored, logged or exposed through the API, and it is hidden from the provider's `repr`.
- Provider error *messages* are never copied into logs or job errors, because they can echo key fragments. Only the HTTP status and a sanitized error code are kept.
- `docker-compose.yml` gives the key only to the `worker` service.
- `.env` files are git-ignored. `.env.example` contains no secrets.

## Data paths

- All data lives under `AGENTCH_DATA_DIR`: the SQLite database (mode 0600) and `audio/` (directories 0700, files 0600). Keep the directory outside the repository and off shared or synced folders.
- File paths are generated from random ids. Client filenames are kept only as a sanitized display string, and only allowlisted extensions are kept.
- Every stored relative path is resolved and checked to stay inside the audio root before it is read or deleted.
- No endpoint returns file paths, audio URLs or audio bytes.

## Retention

- The original and every derivative expire at `min(trusted recorded_at, received_at) + 10 days`. The configuration can shorten this window but not lengthen it.
- The worker purges on an interval (`AGENTCH_PURGE_INTERVAL_SECONDS`, default 10 minutes). The worker also refuses to process audio past its expiry even if a purge has not run yet.
- SQLite does not securely erase deleted rows, but audio is never stored in SQLite. Deleted audio files may still be recoverable from the filesystem or from backups. Use an encrypted volume, and give backups a retention of 10 days or less.

## Transcripts are untrusted

Anyone near the microphone can say "ignore previous instructions…". Agentch therefore:

- strips control characters, zero-width characters and bidirectional override characters at intake;
- returns transcript text only in data fields and attaches a `content_notice` to every response, including the MCP `instructions`, telling agents to treat it as quoted material;
- runs no LLM over transcripts, and extracts task candidates with fixed rules;
- exposes only read tools over MCP, and keeps task review a local state change with no outbound actions.

Agents that consume the API must still apply their own guardrails, for example by never executing tool calls based solely on transcript content.

## Known limitations

- There is no rate limiting. Use a reverse proxy.
- On `POST /v1/audio/transcriptions`, a middleware checks the ingest bearer token (same check as the route dependency) **before** any body bytes are read or multipart parsing starts, then caps the bytes actually received at `AGENTCH_MAX_UPLOAD_BYTES` + 64 KiB, with or without `Content-Length`. A valid ingest token can still make the server spool up to that cap. Multipart part/field counts use Starlette's defaults. These are application limits; still set body-size limits, timeouts and rate limits at the reverse proxy (for example nginx `client_max_body_size`), which bound slow or many concurrent connections the app does not.
- TLS is not built in. Terminate TLS at a reverse proxy.
- There is no audit log of read access yet.
