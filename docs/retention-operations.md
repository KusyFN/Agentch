# Retention purge: failure handling and recovery

`purge_expired_audio` (dedicated `agentch retention` scheduler, worker loop in
`AGENTCH_RETENTION_MODE=worker`, `POST /v1/admin/retention/purge`, `agentch purge`) deletes the
original and every derivative chunk of recordings whose `audio_expires_at_ms` has passed.
Transcript text, speakers, tasks and provenance are never deleted.

## Guarantees

- **Per-file progress.** Each registered `audio_files` row is marked deleted right after its
  file is unlinked. A later run only retries what is still live, so `files_deleted` is not
  double-counted.
- **Purged means gone.** `recordings.audio_purged_at_ms` is set only when every registered file
  *and* `chunks/<recording_id>/` (including unregistered chunks) were removed. On any
  `OSError` the recording stays unpurged and is retried by the next run.
- **Isolation.** A failure on one recording is logged (recording id + exception class only,
  never a path) and the loop continues with the next recording and the incoming sweep.
- **Jobs.** Queued/running jobs of an expired recording are failed even if deletion failed;
  the worker also refuses expired recordings on its own.
- **Pass-1 checkpoints (schema 11).** The small streaming analysis row of an expired recording
  (`streaming_analysis_checkpoints`, no audio or text) is deleted in the same transaction that
  fails its jobs, even if a file deletion failed; triggers also delete it when the recording is
  marked purged or its original deleted, and refuse new rows for purged recordings. Every run
  also deletes any left over for purged or expired recordings. See `docs/operations.md`.
- **Late derivatives.** If chunks (or `audio_files` rows) appear for an already purged
  recording, later runs delete them. Only `chunks/` child directories whose name equals a
  purged recording id are touched; unknown names and active recordings are left alone.
- **Incoming sweep.** `incoming/*.part` older than 24 h are deleted; entries that vanish or
  cannot be removed are skipped and retried next run.

## `PurgeReport` semantics

Unchanged fields. `recordings_purged` counts recordings this run marked purged (a recording
whose deletion failed, or that a concurrent run marked first, is not counted). `files_deleted` counts registered rows newly marked
deleted in this run, including late rows of already purged recordings.

## Known limitations / crash windows

- Crash between unlinking a file and marking its row: the next run unlinks the missing file
  (no-op) and marks it; no data exposure.
- A worker that writes a chunk after the purge removed the directory leaves audio on disk
  until the next purge run (bounded by `purge_interval_seconds`).
- The dedicated scheduler bounds a cycle to 1000 *database-selected* expired recordings, in
  (deadline, id) order after a rotation cursor. A full selected batch, whether its deletions
  succeeded or not, advances the cursor and continues after 1 s; a short batch wraps to the
  earliest deadline and waits the regular interval. Persistently failing recordings therefore
  never starve later ones, and are retried once per pass. The late-derivative and incoming
  sweeps still run on every cycle. One-shot runs (`agentch purge`, admin route, worker mode)
  keep the previous unbounded, earliest-first selection.
- A cycle in which any selected recording could not be deleted is `degraded`: the status file
  reports `recordings_failed_last_cycle` and `recordings_with_deletion_failures` (counts only)
  alongside the normal report, `agentch retention --once` exits 1, and `--check` stays
  unhealthy until those recordings have been purged by a later attempt or another purge. The
  failing set is held in memory, so after a restart it is rebuilt as rows are retried.
- Scheduling, locking and fail-closed rules of `agentch retention`: see
  [operations.md](operations.md#retention-scheduler).
- A persistent failure (e.g. wrong ownership) keeps expired audio on disk until an operator
  fixes permissions; it is visible as `audio_retention.purged == false` past `expires_at`,
  as WARNING logs and, with the dedicated scheduler, as an unhealthy `--check`. There is no
  other alerting.
- Orphaned `originals/` files without a DB row are **not** scanned or deleted; doing so
  safely would race with intake adopting a file before its row commits. `incoming/` relies on
  the 24 h mtime TTL only.
- **Links are refused, never followed.** Deletion builds paths lexically from the stored
  relative path (no absolute paths, `.`/`..`/empty components) under the audio root, which is
  resolved once (the root itself may sit behind a link). Every directory component below the
  root (`originals/`, `chunks/`, `chunks/<id>/`) must be a real directory per `lstat`;
  otherwise the delete raises `StoragePathError`, nothing is touched, the recording stays
  unpurged and a WARNING is logged until an operator removes the link. A link as the *final*
  component of a registered file is unlinked itself, not its target. `rmtree` does not follow
  links inside a chunk directory. Writes (`prepare_file`) still use `resolve()`.
- Residual race: the checks are check-then-act, not `openat`-based. A local process that can
  swap a directory for a link between the check and the unlink could still redirect it; the
  audio root is expected to be private (0700) to the service user.
- If `chunks/` cannot be listed (e.g. permissions), the late-derivative scan is skipped with a
  WARNING; expired recordings and the incoming sweep still run.
- Chunk directory names are matched against the DB in batches of 500 to stay under SQLite's
  bound-parameter limit.
- Overlapping runs (worker + manual) may both attempt the same file; unlinking is idempotent
  and both counters use the UPDATE rowcount, so each file and recording is counted by exactly
  one run.
