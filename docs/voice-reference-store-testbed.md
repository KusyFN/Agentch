# Voice reference store lifecycle testbed (Issue #66, tests only)

[日本語](voice-reference-store-testbed.ja.md)

`tests/test_voice_reference_store_lifecycle.py` is a **test-only** testbed. It is not a reference store and must
not be copied into `agentch/` or supported as one. It runs the existing pure policy
([eligibility](voice-reference-eligibility.md)) against real SQLite transactions, so the persistence rules of the
[proposal](voice-reference-reuse-policy.md) can be checked as executable cases before implementing the production store.

What it does **not** add or use:

- No production code, setting, schema, route, CLI, API, MCP tool or dependency. Production defaults are unchanged:
  nothing persists a derived feature.
- No audio, vector, ciphertext, key or real identity. Each test creates its own temporary SQLite file under
  `tmp_path`. The payload is a fixed ASCII string such as `TEST-ONLY-OPAQUE-DUMMY-PAYLOAD-1`. The column name
  `fake_sealed_payload` only marks where a sealed envelope would go; nothing is sealed.
- No real ledger. `SyntheticExternalWitness` is an in-memory counter that stands in for the revocation authority
  outside the database. It is not durable, verified or tamper-evident, and it does not hold stop event content.

## Flow

1. **Retain.** In one write transaction, the testbed loads the consent, tombstones, live references and the
   applied checkpoint from the database. It reads the authoritative checkpoint from the witness at the decision
   time and calls `check_retain`. Only if the policy allows does it insert the binding and the payload, in the
   same commit.
2. **Use.** A fresh connection stands in for a restart. The gate loads the binding, consent, tombstones and
   applied checkpoint in one read snapshot and calls `check_match`. It reads the payload table only after an
   allowed decision. The tests' `gate` helper traces the SQL and asserts that a refused decision never reads the
   payload table.
3. **Stop.** The witness records the stop first. Then one local commit marks the consent revoked (for a
   revocation), writes one tombstone per reference, deletes those payloads and sets the applied checkpoint.
   Replaying an applied stop changes nothing.

## What the tests show

| Case | Result |
| --- | --- |
| Retain, close, reopen | The gate allows and returns the same dummy payload. |
| Retain without a matching consent | Refused (`reuse_consent_missing`); nothing is written. |
| Crash between the binding and payload inserts | Rolled back; neither row exists. |
| Consent expired | Refused (`reuse_consent_expired`) before the payload is read. |
| Audio deadline passed, consent still valid | Refused (`audio_expired`). The gate no longer permits access; expiry does not delete the payload. |
| Consent revoked | Both payloads are deleted, and the gate refuses with `reference_ended`. |
| One reference erased | Only that payload is deleted; the other reference still opens. |
| Crash during revocation, before commit | Rolled back, payloads remain, but the gate refuses with `ledger_not_current` until the stop is replayed. |
| Restore a snapshot taken before revocation | The gate refuses access to the restored file with `ledger_not_current`, because the witness is ahead. |

## Boundaries (not implemented)

- **Payloads are not sealed or authenticated.** The restored file still holds the stale dummy bytes, and a test
  asserts this by reading the table directly. Only the gate refuses them. Nothing stops a reader that bypasses the
  gate. Encryption is left to the change that implements it.
- **The latest checkpoint is not enforced on every copy.** The gate compares the witness with the copy it opens.
  Nothing forces the live file, a backup or a restored copy through the gate, and nothing reapplies the ledger to
  a restored copy.
- **The witness's authority is assumed, not proven.** A boundary test passes a second witness that never saw the
  stop. It matches the restored file, so the policy allows. Freshness holds only if the authoritative checkpoint
  comes from outside everything being restored.
- No sweeper deletes payloads when consent or audio expires; the gate refuses them at use time.
- The proposed retention exception (references outliving routine audio expiry) is not modelled.
