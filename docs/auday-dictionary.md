# Auday 1.3 dictionary compatibility (experimental)

Auday 1.3.0 advertises a transcription dictionary for local, cloud and self-hosted transcription.
Its [published self-hosted API guide](https://auday.ai/blog-self-hosted-asr) describes the
multipart transport but does not specify a dictionary field. A real iPhone's silent "Connect
& Save" probe carried only file, model, response format and two timestamp granularities;
no dictionary field was observed. This does not establish what a normal upload sends.
Agentch continues ignoring arbitrary incoming hints by default.

## Observe the request shape first

Temporarily set `AGENTCH_AUDAY_FORM_DIAGNOSTICS=true` on the API in an isolated instance
or an explicitly approved canary; restart only that API. The default is false.
An authenticated Auday intake logs one `auday_form_shape` entry listing counts of fixed,
allowlisted field names and a count of unrecognized parts. A bare connection test may
differ from an ordinary upload. No field values, original filenames, arbitrary field names,
recording IDs, audio contents, credentials or transcripts are added to the log. This uses
the already-parsed multipart form and does not modify intake, deduplication, async or sync
responses. It does not measure dictionary accuracy.

For example, inspect the log for `'keywords[]': 2`, `'prompt': 1`, or
`unknown_parts`; these are structural counts, not a sample of actual vocabulary. An
unrecognized name is deliberately not printed because arbitrary keys can contain sensitive
data. Use only synthetic audio in a disposable test environment. Turn the flag back off
after the bounded test. Do not forward unverified client text to a provider.

## Optional dictionary independently configured on the worker

The [OpenAI file transcription guide](https://developers.openai.com/api/docs/guides/speech-to-text)
documents repeated multipart `keywords[]` fields for `gpt-transcribe`.
This independent fallback allows an operator to configure an explicit vocabulary without
a schema change or a change to the phone's connection. It does **not** automatically synchronize
the Auday dictionary.

- Create a private UTF-8 text file with one literal term per line (blank lines ignored).
  Example terms in a synthetic test: `FableWidget` and `架空用語`.
- Set `AGENTCH_TRANSCRIPTION_KEYWORDS_FILE` in the **worker only**, or use the
  `docker-compose.keywords.yml` overlay and set
  `AGENTCH_TRANSCRIPTION_KEYWORDS_HOST_FILE` to the private host file.
- Use only the OpenAI provider and exact `gpt-transcribe` model. The opt-in is disabled
  when no path is supplied; invalid nonempty configuration stops the worker before claiming jobs.
- Agentch trims each line and deduplicates terms. It rejects malformed UTF-8, more than 32
  nonblank entries, entries over 80 characters, control characters and angle brackets, or
  a file over 4 KiB. Neither file contents nor paths appear in configuration errors.
- The configured terms are sent as context with each speech chunk to the configured provider.
  Enable only for terms relevant to the recordings and authorized for that provider.
  Terms are not stored in the recording database. Terms do not identify a speaker, and
  a hint is not proof a word was spoken. No extra transcription call is made.
- Restart the worker after editing the file; the new vocabulary applies to future provider
  calls (including unfinished jobs), not already transcribed chunks. To roll back,
  remove the overlay/configuration and restart the worker. Never reprocess historical
  recordings solely to apply vocabulary changes without operator approval.

With opt-in enabled, compare synthetic speech containing the terms and unrelated speech
not containing them; inspect word errors and false insertions, not just whether the provider
returned successfully. Mock transport tests verify the encoding and the worker path, not
live model accuracy or actual Auday dictionary serialization.

No production deployment, raw audio retention change, speaker attribution, or transcript
feed change is implied. Follow the existing canary and rollback guides.
