# Bounded span embedding (Issue #66, building block, not wired in)

Two modules compute one speaker embedding for one explicitly selected short span of a local WAV file:

* `agentch/wav_span.py`: `read_wav_span(path, start_ms, end_ms)` reads only that span from a trusted canonical WAV.
* `agentch/voice_embedding.py`: `extract_span_embedding(...)` checks the span, calls an embedding backend
  and validates the vector. `build_sherpa_embedding_backend(...)` loads a local sherpa-onnx model.

`read_wav_span_from_descriptor(fd, ...)` and `embed_wav_span(...)` apply the same rules to a descriptor the
caller opened and to an already read span. The library-only probe in
[voice-reference-probe.md](voice-reference-probe.md) uses them.

**Nothing in the service calls these modules yet.** The worker, API, MCP server, database, CLI, scheduler and
diarizer do not use them. They add no setting, default, download, persistence or enrollment, and the default and Docker
behavior are unchanged. Tests use only generated tones and a fake `sherpa_onnx` module
(`tests/test_voice_embedding.py`).

## Usage

```python
from pathlib import Path
from agentch.voice_embedding import build_sherpa_embedding_backend, extract_span_embedding
from agentch.voice_match_preview import SpanQuality

backend = build_sherpa_embedding_backend(Path("/srv/models/embedding.onnx"), expected_sha256="<64 lowercase hex>")
feature = extract_span_embedding(
    Path("/srv/audio/source.wav"), start_ms=61_000, end_ms=66_000,
    span=SpanQuality(speech_ms=4_500, overlap=False, noisy=False),  # established by the caller
    backend=backend,
)
query = feature.to_query_voice("rec_...")  # input for agentch.voice_match_preview.preview_voice_match
```

## Input rules

| Item | Rule |
| --- | --- |
| WAV format | Only RIFF/WAVE with a 16-byte PCM `fmt ` chunk, mono, 16 kHz, 16-bit. Stereo, other rates, 8/24/32-bit, float, `WAVE_FORMAT_EXTENSIBLE` and RF64 are refused. Nothing is converted, and the whole file is never decoded as a fallback. |
| File | The path must be absolute. The file is opened with `O_NOFOLLOW` and must be a regular file. The source may be up to 18 hours long. |
| Preflight | The header is parsed from the first 64 KiB. The declared data chunk must fit inside the file, or the file is refused as truncated. The span must lie inside the recording and is never clamped. |
| Read | The reader seeks to the span and reads exactly its bytes. A short read (the file shrank after the preflight) is refused. |
| Span length | The span must be 3 to 15 s long. A longer span is refused, not trimmed. |
| Span quality | The caller passes `SpanQuality`. A span flagged `overlap` or `noisy`, or with `speech_ms` below 3 s or above the span length, is refused before the file is opened. |
| Signal | The span is refused when less than 1 s of 20 ms frames reach -50 dBFS (silence or near silence). Loud audio is not evidence of a single speaker; only the caller's flags cover that. |
| Vector | The vector must have the model's dimension, be finite, have components within 1e6 and a norm of at least 1e-6. It is returned as a read-only float64 array. |

## Model file and trust assumption

`build_sherpa_embedding_backend` imports sherpa-onnx (pinned 1.13.7, extra `agentch[diarization]`) only when it
is called. It loads the model on CPU with one thread and never downloads anything. The model is checked as follows.

* The path must be absolute, end in `.onnx`, and contain no symlinked component or `..`.
* The file is opened with `O_NOFOLLOW`, must be a regular file of at most 256 MiB, and is hashed with SHA-256 in
  1 MiB chunks from that open descriptor. A digest different from `expected_sha256` is refused.
* sherpa-onnx loads the model by path. After loading, the path must still name the same file (device, inode,
  size and modification time).

The last check detects a file swap between hashing and loading but cannot prevent every swap. The model directory
must therefore be writable only by the operator and must not change while the process runs. The digest becomes
`ExtractorSpec.fingerprint`, so vectors from different model files are never compared by the preview.

## Privacy

`SpanEmbedding` is an in-memory value. Its vector is excluded from `repr` and equality. Error messages contain no
paths, audio values or vector values, and exceptions from sherpa-onnx are reduced to their type name. The modules
write no logs.

## Native check (optional, run separately)

The automated tests do not load the native library. To check the real binding, an operator can run the following
in an environment with `agentch[diarization]` and a previously reviewed embedding model:

1. Generate a synthetic 16 kHz mono int16 WAV with `wave`, for example a 4 s tone with light noise.
2. Record the model's SHA-256 (`shasum -a 256 model.onnx`).
3. Call `build_sherpa_embedding_backend(model, digest)` and then `extract_span_embedding(wav, 0, 3_000, SpanQuality(3_000, False, False), backend)`.
4. Confirm that `feature.vector.shape == (backend.spec.dimension,)` and that the values are finite.

This check confirms only that the binding runs. It does not measure accuracy on real speech.

A manual macOS ARM64 check with sherpa-onnx 1.13.7 and the existing reviewed ERes2Net model used synthetic
Japanese audio. The same six seconds were put in a standalone WAV and at the end of a sparse ten-hour
WAV (1,152,000,044 logical bytes). The vectors matched, the silent start was refused, and the isolated
process peaked at about 245 MiB RSS including model loading. This measures a single selected span on
macOS, not the throughput or memory of a complete ten-hour job or a Linux deployment.

## Not yet done

* No caller selects spans, and nothing decides overlap or noise automatically.
* There is no enrollment, storage, encryption, retention or revocation of vectors.
* The thresholds in `voice_match_preview` are still uncalibrated (see [voice-match-preview.md](voice-match-preview.md)).
* No worker, HTTP or MCP integration exists, and no untrusted or user-uploaded waveform is accepted.
