"""Offline VAD recall benchmark CLI (see agentch/vad_recall_eval.py and docs/vad-recall-eval.md).

Opt-in experiment; does not change the production pipeline. Local files only.

    python scripts/vad_recall_eval.py --manifest /abs/eval/manifest.json \
        --vad-binary /abs/whisper.cpp/build/bin/whisper-vad-speech-segments \
        --vad-model /abs/models/ggml-silero-v5.1.2.bin
"""

from __future__ import annotations

import sys

from agentch.vad_recall_eval import main

if __name__ == "__main__":
    sys.exit(main())
