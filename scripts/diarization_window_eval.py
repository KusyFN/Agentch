"""Offline multi-window diarization evaluation CLI (see agentch/diarization_window_eval.py).

Reads ONLY a provided, programmatically generated validation WAV (16 kHz mono 16-bit PCM,
at most 180 s); never use it with real conversation recordings. Models are given by explicit
absolute paths; nothing is downloaded. Model load and inference run in an isolated child
process under a wall-clock timeout. Output is one JSON object of counts and sample offsets
(no paths, labels, cluster numbers, text or PCM).

    python scripts/generate_diarization_eval_wav.py /tmp/agentch-eval/synthetic.wav
    python scripts/diarization_window_eval.py --wav /tmp/agentch-eval/synthetic.wav \
        --segmentation-model /abs/segmentation.onnx --embedding-model /abs/embedding.onnx
"""

from __future__ import annotations

import sys

from agentch.diarization_window_eval import main

if __name__ == "__main__":
    sys.exit(main())
