"""Filesystem layout for audio. Only this module turns stored relative paths into real paths.

Layout under the audio root:
    originals/<recording_id><ext>      uploaded bytes, unchanged
    chunks/<recording_id>/<index>.wav  speech-only derivatives sent to the provider
    incoming/<random>.part             uploads being received (never referenced by the DB)
"""

from __future__ import annotations

import os
import shutil
import time
import uuid
from pathlib import Path

INCOMING_MAX_AGE_SECONDS = 24 * 60 * 60


class StoragePathError(ValueError):
    """A relative path would resolve outside the audio root."""


class AudioStore:
    def __init__(self, root: Path) -> None:
        self._root = root

    def ensure_layout(self) -> None:
        for directory in (self._root, self._root / "originals", self._root / "chunks", self._root / "incoming"):
            directory.mkdir(parents=True, exist_ok=True)
            os.chmod(directory, 0o700)

    def new_incoming_path(self) -> Path:
        return self._root / "incoming" / f"{uuid.uuid4().hex}.part"

    @staticmethod
    def original_relpath(recording_id: str, extension: str) -> str:
        return f"originals/{recording_id}{extension}"

    @staticmethod
    def chunk_relpath(recording_id: str, chunk_index: int) -> str:
        return f"chunks/{recording_id}/{chunk_index:04d}.wav"

    def resolve(self, relative_path: str) -> Path:
        root = self._root.resolve()
        candidate = (root / relative_path).resolve()
        if candidate == root or not candidate.is_relative_to(root):
            raise StoragePathError(f"path escapes the audio root: {relative_path!r}")
        return candidate

    def prepare_file(self, relative_path: str) -> Path:
        """Resolves a path for writing and creates its private parent directory."""
        path = self.resolve(relative_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(path.parent, 0o700)
        return path

    def adopt_incoming(self, incoming: Path, relative_path: str) -> Path:
        destination = self.prepare_file(relative_path)
        os.replace(incoming, destination)
        os.chmod(destination, 0o600)
        return destination

    def delete_file(self, relative_path: str) -> None:
        self.resolve(relative_path).unlink(missing_ok=True)

    def delete_chunk_dir(self, recording_id: str) -> None:
        """Removes every chunk file of a recording, including ones never registered in the DB."""
        directory = self.resolve(f"chunks/{recording_id}")
        if directory.exists():
            shutil.rmtree(directory)

    def sweep_incoming(self, max_age_seconds: float = INCOMING_MAX_AGE_SECONDS) -> int:
        """Deletes partial uploads left behind by crashed requests. Uses filesystem time on purpose."""
        cutoff = time.time() - max_age_seconds
        removed = 0
        for path in (self._root / "incoming").glob("*.part"):
            if path.stat().st_mtime < cutoff:
                path.unlink(missing_ok=True)
                removed += 1
        return removed
