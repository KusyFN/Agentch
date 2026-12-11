"""Filesystem layout for audio. Only this module turns stored relative paths into real paths.

Layout under the audio root:
    originals/<recording_id><ext>      uploaded bytes, unchanged
    chunks/<recording_id>/<index>.wav  speech-only derivatives sent to the provider
    incoming/<random>.part             uploads being received (never referenced by the DB)
"""

from __future__ import annotations

import os
import shutil
import stat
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

    def _deletion_path(self, relative_path: str) -> Path | None:
        """Lexical path for destructive operations; never follows links below the audio root.

        resolve() follows symlinks, so a redirected component could make a delete land on another
        recording's audio. Here the path is built from the stored components only: no absolute paths,
        empty, '.' or '..' components, and every directory between the root and the final component must
        be a real directory (lstat), otherwise StoragePathError is raised and nothing is touched.
        Returns None when an intermediate directory is missing (nothing to delete). The root itself is
        resolved once, so an operator may place the whole audio root behind a link.
        """
        parts = relative_path.split("/")
        if relative_path.startswith("/") or any(p in ("", ".", "..") or "\\" in p for p in parts):
            raise StoragePathError("path is not a plain relative path")
        path = self._root.resolve()
        for part in parts[:-1]:
            path = path / part
            try:
                mode = os.lstat(path).st_mode
            except FileNotFoundError:
                return None
            if not stat.S_ISDIR(mode):  # S_ISDIR is false for a symlink under lstat
                raise StoragePathError("a directory component is a link or not a directory")
        return path / parts[-1]

    def delete_file(self, relative_path: str) -> None:
        path = self._deletion_path(relative_path)
        if path is not None:
            path.unlink(missing_ok=True)  # a final-component link is removed itself, never its target

    def delete_chunk_dir(self, recording_id: str) -> None:
        """Removes every chunk file of a recording, including ones never registered in the DB."""
        directory = self._deletion_path(f"chunks/{recording_id}")
        if directory is None:
            return
        try:
            mode = os.lstat(directory).st_mode
        except FileNotFoundError:
            return
        if not stat.S_ISDIR(mode):
            raise StoragePathError("chunk directory is a link or not a directory")
        # rmtree does not follow links inside the tree; raises OSError on the first undeletable entry.
        shutil.rmtree(directory)

    def chunk_dir_names(self) -> list[str]:
        """Names of the direct children of chunks/ (one directory listing, no recursion).

        Raises OSError if chunks/ exists but cannot be listed; entries that cannot be inspected are skipped.
        """
        chunks = self._root / "chunks"
        names: list[str] = []
        try:
            with os.scandir(chunks) as iterator:
                entries = list(iterator)
        except FileNotFoundError:
            return []
        for entry in entries:
            try:
                if entry.is_dir(follow_symlinks=False):
                    names.append(entry.name)
            except OSError:
                continue
        return names

    def sweep_incoming(self, max_age_seconds: float = INCOMING_MAX_AGE_SECONDS) -> int:
        """Deletes partial uploads left behind by crashed requests. Uses filesystem time on purpose.

        Per-file failures (a file vanishing concurrently, a permission error) are skipped so one bad
        entry never aborts the sweep; the next sweep retries it.
        """
        cutoff = time.time() - max_age_seconds
        removed = 0
        for path in (self._root / "incoming").glob("*.part"):
            try:
                if path.stat().st_mtime < cutoff:
                    path.unlink()
                    removed += 1
            except OSError:  # includes FileNotFoundError from a concurrent removal
                continue
        return removed
