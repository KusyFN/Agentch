"""Filesystem layout for audio. Only this module turns stored relative paths into real paths.

Layout under the audio root:
    originals/<recording_id><ext>      uploaded bytes, unchanged
    chunks/<recording_id>/<index>.wav  speech-only derivatives (in-memory test path)
    chunks/<recording_id>/generation-<n>/<index>.wav  streamed derivatives, one dir per lease generation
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

    # --- generation-isolated chunk directories (streaming path) -------------------------------
    #
    # chunks/<recording_id>/generation-<lease_generation>/<index>.wav. A lease generation is claimed by
    # exactly one worker, so each such directory has exactly one writer. Streamed chunk files are
    # only ever written, and (unless registered) deleted, inside the writer's own generation directory;
    # the recording directory as a whole is removed only by the retention purge.

    @staticmethod
    def generation_dir_relpath(recording_id: str, generation: int) -> str:
        if not isinstance(generation, int) or isinstance(generation, bool) or generation < 0:
            raise StoragePathError("generation must be a non-negative int")
        return f"chunks/{recording_id}/generation-{generation}"

    @classmethod
    def generation_chunk_relpath(cls, recording_id: str, generation: int, chunk_index: int) -> str:
        return f"{cls.generation_dir_relpath(recording_id, generation)}/{chunk_index:04d}.wav"

    def create_generation_dir(self, recording_id: str, generation: int) -> Path:
        """Creates a fresh private directory for one lease generation; refuses links and existing dirs.

        Fails with FileExistsError if the directory already exists, so a writer never adopts files it
        did not create. Retries a few times if a concurrent empty-directory removal of the recording
        directory (rmdir_recording_dir_if_empty) races with the creation.
        """
        relative = self.generation_dir_relpath(recording_id, generation)
        for _ in range(5):
            recording_dir = self._deletion_path(f"chunks/{recording_id}")  # validates chunks/ is a real dir
            if recording_dir is None:
                raise FileNotFoundError("chunks directory is missing")
            try:
                os.mkdir(recording_dir, 0o700)
            except FileExistsError:
                pass
            directory = self._deletion_path(relative)  # raises if the recording dir is a link
            if directory is None:
                continue  # recording dir vanished between mkdir and check; retry
            try:
                os.mkdir(directory, 0o700)
            except FileNotFoundError:
                continue
            os.chmod(directory, 0o700)
            return directory
        raise OSError("could not create the generation chunk directory")

    def delete_generation_dir(self, recording_id: str, generation: int) -> None:
        """Removes exactly one generation directory (lexical path, no links followed). Missing is fine."""
        path = self._deletion_path(self.generation_dir_relpath(recording_id, generation))
        if path is None:
            return
        try:
            mode = os.lstat(path).st_mode
        except FileNotFoundError:
            return
        if not stat.S_ISDIR(mode):
            raise StoragePathError("generation directory is a link or not a directory")
        shutil.rmtree(path)

    def rmdir_recording_dir_if_empty(self, recording_id: str) -> None:
        """Removes chunks/<recording_id> only if it is an empty real directory (atomic rmdir)."""
        path = self._deletion_path(f"chunks/{recording_id}")
        if path is None:
            return
        try:
            if stat.S_ISDIR(os.lstat(path).st_mode):
                os.rmdir(path)
        except OSError:  # not empty, gone, or not removable: leave it
            pass

    def generation_numbers(self, recording_id: str) -> list[int]:
        """Generations with a real directory chunks/<recording_id>/generation-<int>. Other entries are ignored."""
        directory = self._deletion_path(f"chunks/{recording_id}/x")
        if directory is None:
            return []
        numbers: list[int] = []
        try:
            with os.scandir(directory.parent) as iterator:
                entries = list(iterator)
        except (FileNotFoundError, NotADirectoryError):
            return []
        for entry in entries:
            name = entry.name
            if not name.startswith("generation-"):
                continue
            digits = name[len("generation-"):]
            if not digits.isascii() or not digits.isdigit() or str(int(digits)) != digits:
                continue
            try:
                if entry.is_dir(follow_symlinks=False):
                    numbers.append(int(digits))
            except OSError:
                continue
        return sorted(numbers)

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
