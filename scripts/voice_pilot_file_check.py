"""Local-only, read-only file check for a future consented solo voice measurement (Issue #66).

This is the step after the synthetic intake (``voice_pilot_intake_smoke.py``): before anything else happens to them,
the operator hands over three separately captured WAV files, two as references and one as a blind query, and this
command checks each file by its bytes and checks that the roles do not share a file or its content.

``check --reference FILE --reference FILE --query FILE --operator-attests-separate-capture``
  * Exactly two ``--reference`` and one ``--query``. Each FILE must be an absolute, normalized path without symbolic
    links anywhere (``realpath`` equals the path) and must name a regular file. FIFOs, devices, sockets and
    directories are refused before they are opened. The file is opened read-only with ``O_NOFOLLOW`` and
    ``O_NONBLOCK`` and the opened descriptor must be the same file (device and inode) that was checked.
  * Only one byte layout is accepted: the canonical 44-byte header (``RIFF``, ``WAVE``, a 16-byte PCM ``fmt `` chunk
    with format tag 1, one channel, 16 000 Hz, 32 000 bytes per second, block align 2, 16 bits), then one ``data``
    chunk that ends exactly at the end of the file, with the RIFF length equal to the file size minus 8. Any other
    chunk (``LIST``, ``INFO``, ``id3 ``, ``bext``, ``iXML``, ``cue `` ...), before or after ``data``, and any trailing
    byte is refused, because each can carry metadata such as names, dates, devices or locations.
  * Duration must be between MIN_DURATION_MS and MAX_DURATION_MS (whole samples). The file size is checked against
    these bounds before reading (``file_size_out_of_bounds``), and at most that size plus one byte is read, so memory
    stays bounded.
  * A change during the read is refused: the descriptor's size, modification time, change time, device and inode
    must be the same before and after the read, the read must hit end of file exactly at the size, and the path must
    still name the same file afterwards.
  * Across roles, the same file (same device and inode, also through a hard link) and the same content (equal bytes)
    are refused. The content comparison uses a SHA-256 kept in memory only.
  * ``--operator-attests-separate-capture`` is required. It records the operator's statement that the three files
    were captured in separate sessions from one consenting speaker. Byte checks cannot prove separate capture, the
    speaker's identity or consent: two different files can still be the same session re-encoded or another person.

Output: one JSON object with fixed codes, roles and per-role durations only. It never contains a path, a file name,
audio, a hash, a speaker name or recognized text, and no error message contains them either. Nothing is written,
copied, renamed, normalized, resampled, enrolled, retained or sent anywhere: the inputs are only opened read-only
(the file system may still update an access time). The command imports only the standard library and opens no
socket.

In-process callers (only ``voice_pilot_e2e_support.py`` so far) use ``snapshot_roles``: the same checks, plus the exact bytes
that passed, kept in memory so that a later step never reopens a path.

Exit 0: all three files passed; 2: refused (the first failing check is reported).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import struct
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

CHECK_FORMAT = "agentch.voice-pilot-file-check.v1"

SAMPLE_RATE = 16_000
CHANNELS = 1
BITS_PER_SAMPLE = 16
BLOCK_ALIGN = CHANNELS * BITS_PER_SAMPLE // 8
BYTE_RATE = SAMPLE_RATE * BLOCK_ALIGN
WAVE_FORMAT_PCM = 1
CANONICAL_HEADER_BYTES = 44  # RIFF(12) + "fmt "(8 + 16) + "data"(8)
# A reference or query recording must hold at least one pilot span (3 to 15 s, see voice-reference-pilot.md) and stay
# short enough to read whole into memory: 120 s is 3 840 000 bytes of PCM.
MIN_DURATION_MS = 3_000
MAX_DURATION_MS = 120_000
MIN_FILE_BYTES = CANONICAL_HEADER_BYTES + BYTE_RATE * MIN_DURATION_MS // 1000
MAX_FILE_BYTES = CANONICAL_HEADER_BYTES + BYTE_RATE * MAX_DURATION_MS // 1000

ROLES = ("reference_1", "reference_2", "query")
# What this command deliberately does not do; each is a separate, later step with its own approval.
NOT_PERFORMED = ("normalization", "copy_or_retention", "enrollment", "matching", "transcription", "sharing")


class FileCheckRefused(Exception):
    """A check failed. ``code`` is fixed and ``role`` is one of ROLES or None; neither holds a path or content."""

    def __init__(self, code: str, role: str | None, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.role = role


@dataclass(frozen=True)
class CheckedFile:
    """What is kept of one checked file. ``content_sha256`` stays in memory for the duplicate check only."""

    role: str
    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int
    content_sha256: bytes = field(repr=False)
    frames: int

    @property
    def duration_ms(self) -> int:
        return self.frames * 1000 // SAMPLE_RATE


@dataclass(frozen=True)
class VerifiedSnapshot:
    """The checked files and, per role, the exact bytes that passed, each read once and kept in memory only.

    A later in-process step uses ``content`` instead of opening the paths again, so a file replaced or edited after
    the check cannot reach it. ``content`` is excluded from ``repr`` so that audio never ends up in a log line.
    """

    files: tuple[CheckedFile, ...]
    content: Mapping[str, bytes] = field(repr=False)


# --- one file --------------------------------------------------------------------------------------------------------


def _require_plain_path(raw: str, role: str) -> str:
    if not raw or "\x00" in raw or not os.path.isabs(raw) or os.path.normpath(raw) != raw:
        raise FileCheckRefused("path_invalid", role, f"{role}: give an absolute, normalized path")
    if os.path.realpath(raw) != raw:
        # Also catches a symbolic link as the last component and a symbolic link in a parent directory.
        raise FileCheckRefused("path_symlink", role, f"{role}: the path contains a symbolic link "
                                                     "(on macOS write /private/tmp/... instead of /tmp/...)")
    return raw


def _lstat_regular(path: str, role: str) -> os.stat_result:
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        raise FileCheckRefused("file_missing", role, f"{role}: the file does not exist") from None
    if stat.S_ISLNK(info.st_mode):
        raise FileCheckRefused("path_symlink", role, f"{role}: the file is a symbolic link")
    if not stat.S_ISREG(info.st_mode):
        raise FileCheckRefused("file_not_regular", role, f"{role}: not a regular file")
    return info


def _same_snapshot(a: os.stat_result, b: os.stat_result) -> bool:
    return (a.st_dev, a.st_ino, a.st_size, a.st_mtime_ns, a.st_ctime_ns) == (
        b.st_dev, b.st_ino, b.st_size, b.st_mtime_ns, b.st_ctime_ns)


def _read_exactly(fd: int, size: int, role: str) -> bytes:
    """Reads ``size`` bytes and then requires end of file; never more than ``size + 1`` bytes in total."""
    chunks = []
    remaining = size
    while remaining > 0:
        chunk = os.read(fd, min(remaining, 1 << 20))
        if not chunk:
            raise FileCheckRefused("file_changed", role, f"{role}: the file shrank while it was read")
        chunks.append(chunk)
        remaining -= len(chunk)
    if os.read(fd, 1):
        raise FileCheckRefused("file_changed", role, f"{role}: the file grew while it was read")
    return b"".join(chunks)


def _read_stable(path: str, role: str) -> tuple[os.stat_result, bytes]:
    """Opens without following links or blocking, and refuses any change between the checks and the read."""
    checked = _lstat_regular(path, role)
    if not MIN_FILE_BYTES <= checked.st_size <= MAX_FILE_BYTES:
        raise FileCheckRefused("file_size_out_of_bounds", role, f"{role}: the file size is outside the bounds of "
                                                                f"{MIN_DURATION_MS} to {MAX_DURATION_MS} ms")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        raise FileCheckRefused("file_unreadable", role, f"{role}: the file could not be opened read-only") from None
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or not _same_snapshot(checked, before):
            raise FileCheckRefused("file_changed", role, f"{role}: the file changed between the check and the open")
        data = _read_exactly(fd, before.st_size, role)
        after = os.fstat(fd)
    finally:
        os.close(fd)
    if not _same_snapshot(before, after):
        raise FileCheckRefused("file_changed", role, f"{role}: the file changed while it was read")
    if not _same_snapshot(after, _lstat_regular(path, role)):
        raise FileCheckRefused("file_changed", role, f"{role}: the path names another file after the read")
    return after, data


def _canonical_frames(data: bytes, role: str) -> int:
    """Number of samples in a canonical 16 kHz mono PCM16 WAV; refuses every other layout and any extra byte."""
    riff, riff_size, wave_id = struct.unpack_from("<4sI4s", data, 0)
    if riff != b"RIFF" or wave_id != b"WAVE":
        raise FileCheckRefused("not_riff_wave", role, f"{role}: not a RIFF/WAVE file (RF64 is not supported)")
    fmt_id, fmt_size = struct.unpack_from("<4sI", data, 12)
    if fmt_id != b"fmt " or fmt_size != 16:
        raise FileCheckRefused("layout_not_canonical", role, f"{role}: the first chunk must be a 16-byte PCM 'fmt ' "
                                                             "chunk (no LIST or other chunk before it)")
    tag, channels, rate, byte_rate, block_align, bits = struct.unpack_from("<HHIIHH", data, 20)
    if (tag, channels, rate, byte_rate, block_align, bits) != (
            WAVE_FORMAT_PCM, CHANNELS, SAMPLE_RATE, BYTE_RATE, BLOCK_ALIGN, BITS_PER_SAMPLE):
        raise FileCheckRefused("format_unsupported", role, f"{role}: only 16 kHz mono 16-bit integer PCM is accepted")
    data_id, data_size = struct.unpack_from("<4sI", data, 36)
    if data_id != b"data":
        raise FileCheckRefused("layout_not_canonical", role, f"{role}: the 'data' chunk must follow 'fmt ' directly")
    if CANONICAL_HEADER_BYTES + data_size != len(data) or riff_size != len(data) - 8:
        raise FileCheckRefused("trailing_bytes", role, f"{role}: the data chunk and the RIFF length must end exactly "
                                                       "at the end of the file (no trailing chunk or byte)")
    if data_size % BLOCK_ALIGN:
        raise FileCheckRefused("layout_not_canonical", role, f"{role}: the data chunk holds a partial sample")
    frames = data_size // BLOCK_ALIGN
    if not SAMPLE_RATE * MIN_DURATION_MS <= frames * 1000 <= SAMPLE_RATE * MAX_DURATION_MS:
        raise FileCheckRefused("duration_out_of_bounds", role, f"{role}: the duration is outside "
                                                               f"{MIN_DURATION_MS} to {MAX_DURATION_MS} ms")
    return frames


def _check_file_keeping_bytes(raw_path: str, role: str) -> tuple[CheckedFile, bytes]:
    """Checks one file and returns it with the exact bytes that passed (read once, read-only)."""
    try:
        path = _require_plain_path(raw_path, role)
        info, data = _read_stable(path, role)
    except OSError:
        raise FileCheckRefused("file_unreadable", role, f"{role}: the file could not be read") from None
    frames = _canonical_frames(data, role)
    checked = CheckedFile(role=role, device=info.st_dev, inode=info.st_ino, size=info.st_size,
                          mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns, content_sha256=hashlib.sha256(data).digest(), frames=frames)
    return checked, data


def check_file(raw_path: str, role: str) -> CheckedFile:
    """Checks one file. Reads it once, read-only; raises FileCheckRefused with a fixed code on the first failure."""
    checked, _ = _check_file_keeping_bytes(raw_path, role)
    return checked


# --- roles -----------------------------------------------------------------------------------------------------------


def snapshot_roles(references: Sequence[str], queries: Sequence[str]) -> VerifiedSnapshot:
    """Checks two references and one query, refuses a file or content shared by any two roles, and keeps the bytes.

    Each path is opened exactly once. Nothing is written; the bytes exist only in the returned object.
    """
    if len(references) != 2 or len(queries) != 1:
        raise FileCheckRefused("role_count_invalid", None, "give exactly two --reference files and one --query file")
    checked: list[CheckedFile] = []
    content: dict[str, bytes] = {}
    for role, raw_path in zip(ROLES, (*references, *queries)):
        current, data = _check_file_keeping_bytes(raw_path, role)
        for earlier in checked:
            if (earlier.device, earlier.inode) == (current.device, current.inode):
                raise FileCheckRefused("duplicate_file", current.role,
                                       f"{current.role}: the same file is already given as {earlier.role}")
            if earlier.content_sha256 == current.content_sha256:
                raise FileCheckRefused("duplicate_content", current.role,
                                       f"{current.role}: the same content is already given as {earlier.role}")
        checked.append(current)
        content[role] = data
    return VerifiedSnapshot(files=tuple(checked), content=MappingProxyType(content))


def check_roles(references: Sequence[str], queries: Sequence[str]) -> list[CheckedFile]:
    """Checks two references and one query, then refuses a file or content shared by any two roles."""
    return list(snapshot_roles(references, queries).files)


def summary(checked: Sequence[CheckedFile]) -> dict[str, object]:
    """The only output of a passing check: fixed codes, roles and durations, nothing that identifies a file."""
    return {
        "ok": True,
        "code": "files_checked",
        "format": CHECK_FORMAT,
        "files": {item.role: {"duration_ms": item.duration_ms} for item in checked},
        "separate_capture": "operator_attested_not_verified",
        "speaker_identity": "not_verified",
        "not_performed": list(NOT_PERFORMED),
    }


# --- command line ----------------------------------------------------------------------------------------------------


class PrivateArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        # argparse's default diagnostic can repeat an unknown argument or subcommand verbatim.
        raise FileCheckRefused("arguments_invalid", None, "invalid arguments; run with --help")


def _build_parser() -> argparse.ArgumentParser:
    parser = PrivateArgumentParser(prog="voice-pilot-file-check", description="Local-only, read-only check of two reference WAVs and one query WAV.")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="check the three files by their bytes; writes nothing")
    check.add_argument("--reference", action="append", default=[], metavar="FILE",
                       help="absolute path of a reference WAV; give exactly two")
    check.add_argument("--query", action="append", default=[], metavar="FILE",
                       help="absolute path of the blind query WAV; give exactly one")
    check.add_argument("--operator-attests-separate-capture", action="store_true",
                       help="required: the operator states that the files come from separate sessions of one "
                            "consenting speaker (the check cannot verify this)")
    return parser


def main(argv: list[str] | None = None, *, emit: Callable[[str], None] = print) -> int:
    try:
        args = _build_parser().parse_args(argv)
        if not args.operator_attests_separate_capture:
            raise FileCheckRefused("attestation_required", None, "pass --operator-attests-separate-capture: byte "
                                                                 "checks cannot prove separate capture or identity")
        checked = check_roles(args.reference, args.query)
    except FileCheckRefused as exc:
        print(f"voice-pilot-file-check: {exc}", file=sys.stderr)
        emit(json.dumps({"ok": False, "code": exc.code, "role": exc.role}, sort_keys=True))
        return 2
    emit(json.dumps(summary(checked), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
