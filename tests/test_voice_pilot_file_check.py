"""SYNTHETIC-only tests for the read-only voice pilot file check (scripts/voice_pilot_file_check.py, Issue #66).

Every WAV here is fabricated in the test from a deterministic pseudo-random byte pattern; no recording, model or
network is used. The tests check the accepted layout, each refusal code, the duplicate checks across roles, the
change-during-read checks, that the output holds no path, file name or hash, and that the inputs are left unchanged.
"""

from __future__ import annotations

import json
import os
import socket
import struct
from pathlib import Path
from typing import Any

import pytest

from scripts import voice_pilot_file_check as checker

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "voice_pilot_file_check.py"
SAMPLE_RATE = 16_000


def pcm(seed: int, duration_ms: int) -> bytes:
    """Deterministic fabricated 16-bit samples; distinct seeds give distinct bytes."""
    frames = SAMPLE_RATE * duration_ms // 1000
    state = seed or 1
    out = bytearray()
    for _ in range(frames):
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        out += struct.pack("<h", (state >> 16) - 16384)
    return bytes(out)


def wav(data: bytes, *, channels: int = 1, rate: int = SAMPLE_RATE, bits: int = 16, tag: int = 1,
        before_data: bytes = b"", after_data: bytes = b"", riff_size: int | None = None) -> bytes:
    block_align = channels * bits // 8
    fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, tag, channels, rate, rate * block_align, block_align, bits)
    body = b"WAVE" + fmt + before_data + struct.pack("<4sI", b"data", len(data)) + data + after_data
    return struct.pack("<4sI", b"RIFF", len(body) if riff_size is None else riff_size) + body


def chunk(chunk_id: bytes, payload: bytes) -> bytes:
    return struct.pack("<4sI", chunk_id, len(payload)) + payload + (b"\x00" if len(payload) % 2 else b"")


@pytest.fixture
def base(tmp_path: Path) -> Path:
    return Path(os.path.realpath(tmp_path))  # macOS: /private/var/..., never a symbolic link


@pytest.fixture(autouse=True)
def no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuses every IPv4/IPv6 connect, bind and listen while a test runs."""

    def guard(original: Any) -> Any:
        def guarded(self: socket.socket, *args: Any, **kwargs: Any) -> Any:
            if self.family in (socket.AF_INET, socket.AF_INET6):
                raise AssertionError("the file check must not open a network socket")
            return original(self, *args, **kwargs)
        return guarded

    for name in ("connect", "connect_ex", "bind", "listen"):
        monkeypatch.setattr(socket.socket, name, guard(getattr(socket.socket, name)))


def write(base: Path, name: str, content: bytes) -> str:
    path = base / name
    path.write_bytes(content)
    return str(path)


def three_valid(base: Path) -> tuple[str, str, str]:
    return (write(base, "ref-a.wav", wav(pcm(1, 4000))), write(base, "ref-b.wav", wav(pcm(2, 5000))),
            write(base, "query.wav", wav(pcm(3, 3500))))


def run(*argv: str, attest: bool = True) -> tuple[int, dict[str, Any], str]:
    printed: list[str] = []
    args = ["check", *argv] + (["--operator-attests-separate-capture"] if attest else [])
    code = checker.main(args, emit=printed.append)
    assert len(printed) == 1
    return code, json.loads(printed[0]), printed[0]


def run_roles(ref_1: str, ref_2: str, query: str) -> tuple[int, dict[str, Any], str]:
    return run("--reference", ref_1, "--reference", ref_2, "--query", query)


# --- passing check ---------------------------------------------------------------------------------------------------


def test_three_canonical_files_pass_with_roles_and_durations_only(base: Path, capsys: pytest.CaptureFixture) -> None:
    paths = three_valid(base)
    code, result, raw = run_roles(*paths)
    assert code == 0
    assert result == {
        "ok": True, "code": "files_checked", "format": "agentch.voice-pilot-file-check.v1",
        "files": {"reference_1": {"duration_ms": 4000}, "reference_2": {"duration_ms": 5000},
                  "query": {"duration_ms": 3500}},
        "separate_capture": "operator_attested_not_verified", "speaker_identity": "not_verified",
        "not_performed": ["normalization", "copy_or_retention", "enrollment", "matching", "transcription", "sharing"],
    }
    leaked = [str(base), "ref-a", "ref-b", "query.wav"] + [checker.hashlib.sha256(Path(p).read_bytes()).hexdigest()
                                                         for p in paths]
    stderr = capsys.readouterr().err
    assert not any(item in raw or item in stderr for item in leaked)


def test_inputs_are_not_modified_and_nothing_is_written(base: Path) -> None:
    paths = three_valid(base)
    before = {p: (Path(p).read_bytes(), os.stat(p).st_mtime_ns, os.stat(p).st_mode) for p in paths}
    listing = sorted(os.listdir(base))
    assert run_roles(*paths)[0] == 0
    assert {p: (Path(p).read_bytes(), os.stat(p).st_mtime_ns, os.stat(p).st_mode) for p in paths} == before
    assert sorted(os.listdir(base)) == listing


def test_snapshot_keeps_the_checked_bytes_independent_of_later_file_changes(base: Path) -> None:
    ref_1, ref_2, query = three_valid(base)
    originals = {role: Path(path).read_bytes() for role, path in zip(checker.ROLES, (ref_1, ref_2, query))}
    snapshot = checker.snapshot_roles([ref_1, ref_2], [query])
    for path in (ref_1, ref_2, query):
        Path(path).write_bytes(b"replaced after the check")
    assert dict(snapshot.content) == originals
    assert [item.role for item in snapshot.files] == list(checker.ROLES)
    assert "content=" not in repr(snapshot) and str(base) not in repr(snapshot)  # audio stays out of logs
    with pytest.raises(TypeError):
        snapshot.content["query"] = b""  # type: ignore[index]


def test_duration_bounds_are_inclusive(base: Path) -> None:
    shortest = write(base, "min.wav", wav(pcm(4, checker.MIN_DURATION_MS)))
    longest = write(base, "max.wav", wav(bytes(2 * SAMPLE_RATE * checker.MAX_DURATION_MS // 1000)))
    query = write(base, "q.wav", wav(pcm(5, 3000) + b"\x01\x00"))
    code, result, _ = run_roles(shortest, longest, query)
    assert code == 0
    assert result["files"]["reference_2"] == {"duration_ms": checker.MAX_DURATION_MS}


# --- refusals of one file --------------------------------------------------------------------------------------------


def _query_refusal(base: Path, query_bytes: bytes) -> dict[str, Any]:
    ref_1, ref_2, _ = three_valid(base)
    query = write(base, "bad-query.wav", query_bytes)
    code, result, _ = run_roles(ref_1, ref_2, query)
    assert code == 2
    return result


@pytest.mark.parametrize(("label", "content", "expected"), [
    ("LIST chunk after data", wav(pcm(6, 4000), after_data=chunk(b"LIST", b"INFOINAM\x05\x00\x00\x00name\x00")),
     "trailing_bytes"),
    ("id3 chunk after data", wav(pcm(6, 4000), after_data=chunk(b"id3 ", b"ID3" + bytes(7))), "trailing_bytes"),
    ("one trailing byte", wav(pcm(6, 4000)) + b"\x00", "trailing_bytes"),
    ("trailing bytes inside RIFF length", wav(pcm(6, 4000), after_data=b"\x00\x00"), "trailing_bytes"),
    ("RIFF length too short", wav(pcm(6, 4000), riff_size=36), "trailing_bytes"),
    ("LIST chunk before data", wav(pcm(6, 4000), before_data=chunk(b"LIST", b"INFOISFT\x02\x00\x00\x00x\x00")),
     "layout_not_canonical"),
    ("stereo", wav(pcm(6, 4000), channels=2), "format_unsupported"),
    ("44.1 kHz", wav(pcm(6, 4000), rate=44_100), "format_unsupported"),
    ("8-bit", wav(pcm(6, 4000), bits=8), "format_unsupported"),
    ("float tag", wav(pcm(6, 4000), tag=3), "format_unsupported"),
    ("extensible tag", wav(pcm(6, 4000), tag=0xFFFE), "format_unsupported"),
    ("RF64", b"RF64" + wav(pcm(6, 4000))[4:], "not_riff_wave"),
    ("not a WAV", pcm(6, 4000), "not_riff_wave"),
    ("odd data size", wav(pcm(6, 4000) + b"\x00"), "layout_not_canonical"),
    ("too short", wav(pcm(6, checker.MIN_DURATION_MS - 1)), "file_size_out_of_bounds"),
    ("too long", wav(bytes(2 * SAMPLE_RATE * checker.MAX_DURATION_MS // 1000 + 2)), "file_size_out_of_bounds"),
    ("empty", b"", "file_size_out_of_bounds"),
])
def test_non_canonical_or_out_of_bounds_files_are_refused(base: Path, label: str, content: bytes,
                                                          expected: str) -> None:
    assert _query_refusal(base, content) == {"ok": False, "code": expected, "role": "query"}, label


def test_fmt_chunk_with_extension_bytes_is_refused(base: Path) -> None:
    data = pcm(7, 4000)
    fmt = struct.pack("<4sIHHIIHHH", b"fmt ", 18, 1, 1, SAMPLE_RATE, 2 * SAMPLE_RATE, 2, 16, 0)
    body = b"WAVE" + fmt + struct.pack("<4sI", b"data", len(data)) + data
    assert _query_refusal(base, struct.pack("<4sI", b"RIFF", len(body)) + body)["code"] == "layout_not_canonical"


def test_symbolic_links_are_refused_as_file_and_as_parent(base: Path) -> None:
    ref_1, ref_2, query = three_valid(base)
    link = base / "link.wav"
    link.symlink_to(query)
    assert run_roles(ref_1, ref_2, str(link))[1] == {"ok": False, "code": "path_symlink", "role": "query"}
    (base / "real-dir").mkdir()
    inner = write(base / "real-dir", "q.wav", wav(pcm(8, 4000)))
    (base / "dir-link").symlink_to(base / "real-dir")
    linked_parent = str(base / "dir-link" / Path(inner).name)
    assert run_roles(ref_1, ref_2, linked_parent)[1]["code"] == "path_symlink"


def test_non_regular_files_are_refused_without_blocking(base: Path) -> None:
    ref_1, ref_2, _ = three_valid(base)
    fifo = base / "fifo.wav"
    os.mkfifo(fifo)
    assert run_roles(ref_1, ref_2, str(fifo))[1] == {"ok": False, "code": "file_not_regular", "role": "query"}
    assert run_roles(ref_1, ref_2, str(base))[1]["code"] == "file_not_regular"


@pytest.mark.parametrize("raw", ["relative.wav", "{base}/./q.wav", "{base}/x/../q.wav", "{base}/missing.wav"])
def test_unusable_paths_are_refused(base: Path, raw: str) -> None:
    ref_1, ref_2, _ = three_valid(base)
    write(base, "q.wav", wav(pcm(9, 4000)))
    code, result, _ = run_roles(ref_1, ref_2, raw.format(base=base))
    assert code == 2 and result["role"] == "query"
    assert result["code"] == ("file_missing" if raw.endswith("missing.wav") else "path_invalid")


def test_an_unreadable_file_is_refused(base: Path) -> None:
    if os.geteuid() == 0:
        pytest.skip("root can read a 0000 file")
    ref_1, ref_2, query = three_valid(base)
    os.chmod(query, 0)
    try:
        assert run_roles(ref_1, ref_2, query)[1]["code"] == "file_unreadable"
    finally:
        os.chmod(query, 0o600)


# --- roles -----------------------------------------------------------------------------------------------------------


def test_same_path_or_hard_link_in_two_roles_is_a_duplicate_file(base: Path) -> None:
    ref_1, ref_2, query = three_valid(base)
    assert run_roles(ref_1, ref_2, ref_1)[1] == {"ok": False, "code": "duplicate_file", "role": "query"}
    hard_link = base / "hard.wav"
    os.link(ref_1, hard_link)
    assert run_roles(ref_1, str(hard_link), query)[1] == {"ok": False, "code": "duplicate_file",
                                                          "role": "reference_2"}


@pytest.mark.parametrize("pair", [("ref_1", "ref_2"), ("ref_1", "query"), ("ref_2", "query")])
def test_identical_content_in_any_two_roles_is_refused(base: Path, pair: tuple[str, str]) -> None:
    files = dict(zip(("ref_1", "ref_2", "query"), three_valid(base)))
    copy = write(base, "copy.wav", Path(files[pair[0]]).read_bytes())
    files[pair[1]] = copy
    code, result, _ = run_roles(files["ref_1"], files["ref_2"], files["query"])
    assert code == 2 and result["code"] == "duplicate_content"
    assert result["role"] == {"ref_2": "reference_2", "query": "query"}[pair[1]]


@pytest.mark.parametrize("argv", [
    ("--reference", "A", "--query", "C"),
    ("--reference", "A", "--reference", "B", "--reference", "D", "--query", "C"),
    ("--reference", "A", "--reference", "B"),
    ("--reference", "A", "--reference", "B", "--query", "C", "--query", "D"),
])
def test_role_counts_other_than_two_references_and_one_query_are_refused(base: Path, argv: tuple[str, ...]) -> None:
    ref_1, ref_2, query = three_valid(base)
    mapping = {"A": ref_1, "B": ref_2, "C": query, "D": write(base, "d.wav", wav(pcm(10, 4000)))}
    code, result, _ = run(*(mapping.get(item, item) for item in argv))
    assert (code, result) == (2, {"ok": False, "code": "role_count_invalid", "role": None})


def test_operator_attestation_is_required(base: Path) -> None:
    ref_1, ref_2, query = three_valid(base)
    code, result, _ = run("--reference", ref_1, "--reference", ref_2, "--query", query, attest=False)
    assert (code, result) == (2, {"ok": False, "code": "attestation_required", "role": None})


# --- changes during the read -----------------------------------------------------------------------------------------


def _mutate_on_first_read(monkeypatch: pytest.MonkeyPatch, target: str, mutate: Any) -> None:
    original_read = os.read
    target_ino = os.stat(target).st_ino
    done = []

    def read(fd: int, size: int) -> bytes:
        if not done and os.fstat(fd).st_ino == target_ino:
            done.append(True)
            mutate()
        return original_read(fd, size)

    monkeypatch.setattr(checker.os, "read", read)


@pytest.mark.parametrize("change", ["grow", "shrink", "same_size_rewrite"])
def test_a_file_changed_during_the_read_is_refused(base: Path, monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    ref_1, ref_2, query = three_valid(base)
    original = Path(query).read_bytes()

    def mutate() -> None:
        with open(query, "r+b") as file:
            if change == "grow":
                file.seek(0, os.SEEK_END)
                file.write(b"\x00\x00")
            elif change == "shrink":
                file.truncate(len(original) - 2)
            else:
                file.seek(100)
                file.write(b"\x7f\x7f")
        os.utime(query, ns=(os.stat(query).st_atime_ns, os.stat(query).st_mtime_ns + 1_000_000_000))

    _mutate_on_first_read(monkeypatch, query, mutate)
    assert run_roles(ref_1, ref_2, query)[1] == {"ok": False, "code": "file_changed", "role": "query"}


def test_a_path_replaced_during_the_read_is_refused(base: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ref_1, ref_2, query = three_valid(base)
    replacement = write(base, "replacement.wav", wav(pcm(11, 4000)))
    _mutate_on_first_read(monkeypatch, query, lambda: os.replace(replacement, query))
    assert run_roles(ref_1, ref_2, query)[1] == {"ok": False, "code": "file_changed", "role": "query"}


def test_the_checker_has_no_write_copy_or_delete_path() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    for forbidden in ("O_WRONLY", "O_RDWR", "O_CREAT", "O_APPEND", "O_TRUNC", "shutil", "os.unlink", "os.remove",
                      "os.rename", "os.replace", "os.chmod", "os.utime", "import socket", "urllib", "http"):
        assert forbidden not in source, forbidden
    assert source.replace("os.open(", "").count("open(") == 0  # the only open is the read-only os.open


def test_invalid_cli_does_not_echo_raw_argument(capsys: pytest.CaptureFixture[str]) -> None:
    marker = "/private/tmp/voice-private-example.wav"
    assert checker.main(["check", marker]) == 2
    captured = capsys.readouterr()
    assert marker not in captured.out + captured.err
    assert json.loads(captured.out)["code"] == "arguments_invalid"
