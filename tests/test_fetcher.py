"""Fetcher: files land only after their SHA-256 is known, whether given or computed."""

import hashlib
from pathlib import Path

import pytest

from comfy_gateway.fetcher import DownloadError, HashMismatch, download
from fakes.internet import FakeInternet

CONTENT = b"safetensors bytes " * 4096
CONTENT_SHA256 = hashlib.sha256(CONTENT).hexdigest()


def test_a_download_without_a_known_hash_reports_the_hash_it_landed_with(
    fake_internet: FakeInternet, tmp_path: Path
) -> None:
    file = fake_internet.hf_file("org/repo", "model.safetensors", CONTENT, cut_after=1000)
    dest = tmp_path / "models" / "model.safetensors"

    landed = download(fake_internet.hf_url(file), dest, sha256=None)

    assert landed.path == dest
    assert landed.sha256 == CONTENT_SHA256
    assert landed.size == len(CONTENT)
    assert dest.read_bytes() == CONTENT
    assert not dest.with_name(dest.name + ".part").exists()


def test_a_download_with_the_wrong_hash_never_lands(
    fake_internet: FakeInternet, tmp_path: Path
) -> None:
    file = fake_internet.hf_file("org/repo", "model.safetensors", CONTENT)
    dest = tmp_path / "model.safetensors"

    with pytest.raises(HashMismatch):
        download(fake_internet.hf_url(file), dest, sha256="0" * 64)

    assert not dest.exists()
    assert not dest.with_name(dest.name + ".part").exists()


PIECE = 8192
"""A small piece size, so the 72 KiB test file downloads as 9 pieces."""


def ranges(net: FakeInternet) -> list[str]:
    return sorted((r.headers.get("Range") or "-" for r in net.cdn_requests), key=_start)


def _start(header: str) -> int:
    return int(header.removeprefix("bytes=").split("-")[0] or 0) if header != "-" else -1


def test_a_large_file_lands_from_parallel_pieces_and_the_token_stays_on_its_own_host(
    fake_internet: FakeInternet, tmp_path: Path
) -> None:
    file = fake_internet.hf_file("org/repo", "model.safetensors", CONTENT, gated=True)
    dest = tmp_path / "model.safetensors"
    tokens = {f"{fake_internet.url}/hf": fake_internet.hf_token}

    landed = download(
        fake_internet.hf_url(file),
        dest,
        sha256=CONTENT_SHA256,
        tokens=tokens,
        piece_size=PIECE,
        workers=4,
    )

    assert landed.sha256 == CONTENT_SHA256
    assert dest.read_bytes() == CONTENT
    assert ranges(fake_internet) == [
        f"bytes={start}-{min(start + PIECE, len(CONTENT)) - 1}"
        for start in range(0, len(CONTENT), PIECE)
    ]
    assert not [r for r in fake_internet.cdn_requests if "Authorization" in r.headers]
    [resolve] = fake_internet.requests_to("/hf/org/repo/resolve/")
    assert resolve.headers["Authorization"] == f"Bearer {fake_internet.hf_token}"
    assert not list(tmp_path.glob("*.part*"))


def test_a_piece_cut_off_part_way_is_fetched_again_on_its_own(
    fake_internet: FakeInternet, tmp_path: Path
) -> None:
    file = fake_internet.hf_file(
        "org/repo", "model.safetensors", CONTENT, cut_after=3 * PIECE + 100
    )
    dest = tmp_path / "model.safetensors"

    download(fake_internet.hf_url(file), dest, sha256=CONTENT_SHA256, piece_size=PIECE, workers=4)

    assert dest.read_bytes() == CONTENT
    cut = f"bytes={3 * PIECE}-{4 * PIECE - 1}"
    assert ranges(fake_internet).count(cut) == 2
    assert len(ranges(fake_internet)) == len(CONTENT) // PIECE + 1


def test_a_server_that_ignores_ranges_gets_one_stream(
    fake_internet: FakeInternet, tmp_path: Path
) -> None:
    file = fake_internet.hf_file("org/repo", "model.safetensors", CONTENT, ranges=False)
    dest = tmp_path / "model.safetensors"

    download(fake_internet.hf_url(file), dest, sha256=CONTENT_SHA256, piece_size=PIECE)

    assert dest.read_bytes() == CONTENT
    assert len(fake_internet.cdn_requests) == 1


def test_pieces_with_the_wrong_bytes_never_land(
    fake_internet: FakeInternet, tmp_path: Path
) -> None:
    file = fake_internet.hf_file("org/repo", "model.safetensors", CONTENT, corrupt=True)
    dest = tmp_path / "model.safetensors"

    with pytest.raises(HashMismatch):
        download(fake_internet.hf_url(file), dest, sha256=CONTENT_SHA256, piece_size=PIECE)

    assert len(fake_internet.cdn_requests) > 1
    assert not list(tmp_path.iterdir())


def test_a_later_run_fetches_only_the_missing_pieces(
    fake_internet: FakeInternet, tmp_path: Path
) -> None:
    failing = 5 * PIECE
    file = fake_internet.hf_file("org/repo", "model.safetensors", CONTENT, fail_from=failing)
    dest = tmp_path / "model.safetensors"
    with pytest.raises(DownloadError):
        download(fake_internet.hf_url(file), dest, sha256=CONTENT_SHA256, piece_size=PIECE)
    assert not dest.exists()

    file.fail_from = None
    fake_internet.requests.clear()
    download(fake_internet.hf_url(file), dest, sha256=CONTENT_SHA256, piece_size=PIECE)

    assert dest.read_bytes() == CONTENT
    assert ranges(fake_internet) == [
        f"bytes={start}-{min(start + PIECE, len(CONTENT)) - 1}"
        for start in range(failing, len(CONTENT), PIECE)
    ]
    assert not list(tmp_path.glob("*.part*"))


def test_a_single_stream_part_from_an_earlier_run_is_resumed(
    fake_internet: FakeInternet, tmp_path: Path
) -> None:
    file = fake_internet.hf_file("org/repo", "model.safetensors", CONTENT)
    dest = tmp_path / "model.safetensors"
    dest.with_name(dest.name + ".part").write_bytes(CONTENT[:1000])

    download(fake_internet.hf_url(file), dest, sha256=CONTENT_SHA256, piece_size=PIECE)

    assert dest.read_bytes() == CONTENT
    assert ranges(fake_internet) == ["bytes=1000-"]
