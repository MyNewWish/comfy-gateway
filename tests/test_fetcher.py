"""Fetcher: files land only after their SHA-256 is known, whether given or computed."""

import hashlib
from pathlib import Path

import pytest

from comfy_gateway.fetcher import HashMismatch, download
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
