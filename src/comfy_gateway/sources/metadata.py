"""Workflows embedded in images: PNG text chunks and WebP EXIF, as ComfyUI writes them.

SaveImage stores `prompt` (API format) and `workflow` (UI format) as PNG
`tEXt` chunks (`iTXt`/`zTXt` are read too). SaveAnimatedWEBP stores them as
ASCII EXIF entries in IFD0 whose values start with `prompt:` / `workflow:`.
"""

from __future__ import annotations

import struct
import zlib

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
TIFF_ASCII = 2
KEYS = ("prompt", "workflow")


def container(data: bytes) -> str | None:
    """`png` or `webp` when `data` is one, else None."""
    if data.startswith(PNG_SIGNATURE):
        return "png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


def embedded(data: bytes) -> dict[str, str]:
    """The `prompt` and `workflow` texts embedded in a PNG or WebP (either may be missing)."""
    kind = container(data)
    if kind == "png":
        return _png_texts(data)
    if kind == "webp":
        return _webp_texts(data)
    return {}


def _png_texts(data: bytes) -> dict[str, str]:
    texts: dict[str, str] = {}
    pos = len(PNG_SIGNATURE)
    while pos + 8 <= len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        tag = data[pos + 4 : pos + 8]
        body = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if tag == b"IEND":
            break
        parsed = _png_text(tag, body)
        if parsed and parsed[0] in KEYS:
            texts.setdefault(parsed[0], parsed[1])
    return texts


def _png_text(tag: bytes, body: bytes) -> tuple[str, str] | None:
    keyword, sep, rest = body.partition(b"\0")
    if not sep:
        return None
    key = keyword.decode("latin-1")
    try:
        if tag == b"tEXt":
            return key, _decode(rest)
        if tag == b"zTXt":
            return key, _decode(zlib.decompress(rest[1:]))
        if tag == b"iTXt":
            compressed = rest[:1] == b"\x01"
            _language, _, rest = rest[2:].partition(b"\0")
            _translated, _, text = rest.partition(b"\0")
            return key, (zlib.decompress(text) if compressed else text).decode("utf-8")
    except (zlib.error, UnicodeDecodeError):
        return None
    return None


def _decode(raw: bytes) -> str:
    """ComfyUI writes JSON; it is UTF-8 in practice even in Latin-1 chunks."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _webp_texts(data: bytes) -> dict[str, str]:
    texts: dict[str, str] = {}
    pos = 12
    while pos + 8 <= len(data):
        tag = data[pos : pos + 4]
        (length,) = struct.unpack("<I", data[pos + 4 : pos + 8])
        body = data[pos + 8 : pos + 8 + length]
        pos += 8 + length + (length % 2)
        if tag == b"EXIF":
            for value in _tiff_ascii(body.removeprefix(b"Exif\0\0")):
                key, sep, text = value.partition(":")
                if sep and key in KEYS:
                    texts.setdefault(key, text)
    return texts


def _tiff_ascii(tiff: bytes) -> list[str]:
    """ASCII values of IFD0 in a TIFF/EXIF block."""
    if tiff[:2] == b"II":
        order = "<"
    elif tiff[:2] == b"MM":
        order = ">"
    else:
        return []
    try:
        (offset,) = struct.unpack(order + "I", tiff[4:8])
        (count,) = struct.unpack(order + "H", tiff[offset : offset + 2])
        values: list[str] = []
        for i in range(count):
            entry = tiff[offset + 2 + 12 * i : offset + 14 + 12 * i]
            _tag, kind, n, value_offset = struct.unpack(order + "HHII", entry)
            if kind != TIFF_ASCII:
                continue
            raw = entry[8 : 8 + n] if n <= 4 else tiff[value_offset : value_offset + n]
            values.append(_decode(raw.rstrip(b"\0")))
        return values
    except struct.error:
        return []
