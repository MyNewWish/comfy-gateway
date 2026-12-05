"""Recognising media files by their bytes: format, media type, dimensions and duration."""

from __future__ import annotations

import struct
from dataclasses import dataclass

IMAGE_FORMATS = ("png", "jpeg", "webp", "gif")
VIDEO_FORMATS = ("mp4", "webm", "gif", "webp", "png")
"""Animated GIF, WebP and PNG count as video outputs too."""
AUDIO_FORMATS = ("flac", "wav", "mp3", "ogg")
EXTENSIONS = {
    "png": ".png",
    "jpeg": ".jpg",
    "webp": ".webp",
    "gif": ".gif",
    "mp4": ".mp4",
    "webm": ".webm",
    "flac": ".flac",
    "wav": ".wav",
    "mp3": ".mp3",
    "ogg": ".ogg",
    "glb": ".glb",
}


@dataclass(frozen=True)
class MediaInfo:
    format: str | None
    width: int | None = None
    height: int | None = None
    duration: float | None = None

    def is_type(self, kind: str) -> bool:
        """Whether this file can be an output of the Mapping output type `kind`."""
        if kind == "image":
            return self.format in IMAGE_FORMATS
        if kind == "video":
            return self.format in VIDEO_FORMATS
        if kind == "audio":
            return self.format in AUDIO_FORMATS
        if kind == "3d":
            return self.format == "glb"
        if kind == "text":
            return self.format == "text"
        return False


def sniff(data: bytes) -> str | None:
    """The format of `data` from its leading bytes, or None when unknown."""
    head = data[:16]
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if head.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "webp"
    if head.startswith(b"RIFF") and data[8:12] == b"WAVE":
        return "wav"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "gif"
    if head.startswith(b"fLaC"):
        return "flac"
    if head.startswith(b"OggS"):
        return "ogg"
    if head.startswith(b"ID3") or (len(head) > 1 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0):
        return "mp3"
    if data[4:8] == b"ftyp":
        return "mp4"
    if head.startswith(b"\x1a\x45\xdf\xa3"):
        return "webm"
    if head.startswith(b"glTF"):
        return "glb"
    return None


def probe(data: bytes) -> MediaInfo:
    """Format plus width/height (images, video) and duration (audio, video) when readable."""
    fmt = sniff(data)
    try:
        if fmt == "png":
            width, height = struct.unpack(">II", data[16:24])
            return MediaInfo(fmt, width, height)
        if fmt == "gif":
            width, height = struct.unpack("<HH", data[6:10])
            return MediaInfo(fmt, width, height)
        if fmt == "jpeg":
            return MediaInfo(fmt, *_jpeg_size(data))
        if fmt == "webp":
            return MediaInfo(fmt, *_webp_size(data))
        if fmt == "flac":
            return MediaInfo(fmt, duration=_flac_duration(data))
        if fmt == "wav":
            return MediaInfo(fmt, duration=_wav_duration(data))
        if fmt == "mp4":
            return _mp4_info(data)
    except (struct.error, IndexError, ZeroDivisionError):
        return MediaInfo(fmt)
    if fmt is None:
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            return MediaInfo(None)
        return MediaInfo("text")
    return MediaInfo(fmt)


def _jpeg_size(data: bytes) -> tuple[int | None, int | None]:
    i = 2
    while i + 9 < len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        length = struct.unpack(">H", data[i + 2 : i + 4])[0]
        if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE):
            height, width = struct.unpack(">HH", data[i + 5 : i + 9])
            return width, height
        i += 2 + length
    return None, None


def _webp_size(data: bytes) -> tuple[int | None, int | None]:
    chunk = data[12:16]
    if chunk == b"VP8 ":
        width, height = struct.unpack("<HH", data[26:30])
        return width & 0x3FFF, height & 0x3FFF
    if chunk == b"VP8L":
        bits = int.from_bytes(data[21:25], "little")
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    if chunk == b"VP8X":
        width = int.from_bytes(data[24:27], "little") + 1
        height = int.from_bytes(data[27:30], "little") + 1
        return width, height
    return None, None


def _flac_duration(data: bytes) -> float | None:
    # STREAMINFO is the first metadata block: 4-byte header, then 34 bytes.
    info = data[8:42]
    packed = int.from_bytes(info[10:18], "big")
    sample_rate = packed >> 44
    total_samples = packed & ((1 << 36) - 1)
    return total_samples / sample_rate if sample_rate and total_samples else None


def _wav_duration(data: bytes) -> float | None:
    i, byte_rate, size = 12, 0, None
    while i + 8 <= len(data):
        chunk, length = data[i : i + 4], struct.unpack("<I", data[i + 4 : i + 8])[0]
        if chunk == b"fmt ":
            byte_rate = struct.unpack("<I", data[i + 16 : i + 20])[0]
        elif chunk == b"data":
            size = length
            break
        i += 8 + length + (length & 1)
    return size / byte_rate if byte_rate and size is not None else None


def _mp4_info(data: bytes) -> MediaInfo:
    duration: float | None = None
    width: int | None = None
    height: int | None = None
    for box, start, end in _boxes(data, 0, len(data), path=("moov", "trak", "tkhd", "mvhd")):
        version = data[start]
        if box == "mvhd":
            if version == 1:
                timescale, length = struct.unpack(">IQ", data[start + 20 : start + 32])
            else:
                timescale, length = struct.unpack(">II", data[start + 12 : start + 20])
            duration = length / timescale if timescale else None
        elif box == "tkhd" and width is None:
            w, h = struct.unpack(">II", data[end - 8 : end])
            if w and h:
                width, height = w >> 16, h >> 16
    return MediaInfo("mp4", width, height, duration)


def _boxes(
    data: bytes, start: int, end: int, *, path: tuple[str, ...]
) -> list[tuple[str, int, int]]:
    """(name, payload start, payload end) of boxes named in `path`, descending into containers."""
    found: list[tuple[str, int, int]] = []
    i = start
    while i + 8 <= end:
        size = struct.unpack(">I", data[i : i + 4])[0]
        name = data[i + 4 : i + 8].decode("latin-1")
        header = 8
        if size == 1:
            size = struct.unpack(">Q", data[i + 8 : i + 16])[0]
            header = 16
        elif size == 0:
            size = end - i
        if size < header:
            break
        if name in ("moov", "trak"):
            found += _boxes(data, i + header, i + size, path=path)
        elif name in path:
            found.append((name, i + header, i + size))
        i += size
    return found
