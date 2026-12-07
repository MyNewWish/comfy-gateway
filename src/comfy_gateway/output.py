"""The CLI output contract shared by every `cg` command.

Each item is one line on stdout: an upper-case code, a subject, then optional
`key=value` fields, for example::

    CREATED .env
    MISSING_SECRET HF_TOKEN url=https://huggingface.co/black-forest-labs/FLUX.1-dev
    MISSING_UV uv install="curl -LsSf https://astral.sh/uv/install.sh | sh"

Values containing spaces, quotes or `=` are double-quoted with JSON escaping.
With `--json`, a final line holds a JSON summary of the command, its exit code
and every item. Each blocking reason has its own exit code so callers branch on
the code rather than on prose.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import IntEnum
from typing import TextIO

GIB = 1024**3
"""Bytes in a GiB: every size the CLI prints in `*_gb=` fields or prompts is in GiB."""


def gib(size: float, digits: int = 1) -> str:
    """A byte count in GiB, for output."""
    return f"{size / GIB:.{digits}f}"


def ask(question: str, stdin: TextIO | None = None) -> bool:
    """The one y/N prompt: asked on stderr, only at a terminal; anything but a typed yes is no."""
    stream = stdin or sys.stdin
    if not stream.isatty():
        return False
    print(f"{question} [y/N] ", end="", file=sys.stderr, flush=True)
    return stream.readline().strip().lower() in ("y", "yes")


def progress_meter(
    name: str, stream: TextIO | None = None
) -> Callable[[int, int | None], None] | None:
    """A download's progress (bytes, speed) on stderr, redrawn twice a second; None off a terminal.

    It never writes to stdout, whose lines are the output contract.
    """
    out = stream or sys.stderr
    if not out.isatty():
        return None
    started = time.monotonic()
    shown = [0.0]

    def show(done: int, total: int | None) -> None:
        now = time.monotonic()
        finished = total is not None and done >= total
        if now - shown[0] < 0.5 and not finished:
            return
        shown[0] = now
        speed = done / max(now - started, 1e-6) / 1024**2
        of = f"/{gib(total, 2)}" if total else ""
        end = "\n" if finished else ""
        line = f"{name} {gib(done, 2)}{of} GiB {speed:.1f} MiB/s "
        print("\r" + line, end=end, file=out, flush=True)

    return show


class ExitCode(IntEnum):
    OK = 0
    ERROR = 1
    USAGE = 2
    MISSING_UV = 3
    MISSING_SECRET = 4
    NEEDS_APPROVAL = 5
    VALIDATION_FAILED = 6
    COMFY_DOWN = 7
    TEST_FAILED = 8
    NEEDS_CONFIRMATION = 9
    COMFY_BUSY = 10


@dataclass(frozen=True)
class Item:
    code: str
    subject: str
    fields: dict[str, str] = field(default_factory=dict[str, str])

    def line(self) -> str:
        parts = [self.code, _quote(self.subject)]
        parts += [f"{key}={_quote(value)}" for key, value in self.fields.items()]
        return " ".join(parts)

    def as_json(self) -> dict[str, str]:
        return {"code": self.code, "subject": self.subject, **self.fields}


def _quote(value: str) -> str:
    if value and not any(c.isspace() or c in '"=' for c in value):
        return value
    return json.dumps(value)


class Reporter:
    """Prints items as they happen and, with `json_summary`, a final JSON line."""

    def __init__(self, command: str, *, json_summary: bool, out: TextIO | None = None) -> None:
        self.command = command
        self.json_summary = json_summary
        self._out = out
        self.items: list[Item] = []

    def item(self, code: str, subject: str, **fields: str) -> None:
        item = Item(code, subject, fields)
        self.items.append(item)
        print(item.line(), file=self._out or sys.stdout)

    def finish(self, exit_code: ExitCode) -> ExitCode:
        if self.json_summary:
            summary = {
                "command": self.command,
                "ok": exit_code == ExitCode.OK,
                "exit_code": int(exit_code),
                "items": [item.as_json() for item in self.items],
            }
            print(json.dumps(summary), file=self._out or sys.stdout)
        return exit_code
