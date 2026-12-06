"""Restarting ComfyUI: `cg restart`, and `cg setup` after it installed Node packs.

Policy (ported from IV Studio's restart sequence):

- never while a prompt is running or queued (someone else's job may be in it),
  unless forced; a ComfyUI that holds its connection (busy) counts as in use;
- ComfyUI-Manager's reboot first: it restarts ComfyUI the way the user started it;
- else (no Manager, or it did not go down) stop whatever listens on ComfyUI's port
  and launch `COMFY_LAUNCHER` again, its console going to `<Data>/logs/comfyui.log`;
- then wait up to six minutes for ComfyUI to answer (custom nodes can take long
  to import);
- a ComfyUI that is down is simply launched.

Lines: `RESTARTED <url> method=manager|relaunch|launch seconds=`,
`BUSY <url> running= pending= fix=` (exit 10), `RESTART_TIMEOUT <url> waited=`
(exit 7), `REMOTE <url> disabled=restart note=` (exit 1), `NO_LAUNCHER` (exit 1;
ComfyUI has no Manager and no `COMFY_LAUNCHER` is set, so it is left running).
`try_restart` answers `CannotRestart` instead of those last two, for `cg setup` to ask the
user to restart ComfyUI themselves.
"""

from __future__ import annotations

import contextlib
import select
import socket
import time
from collections.abc import Generator
from dataclasses import dataclass
from urllib.parse import urlsplit

from comfy_gateway import host
from comfy_gateway.comfy_client import ComfyClient, ComfyUnavailable, State, health
from comfy_gateway.commands import load_config, require_comfy
from comfy_gateway.config import REMOTE_DISABLED, Config
from comfy_gateway.output import ExitCode, Reporter

RESTART_TIMEOUT = 360.0
"""Seconds to wait for ComfyUI to answer again."""
GOING_DOWN_TIMEOUT = 30.0
"""Seconds a Manager reboot (or a killed process) has to let go of the port."""
POLL = 0.1


@dataclass(frozen=True)
class CannotRestart:
    """`try_restart`'s answer when `cg` has no way to restart this ComfyUI: the user must.

    Nothing was printed and ComfyUI was left as it was.
    """

    remote: bool = False
    """A remote ComfyUI; else one without ComfyUI-Manager and no `COMFY_LAUNCHER` set."""


def can_restart(config: Config, comfy: ComfyClient) -> bool:
    """Whether `cg` has a way to restart this ComfyUI, as far as is known without trying.

    Not a remote ComfyUI, nor one without ComfyUI-Manager when no `COMFY_LAUNCHER`
    is set. A Manager that cannot be asked counts as there: trying tells.
    """
    if config.comfy_is_remote:
        return False
    return bool(config.comfy_launcher) or comfy.has_manager() is not False


def restart_comfy(
    config: Config,
    reporter: Reporter,
    *,
    force: bool = False,
    timeout: float = RESTART_TIMEOUT,
) -> ExitCode:
    """Restart ComfyUI; `REMOTE` or `NO_LAUNCHER` (exit 1) when `cg` cannot."""
    outcome = try_restart(config, reporter, force=force, timeout=timeout)
    if not isinstance(outcome, CannotRestart):
        return outcome
    url = config.comfy_url or "-"
    if outcome.remote:
        reporter.item("REMOTE", url, disabled="restart", note=REMOTE_DISABLED)
    else:
        reporter.item(
            "NO_LAUNCHER", url, detail="COMFY_LAUNCHER is not set; run `cg doctor` or start it"
        )
    return ExitCode.ERROR


def try_restart(
    config: Config,
    reporter: Reporter,
    *,
    force: bool = False,
    timeout: float = RESTART_TIMEOUT,
) -> ExitCode | CannotRestart:
    """Restart ComfyUI, or `CannotRestart` (nothing printed) when `cg` has no way to.

    `cg` cannot restart a remote ComfyUI, nor one without ComfyUI-Manager when no
    `COMFY_LAUNCHER` is set: stopping it would leave nothing to start it again.
    The busy check comes first, so a busy ComfyUI is reported as `BUSY` either way.
    """
    if config.comfy_is_remote:
        return CannotRestart(remote=True)
    target = require_comfy(config, reporter)
    if target is None:
        return ExitCode.COMFY_DOWN
    url = target.url
    started = time.monotonic()
    state = health(url).state
    launcher = config.comfy_launcher
    if state == State.DOWN:
        if not launcher:
            return CannotRestart()
        return _launch_and_wait(config, launcher, url, "launch", started, timeout, reporter)
    if not force:
        busy = _in_use(url, state)
        if busy is not None:
            running, pending = busy
            reporter.item(
                "BUSY",
                url,
                running=str(running),
                pending=str(pending),
                fix="wait for the queue to empty, or `cg restart --force`",
            )
            return ExitCode.COMFY_BUSY
    comfy = ComfyClient(url, timeout=10)
    with _held_connection(url) as held:
        rebooted = comfy.manager_reboot() and _wait_down(url, held)
    if rebooted:
        return _wait_up(url, "manager", started, timeout, reporter)
    if not launcher:
        return CannotRestart()  # stopping it would leave nothing to start it again
    _stop(url)
    return _launch_and_wait(config, launcher, url, "relaunch", started, timeout, reporter)


def _in_use(url: str, state: State) -> tuple[int, int] | None:
    """(running, pending) prompts when ComfyUI is working, else None."""
    if state == State.BUSY:
        return (1, 0)
    try:
        running, pending = ComfyClient(url, timeout=10).queue()
    except ComfyUnavailable:
        return (1, 0)
    if running or pending:
        return (len(running), len(pending))
    return None


def _stop(url: str) -> None:
    port = urlsplit(url).port or 80
    for pid in host.listening_pids(port):
        host.kill_tree(pid)
    _wait_down(url)


def _launch_and_wait(
    config: Config,
    launcher: str,
    url: str,
    method: str,
    started: float,
    timeout: float,
    reporter: Reporter,
) -> ExitCode:
    try:
        host.launch(launcher, config.comfy_python, config.logs_dir / "comfyui.log")
    except host.LaunchError as error:
        reporter.item("LAUNCH_FAILED", launcher, detail=str(error))
        return ExitCode.ERROR
    return _wait_up(url, method, started, timeout, reporter)


@contextlib.contextmanager
def _held_connection(url: str) -> Generator[socket.socket | None]:
    """An idle connection to ComfyUI, held open so its closing shows the process went away.

    ComfyUI-Manager starts the new ComfyUI before the old one exits, so the port can
    be free for less time than one `health` probe takes (on Windows a refused connect
    is retried for half a second): polling alone can miss the restart.
    """
    parts = urlsplit(url)
    try:
        held = socket.create_connection((parts.hostname or "127.0.0.1", parts.port or 80), 5)
    except OSError:
        yield None
        return
    with held:
        yield held


def _closed(held: socket.socket) -> bool:
    """Whether the other end closed (or reset) the held connection."""
    try:
        readable, _, _ = select.select([held], [], [], 0)
        if not readable:
            return False
        return held.recv(1, socket.MSG_PEEK) == b""
    except OSError:
        return True


def _wait_down(
    url: str, held: socket.socket | None = None, timeout: float = GOING_DOWN_TIMEOUT
) -> bool:
    """Whether ComfyUI went away within `timeout`: the held connection closed, or it is down."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if held is not None and _closed(held):
            return True
        if health(url, timeout=1.0).state == State.DOWN:
            return True
        time.sleep(POLL)
    return False


def _wait_up(url: str, method: str, started: float, timeout: float, reporter: Reporter) -> ExitCode:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if health(url).state == State.UP:
            seconds = f"{time.monotonic() - started:.1f}"
            reporter.item("RESTARTED", url, method=method, seconds=seconds)
            return ExitCode.OK
        time.sleep(POLL * 5)
    reporter.item("RESTART_TIMEOUT", url, waited=f"{timeout:.0f}")
    return ExitCode.COMFY_DOWN


def restart_command(*, force: bool, timeout: float, reporter: Reporter) -> ExitCode:
    """`cg restart [--force] [--timeout S]`."""
    config = load_config(reporter)
    if config is None:
        return ExitCode.ERROR
    return restart_comfy(config, reporter, force=force, timeout=timeout)
