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
(exit 7), `REMOTE <url> disabled=restart note=` (exit 1), `NO_LAUNCHER` (exit 1).
"""

from __future__ import annotations

import time
from urllib.parse import urlsplit

from comfy_gateway import host
from comfy_gateway.comfy_client import ComfyClient, ComfyUnavailable, State, health
from comfy_gateway.config import REMOTE_DISABLED, Config, ConfigError
from comfy_gateway.output import ExitCode, Reporter

RESTART_TIMEOUT = 360.0
"""Seconds to wait for ComfyUI to answer again."""
GOING_DOWN_TIMEOUT = 30.0
"""Seconds a Manager reboot (or a killed process) has to let go of the port."""
POLL = 0.1


def restart_comfy(
    config: Config,
    reporter: Reporter,
    *,
    force: bool = False,
    timeout: float = RESTART_TIMEOUT,
) -> ExitCode:
    url = config.comfy_url
    if url is None:
        reporter.item("COMFY_DOWN", "-", detail="COMFY_URL is not set; run `cg doctor`")
        return ExitCode.COMFY_DOWN
    if config.comfy_is_remote:
        reporter.item("REMOTE", url, disabled="restart", note=REMOTE_DISABLED)
        return ExitCode.ERROR
    started = time.monotonic()
    state = health(url).state
    if state == State.DOWN:
        return _launch_and_wait(config, url, "launch", started, timeout, reporter)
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
    if comfy.manager_reboot() and _wait_down(url):
        return _wait_up(url, "manager", started, timeout, reporter)
    _stop(url)
    return _launch_and_wait(config, url, "relaunch", started, timeout, reporter)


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
    config: Config, url: str, method: str, started: float, timeout: float, reporter: Reporter
) -> ExitCode:
    if not config.comfy_launcher:
        reporter.item(
            "NO_LAUNCHER", url, detail="COMFY_LAUNCHER is not set; run `cg doctor` or start it"
        )
        return ExitCode.ERROR
    try:
        host.launch(config.comfy_launcher, config.comfy_python, config.logs_dir / "comfyui.log")
    except host.LaunchError as error:
        reporter.item("LAUNCH_FAILED", config.comfy_launcher, detail=str(error))
        return ExitCode.ERROR
    return _wait_up(url, method, started, timeout, reporter)


def _wait_down(url: str, timeout: float = GOING_DOWN_TIMEOUT) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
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
    try:
        config = Config.load()
    except ConfigError as error:
        reporter.item("NO_PROJECT", "-", detail=str(error))
        return ExitCode.ERROR
    return restart_comfy(config, reporter, force=force, timeout=timeout)
