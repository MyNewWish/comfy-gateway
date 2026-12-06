"""Test levels: how big a Test run is, per Task.

- `skip`: no Test run; the Workflow is marked untested.
- `quick`: fixed small overrides: video 1 s, image about 1K on the long side, audio 5 s.
- `standard`: the Task's reference job: video 5 s at 768 px on the long side,
  image 1024x1024, audio 30 s.
- `full`: standard, then one large run: video 5 s at 1080p, image 2048x2048
  (audio has no large run).

Overrides set only the Params the Workflow has (`duration`, `width`, `height`),
on top of the Mapping's test overrides. `standard` and `full` are reference runs:
they also drop the Mapping's test override of `steps`, so the Workflow runs its
default steps and its times compare with real Jobs. Sizes keep the shape of the Workflow's
default width and height, rounded to each Param's `multiple_of` and kept within
its `min`/`max`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final, Literal

from comfy_gateway import templates
from comfy_gateway.mapping import Mapping
from comfy_gateway.workflows import WorkflowFolder

Level = Literal["skip", "quick", "standard", "full"]
"""A Test level."""
LEVELS: tuple[Level, ...] = ("skip", "quick", "standard", "full")
SKIP: Final = "skip"

REFERENCE_VIDEO_S = 5
REFERENCE_VIDEO_LONG_SIDE = 768
REFERENCE_IMAGE = (1024, 1024)
REFERENCE_AUDIO_S = 30
QUICK_VIDEO_S = 1
QUICK_IMAGE_LONG_SIDE = 1024
QUICK_AUDIO_S = 5
LARGE_VIDEO_BOX = (1920, 1080)
LARGE_IMAGE = (2048, 2048)
REFERENCE_DEFAULTS = ("steps",)
"""Params a reference run (`standard`, `full`) leaves at the Workflow's default."""


@dataclass(frozen=True)
class LevelPlan:
    """The overrides of a level's main run (two seeds) and of its large run, if any."""

    overrides: dict[str, Any]
    large: dict[str, Any] | None = None
    defaults: tuple[str, ...] = ()
    """Params left at the Workflow's default, whatever the Mapping's test overrides say."""

    def request(self, test_overrides: dict[str, Any]) -> dict[str, Any]:
        """The main run's request: the Mapping's test overrides, then this level's."""
        kept = {k: v for k, v in test_overrides.items() if k not in self.defaults}
        return {**kept, **self.overrides}


def plan(level: Level, task: str | None, loaded: Mapping) -> LevelPlan:
    """What `level` sets for a Workflow serving `task` (nothing when it has no Task)."""
    media = task.partition("2")[2] if task else ""
    if level == "quick":
        wanted = {
            "video": {"duration": QUICK_VIDEO_S},
            "image": _fit_long(loaded, QUICK_IMAGE_LONG_SIDE),
            "audio": {"duration": QUICK_AUDIO_S},
        }.get(media, {})
        return LevelPlan(_known(loaded, wanted))
    if level not in ("standard", "full"):
        return LevelPlan({})
    standard = {
        "video": {"duration": REFERENCE_VIDEO_S, **_fit_long(loaded, REFERENCE_VIDEO_LONG_SIDE)},
        "image": _exact(loaded, REFERENCE_IMAGE),
        "audio": {"duration": REFERENCE_AUDIO_S},
    }.get(media, {})
    large = None
    if level == "full":
        large = {
            "video": {"duration": REFERENCE_VIDEO_S, **_fit_box(loaded, LARGE_VIDEO_BOX)},
            "image": _exact(loaded, LARGE_IMAGE),
        }.get(media)
    return LevelPlan(
        _known(loaded, standard), _known(loaded, large) if large else None, REFERENCE_DEFAULTS
    )


def default_level(spec: str) -> Level:
    """The Test level of a Source set up, or a Workflow tested, without a level.

    `standard` (the Task's reference job) for a Predefined Template, whose run
    time feeds the comparison; `quick` for a Custom Workflow (ComfyUI's official
    templates included), which only needs to prove it runs.
    """
    return "standard" if templates.named_by(spec) else "quick"


def workflow_task(folder: WorkflowFolder, loaded: Mapping) -> str | None:
    """The Task a Test run sizes for: the Mapping's first Task, else its Template's."""
    tasks = loaded.tasks
    if not tasks:
        template = templates.named_by(folder.source_spec())
        tasks = template.tasks if template else []
    return tasks[0] if tasks else None


def is_out_of_memory(error: str | None) -> bool:
    """ComfyUI's error for a Job that ran out of (GPU) memory."""
    text = (error or "").lower()
    return any(
        marker in text for marker in ("out of memory", "outofmemory", "allocation on device")
    )


def _known(loaded: Mapping, wanted: dict[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in wanted.items() if name in loaded.params}


def _shape(loaded: Mapping) -> tuple[float, float] | None:
    width, height = loaded.params.get("width"), loaded.params.get("height")
    if width is None or height is None:
        return None
    w, h = width.default, height.default
    if isinstance(w, (int, float)) and isinstance(h, (int, float)) and w > 0 and h > 0:
        return float(w), float(h)
    return 1.0, 1.0


def _fit_long(loaded: Mapping, side: int) -> dict[str, int]:
    shape = _shape(loaded)
    if shape is None:
        return {}
    scale = side / max(shape)
    return _sized(loaded, shape[0] * scale, shape[1] * scale)


def _fit_box(loaded: Mapping, box: tuple[int, int]) -> dict[str, int]:
    shape = _shape(loaded)
    if shape is None:
        return {}
    w, h = shape
    long, short = box
    bw, bh = (long, short) if w >= h else (short, long)
    scale = min(bw / w, bh / h)
    return _sized(loaded, w * scale, h * scale)


def _exact(loaded: Mapping, size: tuple[int, int]) -> dict[str, int]:
    return _sized(loaded, *size) if _shape(loaded) else {}


def _sized(loaded: Mapping, width: float, height: float) -> dict[str, int]:
    return {"width": _fit(loaded, "width", width), "height": _fit(loaded, "height", height)}


def _fit(loaded: Mapping, name: str, value: float) -> int:
    """`value` rounded down to the Param's `multiple_of`, within its `max`, yet never
    below its `min` nor under one multiple (when none fits, the Mapping says why)."""
    param = loaded.params[name]
    step = int(param.multiple_of or 1)
    out = int(value // step) * step
    if param.max is not None:
        out = min(out, int(param.max // step) * step)
    lowest = step if param.min is None else max(step, -int(-param.min // step) * step)
    return max(out, lowest)
