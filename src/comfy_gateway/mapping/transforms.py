"""The closed set of Transforms: mul, round_to, clamp, from_size, enum_map.

A Param's `transform` is a list of steps, each a one-key object::

    [{"mul": 16}, {"round_to": "4k+1"}]       # seconds -> frame count
    [{"clamp": [16, 2048]}]                    # either bound may be null
    [{"from_size": "width"}]                   # "1280x720" -> 1280
    [{"enum_map": {"fast": "euler"}}]          # client word -> workflow value

No other step exists and none runs code.
"""

from __future__ import annotations

import math
import re
from typing import Any, cast

from comfy_gateway.mapping.schema import MappingError

NAMES = ("mul", "round_to", "clamp", "from_size", "enum_map")
_PATTERN = re.compile(r"^\s*(\d+)\s*k\s*(?:([+-])\s*(\d+))?\s*$")
_SIZE = re.compile(r"^\s*(\d+)\s*[xX*]\s*(\d+)\s*$")


def check_step(step: dict[str, Any]) -> str | None:
    """Why a transform step is malformed, or None when it is fine."""
    if len(step) != 1:
        return f"a transform step has exactly one of {', '.join(NAMES)}"
    name, arg = next(iter(step.items()))
    if name not in NAMES:
        return f"unknown transform {name!r} (allowed: {', '.join(NAMES)})"
    if name == "mul" and not _is_number(arg):
        return "mul needs a number"
    if name == "round_to":
        try:
            parse_pattern(arg)
        except MappingError as error:
            return str(error)
    if name == "clamp" and _bounds(arg) is None:
        return "clamp needs [min, max] (either may be null)"
    if name == "from_size" and arg not in ("width", "height"):
        return 'from_size needs "width" or "height"'
    if name == "enum_map" and not isinstance(arg, dict):
        return "enum_map needs an object of client value -> workflow value"
    return None


def apply_steps(steps: list[dict[str, Any]], value: Any) -> Any:
    for step in steps:
        problem = check_step(step)
        if problem:
            raise MappingError(problem)
        name, arg = next(iter(step.items()))
        value = _STEPS[name](arg, value)
    return value


def parse_pattern(arg: Any) -> tuple[int, int]:
    """`"4k+1"` -> (4, 1); `8` -> (8, 0)."""
    if isinstance(arg, int) and not isinstance(arg, bool) and arg > 0:
        return arg, 0
    match = _PATTERN.match(arg) if isinstance(arg, str) else None
    if not match or int(match.group(1)) == 0:
        raise MappingError(f'round_to needs a pattern like "4k+1" or "8k", got {arg!r}')
    offset = int(match.group(3) or 0)
    return int(match.group(1)), -offset if match.group(2) == "-" else offset


def _mul(arg: Any, value: Any) -> Any:
    return _number(value, "mul") * arg


def _round_to(arg: Any, value: Any) -> int:
    step, offset = parse_pattern(arg)
    k = max(0, math.floor((_number(value, "round_to") - offset) / step + 0.5))
    return step * k + offset


def _clamp(arg: Any, value: Any) -> Any:
    low, high = _bounds(arg) or (None, None)
    number = _number(value, "clamp")
    if low is not None and number < low:
        return low
    if high is not None and number > high:
        return high
    return number


def _from_size(arg: Any, value: Any) -> int:
    match = _SIZE.match(value) if isinstance(value, str) else None
    if not match:
        raise MappingError(f'size {value!r} is not "<width>x<height>"')
    return int(match.group(1) if arg == "width" else match.group(2))


def _enum_map(arg: Any, value: Any) -> Any:
    table = cast(dict[str, Any], arg)
    if not isinstance(value, str) or value not in table:
        raise MappingError(f"{value!r} is not one of {', '.join(table)}")
    return table[value]


_STEPS = {
    "mul": _mul,
    "round_to": _round_to,
    "clamp": _clamp,
    "from_size": _from_size,
    "enum_map": _enum_map,
}


def _bounds(arg: Any) -> tuple[float | None, float | None] | None:
    if isinstance(arg, dict):
        obj = cast(dict[str, Any], arg)
        arg = [obj.get("min"), obj.get("max")]
    if not isinstance(arg, list) or len(cast(list[Any], arg)) != 2:
        return None
    low, high = cast(list[Any], arg)
    if not all(b is None or _is_number(b) for b in (low, high)):
        return None
    return low, high


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _number(value: Any, step: str) -> float:
    if not _is_number(value):
        raise MappingError(f"{step} needs a number, got {value!r}")
    return value
