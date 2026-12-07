"""What the tests expect of each Predefined Template: one module per Template.

A new Template adds `tests/curated/<name, "-" as "_">.py` defining
`TEMPLATE = Curated(...)`. The shared tests (`test_templates.py`,
`test_inventory.py`) pick it up, so no shared list is edited. Its own tests go in
`tests/test_template_<name, "-" as "_">.py`.
"""

from __future__ import annotations

import importlib
import pkgutil
from dataclasses import dataclass
from typing import Literal

Rating = Literal["ok", "tight", "insufficient"]


@dataclass(frozen=True)
class Curated:
    name: str
    kind: str
    """The Mapping's `kind`: `image`, `image_edit`, `video`, `audio`."""
    task: str
    label: str
    models: tuple[tuple[str, str], ...]
    """`(Catalog dest, filename)` of every model its graph loads."""
    rating_16gb: Rating
    """Its VRAM rating on a 16 GiB GPU (by Catalog sizes, or its `min_vram_gb`)."""
    rating_8gb: Rating
    """Its VRAM rating on an 8 GiB GPU, the same way."""


def _load() -> dict[str, Curated]:
    found: dict[str, Curated] = {}
    for module in pkgutil.iter_modules(__path__):
        template = importlib.import_module(f"{__name__}.{module.name}").TEMPLATE
        assert isinstance(template, Curated), module.name
        assert module.name == template.name.replace("-", "_"), module.name
        found[template.name] = template
    return dict(sorted(found.items()))


CURATED = _load()
"""Every Predefined Template the tests know, by name."""
