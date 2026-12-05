"""Checks of a Node pack's `requirements.txt`: supply-chain tricks before pip ever runs.

- `url_dependency` (review): a requirement installed from a URL, a git repo, a local
  path or another package index (`git+`, `://`, `--index-url`, `-e`, ...);
- `unknown_package` (high): a name PyPI does not know (pip would fail, or a later
  upload under that name would be installed);
- `typosquat` (high): a name one edit away from a popular package (`reqeusts`).
"""

from __future__ import annotations

import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass

TIMEOUT = 30.0
SEVERITY = {"url_dependency": "review", "unknown_package": "high", "typosquat": "high"}

POPULAR = [
    "accelerate",
    "aiohttp",
    "albumentations",
    "av",
    "beautifulsoup4",
    "bitsandbytes",
    "certifi",
    "chardet",
    "click",
    "colorama",
    "color-matcher",
    "cryptography",
    "dill",
    "diffusers",
    "einops",
    "facexlib",
    "fairscale",
    "filelock",
    "ftfy",
    "gguf",
    "gitpython",
    "huggingface-hub",
    "idna",
    "imageio",
    "imageio-ffmpeg",
    "insightface",
    "jinja2",
    "kornia",
    "librosa",
    "lxml",
    "matplotlib",
    "mediapipe",
    "numba",
    "numpy",
    "omegaconf",
    "onnx",
    "onnxruntime",
    "onnxruntime-gpu",
    "open-clip-torch",
    "opencv-contrib-python",
    "opencv-python",
    "opencv-python-headless",
    "packaging",
    "pandas",
    "peft",
    "piexif",
    "pillow",
    "protobuf",
    "psutil",
    "pydantic",
    "pydub",
    "pyyaml",
    "qrcode",
    "regex",
    "requests",
    "rich",
    "safetensors",
    "scikit-image",
    "scikit-learn",
    "scipy",
    "segment-anything",
    "sentencepiece",
    "setuptools",
    "simpleeval",
    "six",
    "soundfile",
    "spandrel",
    "tiktoken",
    "timm",
    "tokenizers",
    "toml",
    "tomli",
    "torch",
    "torchaudio",
    "torchsde",
    "torchvision",
    "tqdm",
    "transformers",
    "trimesh",
    "typing-extensions",
    "ultralytics",
    "urllib3",
    "websocket-client",
    "xformers",
    "yarl",
]
"""Packages ComfyUI packs commonly need; a near-miss of one of these is a likely typosquat."""

_NAME = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)")


@dataclass(frozen=True)
class RequirementIssue:
    kind: str
    line: int
    requirement: str
    detail: str

    @property
    def severity(self) -> str:
        return SEVERITY[self.kind]


def check_requirements(text: str, exists: Callable[[str], bool | None]) -> list[RequirementIssue]:
    """Issues in requirements.txt `text`; `exists(name)` asks PyPI (None: could not tell)."""
    issues: list[RequirementIssue] = []
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.split(" #", 1)[0].strip()
        if not line or line.startswith("#"):
            continue
        if (
            "://" in line
            or line.startswith(("git+", "-e", "--editable", "-i", "--index-url"))
            or line.startswith(("--extra-index-url", "-f", "--find-links", "./", "../", "/"))
            or " @ " in line
        ):
            issues.append(
                RequirementIssue(
                    "url_dependency", number, line, "installed from outside PyPI's package index"
                )
            )
            continue
        if line.startswith("-"):
            continue  # other pip options (-r, --no-deps, ...)
        match = _NAME.match(line)
        if match is None:
            continue
        name = normalize(match.group(1))
        if name in POPULAR:
            continue
        near = next((p for p in POPULAR if _one_edit(name, p)), None)
        if near is not None:
            issues.append(
                RequirementIssue("typosquat", number, line, f"looks like the package {near}")
            )
            continue
        if exists(name) is False:
            issues.append(RequirementIssue("unknown_package", number, line, "not on PyPI"))
    return issues


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def pypi_exists(pypi_url: str) -> Callable[[str], bool | None]:
    """`exists(name)` against PyPI's JSON API at `pypi_url`."""

    def exists(name: str) -> bool | None:
        url = f"{pypi_url}/pypi/{urllib.parse.quote(name)}/json"
        try:
            with urllib.request.urlopen(url, timeout=TIMEOUT):
                return True
        except urllib.error.HTTPError as error:
            return False if error.code == 404 else None
        except OSError:
            return None

    return exists


def _one_edit(a: str, b: str) -> bool:
    """Whether `a` and `b` differ by one insertion, deletion, substitution or swap."""
    if a == b or abs(len(a) - len(b)) > 1 or min(len(a), len(b)) < 4:
        return False
    if len(a) == len(b):
        diff = [i for i in range(len(a)) if a[i] != b[i]]
        if len(diff) == 1:
            return True
        return (
            len(diff) == 2
            and diff[1] == diff[0] + 1
            and a[diff[0]] == b[diff[1]]
            and a[diff[1]] == b[diff[0]]
        )
    short, long = (a, b) if len(a) < len(b) else (b, a)
    return any(long[:i] + long[i + 1 :] == short for i in range(len(long)))
