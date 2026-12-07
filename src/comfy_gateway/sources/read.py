"""Reading a Source: a workflow file, a Template or a URL."""

from __future__ import annotations

import json
import re
import urllib.error
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast
from urllib.parse import quote, unquote, urlsplit

from comfy_gateway import net, templates
from comfy_gateway.config import DEFAULT_GITHUB_URL, DEFAULT_HF_ENDPOINT, Config
from comfy_gateway.sources import metadata
from comfy_gateway.sources.convert import (
    VIRTUAL_NODES,
    Graph,
    NodeDefs,
    SourceError,
    is_ui,
    subgraph_ids,
    ui_nodes,
    ui_to_api,
)
from comfy_gateway.templates import TEMPLATE_PREFIX

TEMPLATES_REPO = "Comfy-Org/workflow_templates"
"""Where ComfyUI's official templates live when the running ComfyUI does not ship one."""
MAX_SOURCE_BYTES = 64 * 2**20
FETCH_TIMEOUT = 60.0


@dataclass(frozen=True)
class ModelLink:
    """A model download link embedded in the workflow (official Templates carry them)."""

    filename: str
    directory: str
    """The models subfolder, e.g. `checkpoints` or `diffusion_models`."""
    url: str
    sha256: str | None = None


@dataclass(frozen=True)
class Source:
    spec: str
    """What the user passed: a path, `template:<name>` or a URL."""
    origin: str
    """file, template or url."""
    container: str
    """json, png or webp."""
    workflow: dict[str, Any]
    """The workflow as stored, in UI or API format."""
    name: str
    """A suggested Workflow id."""
    model_links: tuple[ModelLink, ...] = field(default=())
    mapping: dict[str, Any] | None = None
    """A Predefined Template's hand-written Mapping, used instead of a generated one."""
    fixtures: tuple[Path, ...] = field(default=())
    """A Predefined Template's reference inputs for its Test run (`<param>.<ext>`)."""
    version: str | None = None
    """A Predefined Template's `version`, recorded in the Manifest to detect updates."""
    manifest_seed: dict[str, Any] = field(default_factory=dict[str, Any])
    """A Predefined Template's `min_vram_gb` and `node_packs`, written into the Manifest."""

    @property
    def format(self) -> str:
        return "ui" if is_ui(self.workflow) else "api"

    @property
    def node_classes(self) -> set[str]:
        """Node classes the workflow uses, frontend-only nodes excluded."""
        if is_ui(self.workflow):
            classes = {str(n.get("type")) for n in ui_nodes(self.workflow)}
            classes -= subgraph_ids(self.workflow)
        else:
            classes = {
                str(cast(dict[str, Any], n).get("class_type"))
                for n in self.workflow.values()
                if isinstance(n, dict)
            }
        return classes - VIRTUAL_NODES

    def to_api(self, node_defs: NodeDefs) -> Graph:
        """The API-format graph; UI format is converted with `node_defs`."""
        if is_ui(self.workflow):
            return ui_to_api(self.workflow, node_defs)
        return self.workflow


def read(spec: str, config: Config) -> Source:
    """Read the Source named by `spec`: `template:<name>`, an http(s) URL or a file path."""
    if spec.startswith(TEMPLATE_PREFIX):
        return _template(spec, spec.removeprefix(TEMPLATE_PREFIX), config)
    if spec.startswith(("http://", "https://")):
        url = raw_url(spec, config)
        data = _fetch(url)
        if data is None:
            raise SourceError(f"{url} was not found (HTTP 404)")
        return _unpack(spec, "url", data, _stem(unquote(urlsplit(spec).path)))
    path = Path(spec)
    if not path.is_file():
        hint = "; for one of ComfyUI's official templates use template:<name>"
        raise SourceError(f"no such file: {spec}{hint}")
    try:
        data = path.read_bytes()
    except OSError as error:
        raise SourceError(f"cannot read {spec}: {error}") from error
    return _unpack(spec, "file", data, _stem(path.name))


def raw_url(url: str, config: Config) -> str:
    """The download URL for a GitHub or Hugging Face file page (`.../blob/<ref>/<path>`)."""
    for bases, raw in (
        ((config.github_url, DEFAULT_GITHUB_URL), "raw"),
        ((config.hf_endpoint, DEFAULT_HF_ENDPOINT), "resolve"),
    ):
        for base in bases:
            if url.startswith(base + "/"):
                parts = url[len(base) + 1 :].split("/")
                if len(parts) > 4 and parts[2] == "blob":
                    parts[2] = raw
                    return f"{base}/{'/'.join(parts)}"
    return url


def _template(spec: str, name: str, config: Config) -> Source:
    """A Predefined Template, else one of ComfyUI's official templates (ComfyUI, then repo)."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise SourceError(f"not a template name: {name!r}")
    template = templates.find(name)
    if template is not None:
        try:
            template.check()
        except templates.TemplateError as error:
            raise SourceError(f"Predefined Template {name}: {error}") from error
        return Source(
            spec,
            "template",
            "json",
            template.workflow,
            template.name,
            mapping=template.mapping,
            fixtures=tuple(template.fixtures),
            version=template.version or None,
            manifest_seed=template.manifest_seed,
        )
    places: list[str] = []
    if config.comfy_url:
        places.append(f"{config.comfy_url}/templates/{name}.json")
    places.append(f"{config.github_url}/{TEMPLATES_REPO}/raw/main/templates/{name}.json")
    for url in places:
        try:
            data = _fetch(url)
        except SourceError:
            continue
        if data is not None:
            return _unpack(spec, "template", data, _stem(name))
    raise SourceError(f"no official template named {name} (looked in {', '.join(places)})")


def _fetch(url: str) -> bytes | None:
    """The body at `url`, None on 404; SourceError on other failures. No credentials sent."""
    # Pasted URLs may hold spaces or other characters a browser would percent-encode.
    url = quote(url, safe=":/?#[]@!$&'()*+,;=%~")
    request = net.request(url)
    try:
        with net.open_url(request, timeout=FETCH_TIMEOUT) as response:
            data: bytes = response.read(MAX_SOURCE_BYTES + 1)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise SourceError(f"{url} failed: HTTP {error.code}") from error
    except (OSError, ValueError) as error:
        raise SourceError(f"{url} failed: {error}") from error
    if len(data) > MAX_SOURCE_BYTES:
        raise SourceError(f"{url} is larger than {MAX_SOURCE_BYTES // 2**20} MiB")
    return data


def _unpack(spec: str, origin: str, data: bytes, name: str) -> Source:
    image = metadata.container(data)
    if image is None:
        workflow = _parse_json(data, spec)
        return Source(spec, origin, "json", workflow, name, _model_links(workflow))
    texts = metadata.embedded(data)
    if not texts:
        raise SourceError(f"{spec} is a {image.upper()} without an embedded ComfyUI workflow")
    # The API-format `prompt` is exactly what ran; the UI `workflow` may carry model links.
    workflow = _parse_json(texts.get("prompt", texts.get("workflow", "")).encode(), spec)
    ui = _parse_json(texts["workflow"].encode(), spec) if "workflow" in texts else workflow
    return Source(spec, origin, image, workflow, name, _model_links(ui))


def _parse_json(data: bytes, what: str) -> dict[str, Any]:
    try:
        value: Any = json.loads(data.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError) as error:
        raise SourceError(f"{what} is not JSON, PNG or WebP with a workflow: {error}") from error
    if not isinstance(value, dict):
        raise SourceError(f"{what} is not a ComfyUI workflow")
    workflow = cast(dict[str, Any], value)
    if not is_ui(workflow) and not _is_api(workflow):
        raise SourceError(f"{what} is neither a UI-format nor an API-format ComfyUI workflow")
    return workflow


def _is_api(workflow: dict[str, Any]) -> bool:
    return bool(workflow) and all(
        isinstance(node, dict) and "class_type" in node for node in workflow.values()
    )


def _model_links(workflow: dict[str, Any]) -> tuple[ModelLink, ...]:
    """Model links from node `properties.models` and a top-level `models` list (UI format)."""
    entries: list[Any] = []
    if is_ui(workflow):
        for node in ui_nodes(workflow):
            properties = node.get("properties")
            if isinstance(properties, dict):
                entries += _list(cast(dict[str, Any], properties).get("models"))
        entries += _list(workflow.get("models"))
    links: dict[str, ModelLink] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        model = cast(dict[str, Any], entry)
        name, url, directory = model.get("name"), model.get("url"), model.get("directory")
        if not (isinstance(name, str) and isinstance(url, str) and isinstance(directory, str)):
            continue
        links.setdefault(name, ModelLink(name, directory, url, _sha256(model)))
    return tuple(links.values())


def _sha256(model: dict[str, Any]) -> str | None:
    """The model's SHA-256 when given as one (other hash types are not used)."""
    digest = model.get("hash")
    if str(model.get("hash_type", "")).lower() != "sha256" or not isinstance(digest, str):
        return None
    return digest.lower() if re.fullmatch(r"[0-9a-fA-F]{64}", digest) else None


def _list(value: Any) -> list[Any]:
    return cast(list[Any], value) if isinstance(value, list) else []


def _stem(filename: str) -> str:
    """A Workflow id from a file name: lower case letters, digits, `-` and `_`."""
    stem = filename.rsplit("/", 1)[-1]
    for suffix in (".json", ".png", ".webp"):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
    slug = re.sub(r"[^a-z0-9_-]+", "-", stem.lower()).strip("-")
    return slug or "workflow"
