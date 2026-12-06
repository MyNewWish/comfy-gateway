"""Mapping: a Workflow's public interface and how Params reach the graph.

- `generate` recognises common nodes in an API-format workflow;
- `resolve` turns a client request into final Param values (defaults, `from` +
  Transforms, random seeds) and `apply` writes them into a copy of the graph,
  after `prune` removed the loaders of optional media Params left unset;
- `merge` combines a regenerated Mapping with the user's edited one;
- `validate` checks a Mapping against the graph and ComfyUI's node definitions.
"""

from comfy_gateway.mapping.generate import generate
from comfy_gateway.mapping.merge import Merged, merge
from comfy_gateway.mapping.resolve import apply, prune, resolve, unset_media
from comfy_gateway.mapping.schema import (
    RANDOM,
    Bind,
    Mapping,
    MappingError,
    Output,
    Param,
    Problem,
)
from comfy_gateway.mapping.validate import validate

__all__ = [
    "RANDOM",
    "Bind",
    "Mapping",
    "MappingError",
    "Merged",
    "Output",
    "Param",
    "Problem",
    "apply",
    "generate",
    "merge",
    "prune",
    "resolve",
    "unset_media",
    "validate",
]
