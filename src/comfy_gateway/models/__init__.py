"""Models: the Resolver (loader-option matching, Catalog, Hugging Face) and verified downloads.

`prepare_models(...)` is the models step of `cg setup` and `cg setup --from-manifest`.
"""

from comfy_gateway.models import hub
from comfy_gateway.models.catalog import Catalog, CatalogEntry, CatalogError
from comfy_gateway.models.hf import Candidate, HuggingFace
from comfy_gateway.models.prepare import DownloadPlan, Prepared, prepare_models
from comfy_gateway.models.resolve import (
    PICKLE_EXTENSIONS,
    Requirement,
    bound_requirement,
    match,
    required_models,
)

__all__ = [
    "PICKLE_EXTENSIONS",
    "Candidate",
    "Catalog",
    "CatalogEntry",
    "CatalogError",
    "DownloadPlan",
    "HuggingFace",
    "Prepared",
    "Requirement",
    "bound_requirement",
    "hub",
    "match",
    "prepare_models",
    "required_models",
]
