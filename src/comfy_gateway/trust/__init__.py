"""Trust: Trust reports and verdicts for Node packs and pickle model files; Approvals.

- `inspect_pack(config, spec) -> PackReport` (provenance, listings, static scan,
  requirements checks; saved in `<Data>/reports/nodes/`);
- `inspect_pickle(...) -> PickleReport` (Hugging Face scan status, picklescan
  globals of the quarantined file; saved in `<Data>/reports/models/`);
- `pack_approved(entry)`, `model_approved(entry)`: the Manifest check, pinned to
  commit / SHA-256; `approve_pack`, `approve_model` record one.

ADR 5: a verdict never approves anything; only the user does (`cg approve`, or a
yes at the interactive prompt).
"""

from comfy_gateway.trust.approval import (
    ManifestFile,
    approve_model,
    approve_pack,
    ask,
    manifests,
    model_approved,
    pack_approved,
)
from comfy_gateway.trust.packs import (
    PackRef,
    PackReport,
    TrustError,
    inspect_pack,
    pack_key,
    parse_pack,
)
from comfy_gateway.trust.pickles import (
    PickleReport,
    hf_alternatives,
    hf_scan_status,
    inspect_pickle,
    quarantine_dir,
    quarantined,
)
from comfy_gateway.trust.verdict import VERDICTS, load_report, report_path

__all__ = [
    "VERDICTS",
    "ManifestFile",
    "PackRef",
    "PackReport",
    "PickleReport",
    "TrustError",
    "approve_model",
    "approve_pack",
    "ask",
    "hf_alternatives",
    "hf_scan_status",
    "inspect_pack",
    "inspect_pickle",
    "load_report",
    "manifests",
    "model_approved",
    "pack_approved",
    "pack_key",
    "parse_pack",
    "quarantine_dir",
    "quarantined",
    "report_path",
]
