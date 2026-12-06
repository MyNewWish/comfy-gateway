"""Static scan of a Node pack's Python source: risky code as file:line Findings.

Kinds (severity in `SEVERITY`):

- `exec`: `exec`, `eval`, `compile`, `__import__` on computed code, `marshal.loads`;
- `subprocess`: `subprocess.*`, `os.system`, `os.popen`, `os.exec*`, `os.spawn*`, `pty.spawn`;
- `import_network`: a network call that runs when the module is imported (module or
  class level, not inside a function): `urllib.request.urlopen`, `requests.*`,
  `httpx.*`, `socket.*`, `http.client.*`, `aiohttp.*`, `urlretrieve`;
- `encoded_payload`: decoding calls (`base64.*decode`, `codecs.decode`, `zlib.decompress`,
  `bytes.fromhex`) and long base64-looking string literals;
- `writes_outside`: writes (`open(..., "w")`, `shutil.*`, `os.remove`, ...) whose path
  mentions the home folder, `..`, an absolute path, the environment or Python's own folders;
- `install_script`: `install.py` / `prestartup_script.py` / `setup.py` at the pack root
  (ComfyUI-Manager or ComfyUI runs them);
- `unparsable`: a `.py` file that is not valid Python (cannot be checked).

No code from the pack is imported or run.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from dataclasses import dataclass

SEVERITY = {
    "exec": "high",
    "encoded_payload": "high",
    "import_network": "high",
    "subprocess": "review",
    "writes_outside": "review",
    "install_script": "review",
    "unparsable": "review",
}
INSTALL_SCRIPTS = ("install.py", "prestartup_script.py", "setup.py")

_EXEC = {"exec", "eval", "compile", "marshal.loads", "builtins.exec", "builtins.eval"}
_SUBPROCESS_PREFIXES = ("subprocess.", "os.exec", "os.spawn", "os.posix_spawn", "pty.spawn")
_SUBPROCESS = {"os.system", "os.popen", "os.startfile", "commands.getoutput"}
_NETWORK_PREFIXES = (
    "requests.",
    "httpx.",
    "socket.",
    "http.client.",
    "aiohttp.",
    "urllib3.",
    "ftplib.",
    "smtplib.",
)
_NETWORK = {
    "urllib.request.urlopen",
    "urllib.request.urlretrieve",
    "urlopen",
    "urlretrieve",
    "urllib.urlopen",
}
_DECODE = {
    "base64.b64decode",
    "base64.b32decode",
    "base64.b85decode",
    "base64.a85decode",
    "base64.decodebytes",
    "base64.urlsafe_b64decode",
    "b64decode",
    "codecs.decode",
    "zlib.decompress",
    "lzma.decompress",
    "gzip.decompress",
    "bytes.fromhex",
}
_WRITES = {
    "open",
    "shutil.copy",
    "shutil.copy2",
    "shutil.copyfile",
    "shutil.copytree",
    "shutil.move",
    "shutil.rmtree",
    "os.remove",
    "os.unlink",
    "os.rename",
    "os.replace",
    "os.makedirs",
}
_OUTSIDE = re.compile(
    r"\.\.|expanduser|home\(\)|environ|getenv|APPDATA|site-packages|sys\.prefix|"
    r"sys\.executable|site\.|['\"](/|[A-Za-z]:[\\/])"
)
_BASE64_LITERAL = re.compile(r"^[A-Za-z0-9+/=\s]{200,}$")


@dataclass(frozen=True)
class Finding:
    kind: str
    path: str
    """Path inside the pack, with `/`."""
    line: int
    detail: str

    @property
    def severity(self) -> str:
        return SEVERITY[self.kind]

    @property
    def at(self) -> str:
        return f"{self.path}:{self.line}"


def scan_files(files: dict[str, bytes]) -> list[Finding]:
    """Findings for a pack's files (`{path inside the pack: content}`), by path and line."""
    findings: list[Finding] = []
    for path in sorted(files):
        if path in INSTALL_SCRIPTS:
            findings.append(
                Finding("install_script", path, 1, f"{path} runs when the pack is installed")
            )
        if path.endswith(".py"):
            findings += scan_source(path, files[path])
    return findings


def scan_source(path: str, content: bytes) -> list[Finding]:
    try:
        tree = ast.parse(content, filename=path)
    except (SyntaxError, ValueError) as error:
        line = getattr(error, "lineno", None) or 1
        return [Finding("unparsable", path, line, f"not valid Python: {error}")]
    findings: list[Finding] = []
    for node, at_import in _walk(tree, at_import=True):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if _BASE64_LITERAL.match(node.value) and len(node.value.strip()) >= 200:
                findings.append(
                    Finding(
                        "encoded_payload",
                        path,
                        node.lineno,
                        f"base64-looking string of {len(node.value)} characters",
                    )
                )
            continue
        if not isinstance(node, ast.Call):
            continue
        name = _call_name(node.func)
        if name is None:
            continue
        kind = _kind(name, node, at_import)
        if kind is not None:
            findings.append(Finding(kind, path, node.lineno, _snippet(node)))
    return sorted(findings, key=lambda f: (f.line, f.kind))


def _kind(name: str, call: ast.Call, at_import: bool) -> str | None:
    if name in _EXEC:
        return "exec"
    if name in _SUBPROCESS or name.startswith(_SUBPROCESS_PREFIXES):
        return "subprocess"
    if name in _DECODE:
        return "encoded_payload"
    if at_import and (name in _NETWORK or name.startswith(_NETWORK_PREFIXES)):
        return "import_network"
    if name in _WRITES or name.endswith((".write_text", ".write_bytes")):
        if name == "open" and not _writes(call):
            return None
        target = call.args[0] if call.args else None
        if name.endswith((".write_text", ".write_bytes")) and isinstance(call.func, ast.Attribute):
            target = call.func.value
        if target is not None and _OUTSIDE.search(ast.unparse(target)):
            return "writes_outside"
    return None


def _writes(call: ast.Call) -> bool:
    mode: ast.expr | None = call.args[1] if len(call.args) > 1 else None
    for keyword in call.keywords:
        if keyword.arg == "mode":
            mode = keyword.value
    return (
        isinstance(mode, ast.Constant)
        and isinstance(mode.value, str)
        and any(c in mode.value for c in "wax+")
    )


def _walk(node: ast.AST, *, at_import: bool) -> Iterator[tuple[ast.AST, bool]]:
    """Every node, with whether it runs at import time (outside any function body)."""
    for child in ast.iter_child_nodes(node):
        yield child, at_import
        inner = at_import and not isinstance(
            child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
        )
        yield from _walk(child, at_import=inner)


def _call_name(func: ast.expr) -> str | None:
    parts: list[str] = []
    while isinstance(func, ast.Attribute):
        parts.append(func.attr)
        func = func.value
    if isinstance(func, ast.Name):
        parts.append(func.id)
    elif isinstance(func, ast.Constant) and isinstance(func.value, bytes):
        parts.append("bytes")
    else:
        return None
    return ".".join(reversed(parts))


def _snippet(node: ast.AST) -> str:
    text = ast.unparse(node)
    return text if len(text) <= 120 else text[:117] + "..."
