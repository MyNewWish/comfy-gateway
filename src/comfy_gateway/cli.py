"""The `cg` command-line entry point.

Every command follows the output contract in `comfy_gateway.output`.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from comfy_gateway import __version__
from comfy_gateway.config import DOWNLOADERS
from comfy_gateway.doctor import run_doctor
from comfy_gateway.gc_cmd import collect_garbage
from comfy_gateway.levels import LEVELS
from comfy_gateway.mapping.schema import TASKS
from comfy_gateway.models_cmd import list_models
from comfy_gateway.output import ExitCode, Reporter
from comfy_gateway.project import init_project
from comfy_gateway.restart import RESTART_TIMEOUT, restart_command
from comfy_gateway.setup_cmd import setup_from_manifest, setup_workflow
from comfy_gateway.templates_cmd import list_templates
from comfy_gateway.testrun_cmd import test_workflow
from comfy_gateway.trust_cmd import approve, inspect_nodes
from comfy_gateway.validate_cmd import validate_workflows
from comfy_gateway.version_cmd import show_version, update_project


def _build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--json", action="store_true", help="print a final JSON summary line after the items"
    )

    parser = argparse.ArgumentParser(prog="cg", description="comfy-gateway command-line tool")
    parser.add_argument("--version", action="version", version=f"cg {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="<command>")

    init = commands.add_parser(
        "init",
        parents=[common],
        help="create a Project folder",
        description="Create a Project folder.",
    )
    init.add_argument("dir", type=Path, help="the Project folder to create")
    init.add_argument(
        "--data-dir",
        type=Path,
        help="the Data folder (default: <dir>/data, gitignored)",
    )
    init.add_argument(
        "--vendor",
        action="store_true",
        help="copy the gateway source into the Project folder instead of pinning a commit",
    )

    doctor = commands.add_parser(
        "doctor",
        parents=[common],
        help="find ComfyUI, check it and the GPU, and save its location to .env",
        description=(
            "Find ComfyUI, check whether it answers, probe the GPU and save COMFY_ROOT, "
            "COMFY_PYTHON, COMFY_URL and COMFY_LAUNCHER to .env."
        ),
    )
    doctor.add_argument(
        "--project",
        type=Path,
        help="the Project folder (default: CG_PROJECT_DIR, or the folder with .env above the cwd)",
    )
    doctor.add_argument(
        "--rediscover",
        action="store_true",
        help="search again even if .env already names a working ComfyUI",
    )
    doctor.add_argument(
        "--install-portable",
        action="store_true",
        help="Windows, when no ComfyUI is found: download, verify and unpack the latest "
        "portable build that `cg doctor` offered (this flag is your confirmation)",
    )
    doctor.add_argument(
        "--dest",
        type=Path,
        help="the folder to unpack the portable build into (default: the drive with most "
        "free space)",
    )

    validate = commands.add_parser(
        "validate",
        parents=[common],
        help="check Workflow Mappings against ComfyUI's node definitions",
        description="Check each Workflow's Mapping against its graph and the running "
        "ComfyUI's node definitions.",
    )
    validate.add_argument("workflows", nargs="*", help="Workflow ids (default: all)")

    setup = commands.add_parser(
        "setup",
        parents=[common],
        help="turn a workflow file, Template or URL into a Workflow and test it",
        description="Read a Source (a UI- or API-format workflow file, template:<name> for "
        "a Predefined Template (see `cg templates`) or one of ComfyUI's official templates, "
        "or a URL to JSON, a GitHub or Hugging Face "
        "file, or a PNG/WebP with an embedded workflow), write its Workflow folder, "
        "generate and validate the Mapping, and run a Test run. With several Sources, "
        "all are checked first, one with blockers is dropped, the rest install in order, "
        "and a summary gives each one READY, INSTALLED_UNTESTED, FAILED or DROPPED.",
    )
    setup.add_argument(
        "sources",
        nargs="*",
        metavar="source",
        help="workflow files, template:<name> or URLs, mixed (with --from-manifest: one "
        "Workflow id)",
    )
    setup.add_argument(
        "--name", help="the Workflow id (default: from the Source; only with a single Source)"
    )
    setup.add_argument(
        "--yes",
        action="store_true",
        help="download the planned models without asking (never approves anything)",
    )
    setup.add_argument(
        "--verify-existing",
        action="store_true",
        help="hash model files already present and compare them with the Manifest",
    )
    setup.add_argument(
        "--model",
        action="append",
        default=[],
        metavar="FILE=URL",
        help="the download URL of a model the Source names (e.g. a CANDIDATE's url)",
    )
    setup.add_argument(
        "--check",
        action="store_true",
        help="only report every blocker of every Source (secrets, Approvals, unresolved "
        "models, disk space, downloads to confirm); download, install and write nothing",
    )
    setup.add_argument(
        "--from-manifest",
        action="store_true",
        help="recreate the models of existing Workflows (all, or the one named) from their "
        "Manifests",
    )
    setup.add_argument(
        "--restart",
        action="store_true",
        help="restart ComfyUI once after all installs when Node packs were installed (without "
        "it, setup prints RESTART_NEEDED and skips those Workflows' Test runs)",
    )
    setup.add_argument(
        "--force",
        action="store_true",
        help="with --restart, restart ComfyUI even while prompts are queued",
    )
    setup.add_argument(
        "--test",
        choices=LEVELS,
        dest="test_level",
        help="the Test level of every Source: skip (install, serve marked untested: "
        "INSTALLED_UNTESTED), quick, standard or full (see `cg test --level`). Default: "
        "standard for template:<name>, quick for other Sources",
    )
    setup.add_argument(
        "--timeout", type=float, default=600.0, help="seconds to wait for each test Job"
    )
    setup.add_argument(
        "--downloader",
        choices=DOWNLOADERS,
        help="who downloads files hosted on Hugging Face: builtin (parallel ranged pieces) or "
        "hf (huggingface_hub, the extra comfy-gateway[hf]); other hosts always use builtin. "
        "Default: CG_DOWNLOADER, else builtin",
    )

    models = commands.add_parser(
        "models",
        parents=[common],
        help="list each Workflow's models (from its Manifest) and whether they are present",
        description="List the models every Workflow's Manifest records (file, folder, size, "
        "SHA-256, URL) and whether ComfyUI has them on this machine. With --verify, hash "
        "the present files against the Manifest. Downloads nothing: `cg setup "
        "--from-manifest` does.",
    )
    models.add_argument("workflows", nargs="*", help="Workflow ids (default: all)")
    models.add_argument(
        "--verify", action="store_true", help="hash present files and compare with the Manifest"
    )

    test = commands.add_parser(
        "test",
        parents=[common],
        help="run a Workflow with its test overrides and Fixtures and check the outputs",
        description="Test run: run a Workflow twice (two seeds) with its test overrides and "
        "Fixtures, check output types, dimensions and durations, and keep the results in "
        "the Data folder.",
    )
    test.add_argument("workflow", help="the Workflow id")
    test.add_argument(
        "--level",
        choices=LEVELS,
        help="skip (mark untested), quick (video 1 s, image about 1K, audio 5 s), standard "
        "(the Task's reference job) or full (standard, then a large run); a passed level is "
        "recorded in the Workflow folder. Default: standard for a Predefined Template, quick "
        "for a Custom Workflow",
    )
    test.add_argument(
        "--timeout", type=float, default=600.0, help="seconds to wait for each Job (default 600)"
    )

    serve = commands.add_parser(
        "serve",
        parents=[common],
        help="serve every valid Workflow as an OpenAI-compatible API and MCP (/mcp)",
        description="Start ComfyUI if needed (unless COMFY_AUTOSTART=false), load and validate "
        "the Workflows, and serve them. Binds CG_HOST:CG_PORT (default 127.0.0.1:8100); a "
        "non-local bind needs GATEWAY_API_KEY in .env.",
    )
    serve.add_argument(
        "--project",
        type=Path,
        help="the Project folder (default: CG_PROJECT_DIR, or the folder with .env above the cwd)",
    )
    serve.add_argument("--host", help="the address to bind (default CG_HOST or 127.0.0.1)")
    serve.add_argument("--port", type=int, help="the port to listen on (default CG_PORT or 8100)")
    serve.add_argument(
        "--print-config",
        action="store_true",
        help="print MCP and OpenAI client configuration snippets (Claude Code, Codex, Cursor, "
        "Claude Desktop, OpenAI SDK) for this address and exit without serving",
    )

    nodes = commands.add_parser(
        "nodes",
        help="Node pack commands (inspect)",
        description="Node pack commands.",
    )
    nodes_commands = nodes.add_subparsers(dest="nodes_command", metavar="<nodes command>")
    inspect = nodes_commands.add_parser(
        "inspect",
        parents=[common],
        help="print and save the Trust report of a Node pack at a commit",
        description="Trust report of a Node pack: provenance, ComfyUI-Manager and Registry "
        "listing and scan status, a static scan of its source at the commit (file:line "
        "links) and requirements checks, with a low / review / high verdict. Saved in the "
        "Data folder's reports/nodes/. Never approves anything by itself.",
    )
    inspect.add_argument(
        "pack",
        help="owner/name or a GitHub URL, optionally @<commit> (default: the current head)",
    )

    restart = commands.add_parser(
        "restart",
        parents=[common],
        help="restart the local ComfyUI (Manager reboot, else stop and relaunch)",
        description="Restart the local ComfyUI: ComfyUI-Manager's reboot when it has one, "
        "else stop the process on ComfyUI's port and run COMFY_LAUNCHER again; then wait "
        "until it answers. Refused while any prompt is running or queued unless --force. "
        "A ComfyUI that is down is started.",
    )
    restart.add_argument(
        "--force", action="store_true", help="restart even while prompts are running or queued"
    )
    restart.add_argument(
        "--timeout",
        type=float,
        default=RESTART_TIMEOUT,
        help=f"seconds to wait for ComfyUI to answer (default {RESTART_TIMEOUT:.0f})",
    )

    approve_parser = commands.add_parser(
        "approve",
        parents=[common],
        help="approve a Node pack at a commit or a pickle model file at a SHA-256",
        description="Record your Approval in the Manifests that pin this commit or SHA-256. "
        "Needs the Trust report of exactly that commit / hash. Changing the pin voids it.",
    )
    approve_parser.add_argument("target", help="<pack>@<commit> or <file>@<sha256>")

    mcp = commands.add_parser(
        "mcp",
        parents=[common],
        help="serve every valid Workflow as an MCP server on stdin/stdout",
        description="Run the MCP server (the tools and prompts `cg serve` offers at /mcp) on "
        "stdin/stdout for MCP clients that cannot use HTTP. Starts ComfyUI if needed.",
    )
    mcp.add_argument(
        "--stdio", action="store_true", required=True, help="speak MCP on stdin/stdout"
    )
    mcp.add_argument(
        "--project",
        type=Path,
        help="the Project folder (default: CG_PROJECT_DIR, or the folder with .env above the cwd)",
    )

    templates = commands.add_parser(
        "templates",
        parents=[common],
        help="list the Predefined Templates and installed Custom Workflows by Task",
        description="List the Predefined Templates: one TEMPLATE line each in the predefined "
        "section, with the Tasks it serves, its label within each Task (fast, balanced, "
        "best_quality), when to pick it, its version, kind, the Source to pass to `cg setup`, "
        "title and description, plus its install state (installed, partial with the bytes "
        "left, not_installed), download size, VRAM need and rating for this machine's GPU "
        "and requirements. Templates rated insufficient for the VRAM are hidden unless --all. "
        "Then the custom section: the Project's installed Custom Workflows with the Tasks in "
        "their Mapping (no label), and a bring-your-own entry for a workflow file or URL. "
        "Works with ComfyUI down.",
    )
    templates.add_argument(
        "--task",
        choices=TASKS,
        help="list only the Templates and Custom Workflows serving this Task",
    )
    templates.add_argument(
        "--all",
        action="store_true",
        help="also list the Templates rated insufficient for this machine's VRAM",
    )

    commands.add_parser(
        "version",
        parents=[common],
        help="print this gateway's version, commit and skill_api",
        description="Print one VERSION line: the gateway's version, git commit and skill_api, "
        "the number the comfy-setup and comfy-serve skills check before they start.",
    )

    update = commands.add_parser(
        "update",
        parents=[common],
        help="pin the Project folder to the comfy-gateway code running this command",
        description="Pin the Project folder's comfy-gateway to the code running this command "
        "and sync it with `uv add`. Run the latest code through uvx: `uvx --refresh --from "
        "git+https://github.com/MyNewWish/comfy-gateway cg update`. Workflows, Mappings, "
        "Manifests and .env are not touched.",
    )
    update.add_argument(
        "--project",
        type=Path,
        help="the Project folder (default: CG_PROJECT_DIR, or the folder with .env above the cwd)",
    )

    gc = commands.add_parser(
        "gc",
        parents=[common],
        help="remove old gateway inputs from the Data folder and ComfyUI's input folder",
        description="Remove reference inputs the gateway stored or uploaded (Data folder "
        "inputs/ and ComfyUI's input/cg/) that are older than --older-than and not used by "
        "a newer Job. Files the gateway did not create are never touched. Never runs "
        "automatically.",
    )
    gc.add_argument(
        "--older-than",
        required=True,
        metavar="AGE",
        help="age such as 30d, 12h, 90m, 2w or 45s",
    )
    gc.add_argument(
        "--dry-run", action="store_true", help="list what would be removed, remove nothing"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return ExitCode.OK

    reporter = Reporter(args.command, json_summary=args.json)
    if args.command == "init":
        code = init_project(args.dir, data_dir=args.data_dir, vendor=args.vendor, reporter=reporter)
        return reporter.finish(code)
    if args.command == "doctor":
        code = run_doctor(
            args.project,
            rediscover=args.rediscover,
            reporter=reporter,
            install_portable=args.install_portable,
            dest=args.dest,
        )
        return reporter.finish(code)
    if args.command == "validate":
        return reporter.finish(validate_workflows(args.workflows, reporter=reporter))
    if args.command == "setup":
        if args.from_manifest:
            if len(args.sources) > 1:
                parser.error("--from-manifest takes at most one Workflow id")
            code = setup_from_manifest(
                args.sources[0] if args.sources else None,
                reporter=reporter,
                yes=args.yes,
                verify_existing=args.verify_existing,
                force=args.force,
                restart=args.restart,
                downloader=args.downloader,
            )
            return reporter.finish(code)
        if not args.sources:
            parser.error("setup needs a source (or --from-manifest)")
        if args.name is not None and len(args.sources) > 1:
            parser.error("--name only applies to a single Source")
        model_urls: dict[str, str] = {}
        for choice in args.model:
            filename, sep, url = str(choice).partition("=")
            if not sep or not filename or not url:
                parser.error(f"--model needs FILE=URL, got {choice!r}")
            model_urls[filename] = url
        code = setup_workflow(
            args.sources,
            name=args.name,
            timeout=args.timeout,
            reporter=reporter,
            yes=args.yes,
            verify_existing=args.verify_existing,
            model_urls=model_urls,
            force=args.force,
            check=args.check,
            restart=args.restart,
            test_level=args.test_level,
            downloader=args.downloader,
        )
        return reporter.finish(code)
    if args.command == "models":
        return reporter.finish(list_models(args.workflows, verify=args.verify, reporter=reporter))
    if args.command == "test":
        return reporter.finish(
            test_workflow(args.workflow, timeout=args.timeout, reporter=reporter, level=args.level)
        )
    if args.command == "serve":
        from comfy_gateway.server.serve_cmd import serve

        return reporter.finish(
            serve(
                args.project,
                host=args.host,
                port=args.port,
                reporter=reporter,
                print_config=args.print_config,
            )
        )
    if args.command == "nodes":
        if args.nodes_command != "inspect":
            parser.error("cg nodes needs a command: inspect")
        return reporter.finish(inspect_nodes(args.pack, reporter=reporter))
    if args.command == "restart":
        return reporter.finish(
            restart_command(force=args.force, timeout=args.timeout, reporter=reporter)
        )
    if args.command == "approve":
        return reporter.finish(approve(args.target, reporter=reporter))
    if args.command == "mcp":
        from comfy_gateway.server.mcp_cmd import mcp_stdio

        return reporter.finish(mcp_stdio(args.project, reporter=reporter))
    if args.command == "templates":
        return reporter.finish(list_templates(args.task, show_all=args.all, reporter=reporter))
    if args.command == "version":
        return reporter.finish(show_version(reporter))
    if args.command == "update":
        return reporter.finish(update_project(args.project, reporter))
    if args.command == "gc":
        return reporter.finish(
            collect_garbage(args.older_than, dry_run=args.dry_run, reporter=reporter)
        )
    parser.error(f"unknown command {args.command}")
