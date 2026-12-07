"""`cg test`: a Test run of one Workflow with its test overrides and Fixtures.

Two Jobs run with the Mapping's test overrides, the second with a different
seed. The Test run passes only if ComfyUI reports success, every declared output
exists with the right media type, images and video match the requested
width/height, audio and video match the requested duration, and the second seed
changes the output. Both Jobs and a `result.json` are kept in
`<Data folder>/test-runs/<workflow>/<timestamp>/`.

Every Test run is at a Test level (`comfy_gateway.levels`; without `--level`,
`standard` for a Predefined Template and `quick` for a Custom Workflow, as
`cg setup` does): its per-Task overrides are applied after the Mapping's test
overrides; `full` adds one large run after the two seeds, whose running out of
memory is reported (`LARGE_RUN_OOM`) but not a problem. A pass records the
level in the Workflow folder; `skip` runs nothing, marks the Workflow untested
and prints `UNTESTED <workflow> level=skip`.

Items: `JOB <workflow> job=... seed=... status=...` per Job, one line per problem
(`JOB_FAILED`, `MISSING_OUTPUT`, `WRONG_TYPE`, `WRONG_SIZE`, `WRONG_DURATION`,
`SEED_IGNORED`, `MISSING_FIXTURE`), `NO_SEED` when the Mapping has no seed to
vary, then `PASS <workflow> level=... dir=...` or
`FAIL <workflow> problems=<n> level=... dir=...`.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from comfy_gateway import levels
from comfy_gateway.comfy_client import ComfyRejected, ComfyUnavailable
from comfy_gateway.commands import load_config, require_comfy
from comfy_gateway.jobs import BUNDLED_FIXTURES, Job, JobError, Jobs, probe
from comfy_gateway.jsonfile import write_json
from comfy_gateway.levels import SKIP, Level
from comfy_gateway.mapping import Mapping, MappingError
from comfy_gateway.mapping.resolve import MAX_RANDOM_SEED
from comfy_gateway.mapping.schema import MEDIA_TYPES
from comfy_gateway.output import ExitCode, Reporter
from comfy_gateway.workflows import WorkflowFolder

RESULT_FILE = "result.json"
DURATION_TOLERANCE_S = 0.25


@dataclass(frozen=True)
class Problem:
    """Why a Test run fails, printed as one line under `code`."""

    code: str
    detail: str
    param: str | None = None
    output: str | None = None

    def fields(self) -> dict[str, str]:
        out = {"param": self.param, "output": self.output, "detail": self.detail}
        return {key: value for key, value in out.items() if value is not None}


def test_workflow(
    name: str, *, timeout: float, reporter: Reporter, level: Level | None = None
) -> ExitCode:
    """Test run `name` at `level` (None: `standard` for a Predefined Template, else `quick`)."""
    config = load_config(reporter)
    if config is None:
        return ExitCode.ERROR
    folder = WorkflowFolder(config.workflows_dir / name)
    if not folder.path.is_dir():
        reporter.item("NOT_FOUND", name, detail=f"no Workflow folder {name}")
        return ExitCode.ERROR
    try:
        loaded = folder.mapping()
        folder.graph()
    except MappingError as error:
        reporter.item("INVALID_MAPPING", name, detail=str(error))
        return ExitCode.VALIDATION_FAILED

    if level == SKIP:
        folder.set_tested(None)
        reporter.item("UNTESTED", name, level=SKIP)
        return ExitCode.OK
    level = level or levels.default_level(folder.source_spec())
    sized = levels.plan(level, levels.workflow_task(folder, loaded), loaded)
    request = sized.request(loaded.test_overrides)
    problems: list[Problem] = []
    for param_name, param in loaded.params.items():
        if param.type not in MEDIA_TYPES or param_name in request or param.default is not None:
            continue
        fixture = find_fixture(
            config.fixtures_dir,
            param_name,
            param.type,
            workflow=name,
            param_named_only=not param.required,
        )
        if fixture is None:
            if param.required:
                detail = f"put a {param.type} file at fixtures/{param_name}.<ext>"
                problems.append(Problem("MISSING_FIXTURE", detail, param=param_name))
            continue
        request[param_name] = str(fixture)
    if problems:
        return _finish(reporter, name, problems, None, level)

    if require_comfy(config, reporter) is None:
        return ExitCode.COMFY_DOWN
    run_dir = _run_dir(config.test_runs_dir / name)
    try:
        with Jobs(config) as jobs:

            def run(request: dict[str, Any], *, large: bool = False) -> Job:
                job = jobs.run(name, request, root=run_dir, timeout=timeout)
                if not job.done:
                    jobs.cancel(job.id)
                    job.error = f"did not finish within {timeout:g}s; cancelled"
                _report_job(reporter, job)
                if large and job.status == "error" and levels.is_out_of_memory(job.error):
                    detail = f"the large run ran out of memory: {job.error}"
                    reporter.item("LARGE_RUN_OOM", name, job=job.id, detail=detail)
                else:
                    problems.extend(check_outputs(job, loaded))
                return job

            first = run(request)
            if first.status == "success" and first.seed is not None:
                other = first.seed + 1 if first.seed < MAX_RANDOM_SEED else first.seed - 1
                seed_param = _seed_param(loaded, first)
                second = run({**request, seed_param: other})
                if second.status == "success" and _digests(first) == _digests(second):
                    detail = f"seed {first.seed} and {second.seed} gave identical outputs"
                    problems.append(Problem("SEED_IGNORED", detail, param=seed_param))
            elif first.status == "success":
                reporter.item("NO_SEED", name, detail="the Mapping has no seed Param to vary")
            if sized.large is not None and not problems:
                run({**request, **sized.large}, large=True)
    except (ComfyUnavailable, OSError) as error:
        reporter.item("COMFY_DOWN", config.comfy_url or "-", detail=str(error))
        return ExitCode.COMFY_DOWN
    except (JobError, ComfyRejected) as error:
        problems.append(Problem("JOB_FAILED", str(error)))
    code = _finish(reporter, name, problems, run_dir, level)
    if code == ExitCode.OK:
        folder.set_tested(level)
    return code


def find_fixture(
    project_fixtures: Path,
    param: str,
    kind: str,
    *,
    workflow: str | None = None,
    param_named_only: bool = False,
) -> Path | None:
    """The first fixture for a media Param, or None.

    Looked for in order: `fixtures/<workflow>/<param>.*` (a Predefined Template's own
    fixtures, copied there by `cg setup`), `fixtures/<param>.*`, `fixtures/<type>.*`,
    then the bundled `<type>.*`. With `param_named_only` (an optional media Param, left out of
    the Test run unless a fixture names it), only the first two.
    """
    places = [(project_fixtures / workflow, param)] if workflow else []
    places.append((project_fixtures, param))
    if not param_named_only:
        places += [(project_fixtures, kind), (BUNDLED_FIXTURES, kind)]
    for folder, stem in places:
        if folder.is_dir():
            for path in sorted(folder.glob(f"{stem}.*")):
                if path.is_file():
                    return path
    return None


def check_outputs(job: Job, loaded: Mapping) -> list[Problem]:
    """Problems with a finished Job's outputs against the Mapping and its final Params."""
    if job.status != "success":
        detail = job.error or f"the Job ended as {job.status}"
        return [Problem("JOB_FAILED", f"job {job.id}: {detail}")]
    problems: list[Problem] = []
    width, height = job.params.get("width"), job.params.get("height")
    duration = job.params.get("duration")
    for output in loaded.outputs:
        files = [o.path for o in job.outputs if o.name == output.name]
        if not files:
            detail = f"job {job.id}: node {output.node} produced no {output.type}"
            problems.append(Problem("MISSING_OUTPUT", detail, output=output.name))
            continue
        for path in files:
            info = probe(path.read_bytes())
            where = f"job {job.id}: {path.name}"
            if not info.is_type(output.type):
                detail = f"{where} is {info.format or 'unknown'}, expected {output.type}"
                problems.append(Problem("WRONG_TYPE", detail, output=output.name))
                continue
            if (
                output.type in ("image", "video")
                and isinstance(width, int)
                and isinstance(height, int)
                and info.width is not None
                and (info.width, info.height) != (width, height)
            ):
                detail = f"{where} is {info.width}x{info.height}, requested {width}x{height}"
                problems.append(Problem("WRONG_SIZE", detail, output=output.name))
            if (
                output.type in ("audio", "video")
                and isinstance(duration, (int, float))
                and info.duration is not None
                and abs(info.duration - duration) > DURATION_TOLERANCE_S
            ):
                detail = f"{where} lasts {info.duration:.2f}s, requested {duration}s"
                problems.append(Problem("WRONG_DURATION", detail, output=output.name))
    return problems


def _seed_param(loaded: Mapping, job: Job) -> str:
    if "seed" in loaded.params:
        return "seed"
    return next(n for n, v in job.params.items() if v == job.seed and n in loaded.params)


def _digests(job: Job) -> list[tuple[str, str]]:
    return sorted((o.name, hashlib.sha256(o.path.read_bytes()).hexdigest()) for o in job.outputs)


def _report_job(reporter: Reporter, job: Job) -> None:
    fields = {"job": job.id, "status": job.status}
    if job.seed is not None:
        fields["seed"] = str(job.seed)
    reporter.item("JOB", job.workflow, **fields)


def _run_dir(base: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path, n = base / stamp, 1
    while path.exists():
        n += 1
        path = base / f"{stamp}-{n}"
    path.mkdir(parents=True)
    return path


def _finish(
    reporter: Reporter,
    name: str,
    problems: list[Problem],
    run_dir: Path | None,
    level: Level,
) -> ExitCode:
    for problem in problems:
        reporter.item(problem.code, name, **problem.fields())
    where = {"level": level}
    if run_dir:
        where["dir"] = run_dir.as_posix()
        result = {
            "workflow": name,
            "level": level,
            "passed": not problems,
            "problems": [{"code": p.code, **p.fields()} for p in problems],
            "jobs": sorted(p.parent.name for p in run_dir.glob("*/job.json")),
        }
        write_json(run_dir / RESULT_FILE, result)
    if problems:
        reporter.item("FAIL", name, problems=str(len(problems)), **where)
        return ExitCode.TEST_FAILED
    reporter.item("PASS", name, **where)
    return ExitCode.OK
