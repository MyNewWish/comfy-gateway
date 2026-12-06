# 2. Separate tool, Project folder and Data folder

Status: accepted (2026-12-05)

## Context
Users must be able to keep and run their setup without Claude or this repo, and generated media must not end up in their git history.

## Decision
This repo ships the package and skills only. `cg init` creates a Project folder (config, Workflows, launch scripts) that pins the package at a commit, or vendors it with `--vendor`. All inputs, outputs, Test runs, logs and reports go to a gitignored Data folder set by `CG_DATA_DIR`.

## Consequences
Two locations to reason about; every path in code goes through Config. A Project folder is portable and reproducible on its own.

## Amendment (2026-12-06): tested state
Each Workflow folder holds a `tested.json` recording the Test level the Workflow last passed (or `null` when it is marked untested). That is part of the Workflow's configuration, like its Mapping and Manifest: it travels with the Project folder and decides how the Workflow is listed. The Test runs themselves (jobs, outputs, `result.json`) stay in the Data folder.
