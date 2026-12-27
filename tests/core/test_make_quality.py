"""make quality runs every quality check, and only the Quality checks job runs them.

Rule core.quality.make-quality. make quality applies Ruff's fixes and then
runs make quality-check, which runs every check without changing a file.
pr.yaml's Quality checks job runs make quality-check, and no other pr.yaml job
runs a quality check, directly or through a make target, so a commit the
pre-commit hook passed fails CI only for the reasons
docs/engineering/skills/rules-registry.md#make-quality lists.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
MAKEFILE = ROOT / "Makefile"
PR_WORKFLOW = ROOT / ".github" / "workflows" / "pr.yaml"
QUALITY_JOB = "quality"
LOCKED = "uv run --frozen --all-extras"
QUALITY_CHECK_COMMANDS = [
    "uv lock --check",
    f"{LOCKED} ruff check .",
    f"{LOCKED} ruff format --check .",
    # --sync: uv sync makes .venv match uv.lock exactly, so a package the
    # lock doesn't list can't change which listed Pyright errors occur.
    f"{LOCKED} python -m scripts.rules pyright --sync",
    # --no-cache: Import Linter's cache keeps what each import resolved to until
    # its file changes, though adding or removing another module can change it.
    f"{LOCKED} lint-imports --no-cache pyproject.toml",
    # Outside GitHub Actions, empty token variables keep the guards from
    # looking up each downgraded rule's tracking issue on GitHub.
    (
        "$(if $(GITHUB_ACTIONS),,GH_TOKEN= GITHUB_TOKEN=) "
        f"{LOCKED} python scripts/run_quality_guards.py"
    ),
    # The base branch in CI, and the last commit in the pre-commit hook.
    (
        f"{LOCKED} policyengine-core check-formulas --base-ref "
        "$(if $(GITHUB_BASE_REF),origin/$(GITHUB_BASE_REF),HEAD)"
    ),
    (
        f"{LOCKED} policyengine-core check-usage --base-ref "
        "$(if $(GITHUB_BASE_REF),origin/$(GITHUB_BASE_REF),HEAD)"
    ),
]
QUALITY_COMMANDS = [
    f"{LOCKED} ruff check --fix .",
    f"{LOCKED} ruff format .",
    "$(MAKE) quality-check",
]
# What runs a quality check: the tools themselves, and the make targets that
# run them.
CHECK_COMMANDS = (
    "ruff",
    "pyright",
    "lint-imports",
    "run_quality_guards.py",
    "uv lock --check",
    "make quality",
)
MAKE_CALL = re.compile(r"(?<![\w-])make\s+([\w-]+)")


def make_rule(target: str) -> tuple[list[str], list[str]]:
    """Return ``target``'s prerequisites and its recipe's commands, in order.

    Return two empty lists when the Makefile has no such target.
    """
    header = re.compile(rf"^{re.escape(target)}\s*:(?!=)(.*)$")
    lines = MAKEFILE.read_text(encoding="utf-8").splitlines()
    matches = [(number, header.match(line)) for number, line in enumerate(lines)]
    found = [(number, match) for number, match in matches if match]
    if not found:
        return [], []
    start, match = found[0]
    commands = []
    for line in lines[start + 1 :]:
        if not line.startswith("\t"):
            break
        commands.append(line.strip())
    return match.group(1).split(), commands


def recipe(target: str) -> list[str]:
    """Return the commands of ``target``'s recipe in the Makefile, in order."""
    return make_rule(target)[1]


def executed_text(job: dict) -> str:
    """Return the run text of ``job``'s steps and of the make targets they run.

    A target's prerequisites run first, so they are followed too.
    """
    pieces = [step.get("run", "") for step in job.get("steps", [])]
    followed: set[str] = set()
    pending = [target for piece in pieces for target in MAKE_CALL.findall(piece)]
    while pending:
        target = pending.pop()
        if target in followed:
            continue
        followed.add(target)
        prerequisites, commands = make_rule(target)
        pieces.extend(commands)
        pending.extend(prerequisites)
        pending.extend(
            called for command in commands for called in MAKE_CALL.findall(command)
        )
    return "\n".join(pieces)


def test_quality_check_runs_every_check_without_changing_files():
    commands = recipe("quality-check")

    assert commands == QUALITY_CHECK_COMMANDS
    assert [
        command for command in commands if "--fix" in command or "--write" in command
    ] == []
    assert [
        command
        for command in commands
        if "ruff format" in command and "--check" not in command
    ] == []


def _planned_guards_command(github_actions: str | None) -> str:
    """Return the guards command make quality-check would run, without running it."""
    environment = {
        name: value
        for name, value in os.environ.items()
        if name
        not in {
            "GITHUB_ACTIONS",
            "MAKEFLAGS",
            "MFLAGS",
            "GNUMAKEFLAGS",
            "MAKEFILES",
            "MAKELEVEL",
        }
    }
    environment["GH_TOKEN"] = "stand-in-token"
    if github_actions is not None:
        environment["GITHUB_ACTIONS"] = github_actions
    planned = subprocess.run(
        ["make", "--dry-run", "--no-print-directory", "quality-check"],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    return next(
        command
        for command in planned.stdout.splitlines()
        if "run_quality_guards.py" in command
    )


def test_quality_check_looks_up_tracking_issues_only_in_github_actions():
    # With a token, the registry guard looks up every downgraded rule's issue
    # on GitHub, one call each, and outside CI a failed lookup fails the check:
    # the pre-commit hook would be slow, and stop commits made offline.
    assert _planned_guards_command(None).startswith("GH_TOKEN= GITHUB_TOKEN= uv run")
    assert _planned_guards_command("true").startswith("uv run")


def test_quality_applies_ruffs_fixes_then_runs_every_check():
    assert recipe("quality") == QUALITY_COMMANDS


def test_no_other_job_runs_the_quality_checks():
    jobs = yaml.safe_load(PR_WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    checks_by_job = {
        job_id: [check for check in CHECK_COMMANDS if check in executed_text(job)]
        for job_id, job in jobs.items()
    }

    assert QUALITY_JOB in jobs
    assert "make quality-check" in executed_text(jobs[QUALITY_JOB])
    assert {
        job_id: checks
        for job_id, checks in checks_by_job.items()
        if checks and job_id != QUALITY_JOB
    } == {}
