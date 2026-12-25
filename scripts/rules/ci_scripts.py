"""The ci-scripts quality guard: workflow logic lives in tested shell scripts.

Three checks, each ratcheted against a baseline file listed in ``[ci_scripts]``:

1. A workflow ``run:`` block holds one line of code and no chained commands.
2. Every shell script a workflow calls is referenced by at least one test.
3. Every shell script in the script directories passes ``shellcheck``.

The workflows are the files ``[ci_scripts].workflows`` globs match, and the
script directories are ``[repository].script_directories``.

Anything found that isn't in the baseline fails, and so does a baseline entry
that no longer applies, so baselines only shrink.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from policyengine_core.tools._rules.baseline import baseline_lines
from policyengine_core.tools._rules.load import load_registry
from policyengine_core.tools._rules.model import CiScripts, Registry, Violation
from policyengine_core.tools._rules.resolve import clear_caches, workflow_jobs

REPO_ROOT = Path(__file__).resolve().parents[2]
SEPARATOR = " :: "
# Rule ids end with these names (``<repo>.ci.<name>``). Used to attribute a
# finding to its rule once the rule is enforced and has no baseline left.
RULE_NAMES = {
    "multiline": "multiline-run-is-script",
    "untested": "workflow-scripts-tested",
    "shellcheck": "shell-scripts-pass-shellcheck",
}


@dataclass
class Findings:
    """What one ci-scripts run found, as baseline-style entries for each check."""

    multiline: set[str] = field(default_factory=set)
    untested: set[str] = field(default_factory=set)
    shellcheck: set[str] | None = None  # None when shellcheck could not run
    notes: list[str] = field(default_factory=list)


def workflow_files(config: CiScripts, root: Path) -> list[Path]:
    """Return each workflow file one of the ``workflows`` globs matches, once."""
    return sorted({path for pattern in config.workflows for path in root.glob(pattern)})


def multiline_runs(config: CiScripts, root: Path) -> set[str]:
    """Return ``workflow :: job :: step`` for each run: block that is not one command.

    A block fails when it has more than one line of code, or chains commands with
    ``&&``, ``||`` or ``;``.
    """
    found = set()
    for workflow in workflow_files(config, root):
        relative = workflow.relative_to(root).as_posix()
        for job in workflow_jobs(root, relative)[0].values():
            for block in job.run_blocks:
                if not block.single_line:
                    found.add(SEPARATOR.join((relative, job.id, block.step)))
    return found


def called_scripts(config: CiScripts, root: Path) -> set[str]:
    """Shell scripts in the script directories that a workflow calls."""
    if not config.script_directories:
        return set()
    directories = "|".join(
        re.escape(directory.rstrip("/")) for directory in config.script_directories
    )
    pattern = re.compile(rf"(?:{directories})/[\w.-]+\.sh")
    called = set()
    for workflow in workflow_files(config, root):
        relative = workflow.relative_to(root).as_posix()
        for job in workflow_jobs(root, relative)[0].values():
            called.update(pattern.findall(job.run_text))
    return {path for path in called if (root / path).is_file()}


def untested_scripts(config: CiScripts, root: Path) -> set[str]:
    """Return the called scripts whose file name appears in no test file."""
    tests = [
        path.read_text(errors="replace")
        for pattern in config.test_globs
        for path in root.glob(pattern)
        if path.is_file() and ".venv" not in path.parts
    ]
    return {
        script
        for script in called_scripts(config, root)
        if not any(Path(script).name in text for text in tests)
    }


def shellcheck_failures(config: CiScripts, root: Path) -> set[str] | None:
    """Scripts with any shellcheck finding, or None if shellcheck isn't installed."""
    shellcheck = shutil.which("shellcheck")
    if shellcheck is None:
        return None
    scripts = sorted(
        path.relative_to(root).as_posix()
        for directory in config.script_directories
        for path in (root / directory).glob("*.sh")
    )
    if not scripts:
        return set()
    result = subprocess.run(
        [shellcheck, "--format=gcc", *scripts],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    return {line.split(":", 1)[0] for line in result.stdout.splitlines() if ":" in line}


def find(config: CiScripts, root: Path) -> Findings:
    """Run the three checks on freshly parsed workflows, noting a skipped shellcheck."""
    clear_caches()
    findings = Findings(
        multiline=multiline_runs(config, root),
        untested=untested_scripts(config, root),
        shellcheck=shellcheck_failures(config, root),
    )
    if findings.shellcheck is None:
        findings.notes.append(
            "shellcheck is not installed; the shellcheck check was skipped"
        )
    return findings


def _baseline(root: Path, path: str) -> set[str]:
    file = root / path
    if not file.is_file():
        return set()
    return set(baseline_lines(file.read_text(encoding="utf-8")))


def _rule_for(registry: Registry, baseline: str, check: str) -> str | None:
    for rule in registry.rules:
        if rule.baseline is not None and rule.baseline.file == baseline:
            return rule.id
    for rule in registry.rules:
        if rule.enforcer.get("name") == "ci-scripts" and rule.id.endswith(
            f".ci.{RULE_NAMES[check]}"
        ):
            return rule.id
    return None


def compare(registry: Registry, findings: Findings, root: Path) -> list[Violation]:
    """Report findings missing from their baseline and baseline entries now fixed.

    A check that could not run is skipped rather than reported.
    """
    config = registry.ci_scripts
    if config is None:
        msg = "the registry has no [ci_scripts] table"
        raise TypeError(msg)
    checks = (
        (
            "multiline",
            "multi-line run: block",
            findings.multiline,
            config.multiline_baseline,
            (
                "move the commands into a tested script under "
                f"{' or '.join(config.script_directories)} and call it from a "
                "single-line run:"
            ),
        ),
        (
            "untested",
            "untested workflow script",
            findings.untested,
            config.untested_baseline,
            "add a test that runs the script",
        ),
        (
            "shellcheck",
            "shellcheck finding in",
            findings.shellcheck,
            config.shellcheck_baseline,
            "fix what `shellcheck <script>` reports",
        ),
    )
    violations: list[Violation] = []
    for check, label, found, baseline_path, fix in checks:
        if found is None:
            continue
        rule_id = _rule_for(registry, baseline_path, check)
        baseline = _baseline(root, baseline_path)
        violations.extend(
            Violation(rule_id, "ci-scripts", f"{label} {entry}", fix)
            for entry in sorted(found - baseline)
        )
        violations.extend(
            Violation(
                rule_id,
                "ci-scripts",
                f"baseline entry no longer applies: {entry}",
                f"remove it from {baseline_path} and lower the rule's baseline count",
            )
            for entry in sorted(baseline - found)
        )
    return violations


def write_baselines(registry: Registry, findings: Findings, root: Path) -> None:
    """Record today's findings as the baselines (used once, when adopting the rule)."""
    config = registry.ci_scripts
    if config is None:
        msg = "the registry has no [ci_scripts] table"
        raise TypeError(msg)
    for found, path in (
        (findings.multiline, config.multiline_baseline),
        (findings.untested, config.untested_baseline),
        (findings.shellcheck, config.shellcheck_baseline),
    ):
        if found is None:
            continue
        lines = [
            "# Tolerated existing violations. This list may only shrink.",
            *sorted(found),
        ]
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text("\n".join(lines) + "\n")


def run_check(root: Path = REPO_ROOT) -> tuple[list[Violation], list[str]]:
    """Load the registry and return the ci-scripts violations and notes.

    A missing shellcheck is a violation on GitHub Actions and only a note elsewhere.
    """
    registry, violations = load_registry(root)
    if registry is None or registry.ci_scripts is None:
        return violations, [
            "no [ci_scripts] table in rules/registry.toml; nothing to check"
        ]
    findings = find(registry.ci_scripts, root)
    violations = compare(registry, findings, root)
    if findings.shellcheck is None and os.environ.get("GITHUB_ACTIONS"):
        violations.append(
            Violation(
                _rule_for(
                    registry, registry.ci_scripts.shellcheck_baseline, "shellcheck"
                ),
                "ci-scripts",
                "shellcheck is not installed in this CI job",
                "install it in the job (pip install shellcheck-py==<version>)",
            )
        )
    return violations, findings.notes


def check() -> list[str]:
    """Adapter for scripts/run_quality_guards.py."""
    violations, notes = run_check(REPO_ROOT)
    for note in notes:
        print(f"note: {note}")
    return [str(violation) for violation in violations]
