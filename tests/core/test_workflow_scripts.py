"""Checks on .github that the rules tool's ci-scripts check doesn't make.

That check reads the files under .github/workflows and the shell scripts they
call. These tests read the composite actions and the Python scripts.
"""

import re
import textwrap
from pathlib import Path

import yaml

from scripts.rules.workflows import RunBlock, parse_jobs

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "rules" / "fixtures"


def run_blocks(action: Path) -> tuple[RunBlock, ...]:
    """Read a composite action's run: steps as the rules tool reads a workflow's.

    The tool reads only workflows, so it gets the action's steps as one job.
    """
    text = action.read_text(encoding="utf-8")
    steps = yaml.safe_load(text)["runs"].get("steps", [])
    runs = re.search(r"^runs:[ ]*\n((?:[ #].*\n|\n)*)", text + "\n", re.MULTILINE)
    assert runs, f"{action} has no runs: block"
    jobs, problems = parse_jobs(
        "jobs:\n  action:\n" + textwrap.indent(runs.group(1), "  ")
    )
    assert problems == [], action
    blocks = tuple(jobs["action"].run_blocks)
    assert len(blocks) == sum("run" in step for step in steps), action
    return blocks


def steps_with_several_commands(folder: Path) -> list[str]:
    """Name each run: step, in the actions under a folder, that isn't one command."""
    actions = sorted(folder.rglob("action.y*ml"))
    assert actions, f"no action under {folder}"
    return [
        f"{action.parent.name}: {block.step}"
        for action in actions
        for block in run_blocks(action)
        if not block.single_line
    ]


def untested_python_scripts(root: Path) -> list[str]:
    """Name each Python script under .github that no test file names."""
    scripts = sorted((root / ".github").rglob("*.py"))
    assert scripts, f"no Python script under {root / '.github'}"
    tests = [
        path.read_text(encoding="utf-8") for path in (root / "tests").rglob("test_*.py")
    ]
    return [
        script.name
        for script in scripts
        if not any(script.name in test for test in tests)
    ]


def test_every_composite_action_run_step_holds_one_command():
    assert steps_with_several_commands(ROOT / ".github" / "actions") == []


def test_rule_proof_action_run_is_one_command():
    fixtures = FIXTURES / "core.ci.action-run-is-one-command"
    reported = steps_with_several_commands(fixtures)
    assert reported == [
        "bad: Two commands on two rows",
        "bad: Two chained commands",
        "bad: One command folded over two rows",
        "bad: Two commands chained on the next row",
        "bad: Two chained commands below the key",
    ]


def test_every_python_script_under_github_is_named_in_a_test():
    assert untested_python_scripts(ROOT) == []


def test_rule_proof_python_workflow_scripts_tested():
    fixtures = FIXTURES / "core.ci.python-workflow-scripts-tested"
    assert untested_python_scripts(fixtures / "bad") == ["publish_release.py"]
    assert untested_python_scripts(fixtures / "good") == []
