"""Checks on .github that the rules tool's ci-scripts check doesn't make.

That check reads the files under .github/workflows and the shell scripts they
call. These tests read the composite actions and the Python scripts.
"""

from pathlib import Path

import yaml

from scripts.rules.workflows import chains_commands, code_lines

ROOT = Path(__file__).resolve().parents[2]


def test_every_composite_action_run_step_holds_one_command():
    actions = sorted((ROOT / ".github" / "actions").glob("*/action.y*ml"))
    assert actions
    several_commands = [
        f"{action.parent.name}: {step.get('name', step['run'])}"
        for action in actions
        for step in yaml.safe_load(action.read_text(encoding="utf-8"))["runs"]["steps"]
        if "run" in step
        and (code_lines(step["run"]) > 1 or chains_commands(step["run"]))
    ]
    assert several_commands == []


def test_every_python_script_under_github_is_named_in_a_test():
    scripts = sorted((ROOT / ".github").rglob("*.py"))
    assert scripts
    tests = [
        path.read_text(encoding="utf-8") for path in (ROOT / "tests").rglob("test_*.py")
    ]
    untested = [
        script.name
        for script in scripts
        if not any(script.name in test for test in tests)
    ]
    assert untested == []
