"""Checks on .github that the rules tool's ci-scripts check doesn't make.

That check reads the files under .github/workflows and the shell scripts they
call. These tests read the composite actions and the Python scripts.
"""

import re
import textwrap
from pathlib import Path

import yaml

from scripts.rules.workflows import parse_jobs

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "rules" / "fixtures"


def fields(node: yaml.Node | None) -> dict[str, yaml.Node]:
    assert isinstance(node, yaml.MappingNode)
    return {key.value: value for key, value in node.value}


def run_steps(action: Path) -> list[tuple[str, str]]:
    """Return the name and the commands of each run: step of a composite action."""
    text = action.read_text(encoding="utf-8")
    steps = fields(fields(yaml.compose(text))["runs"]).get("steps")
    named_commands = []
    for step in map(fields, steps.value if steps else ()):
        if "run" not in step:
            continue
        run = step["run"]
        assert isinstance(run, yaml.ScalarNode)
        commands = run.value
        if run.style == ">":
            # YAML joins a folded block's rows, but the rules tool counts each.
            block = text[run.start_mark.index : run.end_mark.index]
            commands = textwrap.dedent(block.partition("\n")[2])
        name = step["name"].value if "name" in step else commands
        named_commands.append((name, commands))
    return named_commands


def is_one_command(commands: str) -> bool:
    """Apply the rules tool's definition, by giving it a workflow with one step."""
    jobs, _ = parse_jobs(
        "jobs:\n  action:\n    steps:\n      - run: |\n"
        + textwrap.indent(commands, " " * 10)
    )
    (block,) = jobs["action"].run_blocks
    return block.single_line


def steps_with_several_commands(folder: Path) -> list[str]:
    """Name each run: step, in the actions under a folder, that isn't one command."""
    actions = sorted(folder.rglob("action.y*ml"))
    assert actions, f"no action under {folder}"
    return [
        f"{action.parent.name}: {name}"
        for action in actions
        for name, commands in run_steps(action)
        if not is_one_command(commands)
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
        # Not as part of a longer name, such as a test module's.
        if not any(
            re.search(rf"(?<![\w.-]){re.escape(script.name)}", test) for test in tests
        )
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
    # Writing the script's name here would count as naming it in a test.
    scripts = [path.name for path in (fixtures / "bad" / ".github").iterdir()]
    assert untested_python_scripts(fixtures / "bad") == scripts
    assert untested_python_scripts(fixtures / "good") == []
