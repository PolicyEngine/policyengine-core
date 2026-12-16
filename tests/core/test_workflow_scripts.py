"""Composite-action steps are one command, and every .github Python script is tested.

The ci-scripts check (scripts/rules/ci_scripts.py) reads the workflows under
.github/workflows and the shell scripts directly under .github. These tests
cover the two kinds of file it doesn't read: the composite actions under
.github/actions, whose run steps must be one command as workflow steps are,
and the Python scripts directly under .github, whose file names a test file
must contain, as the check requires of the shell scripts a workflow calls.
"""

from pathlib import Path

import yaml

from scripts.rules.workflows import parse_jobs

ROOT = Path(__file__).resolve().parents[2]
GITHUB = ROOT / ".github"
# The test files the ci-scripts check searches for a script's name, as
# [ci_scripts] test_globs in rules/registry.toml lists them.
TEST_GLOBS = ("tests/**/*.py", "scripts/rules/tests/*.py")
# A composite action's steps: key sits under runs:, two spaces in.
STEPS_INDENT = 2
STEPS_KEY = " " * STEPS_INDENT + "steps:"


def composite_actions() -> list[Path]:
    """Return every action under .github/actions whose steps run in a shell."""
    definitions = sorted(
        [*GITHUB.glob("actions/*/action.yaml"), *GITHUB.glob("actions/*/action.yml")]
    )
    return [
        definition
        for definition in definitions
        if yaml.safe_load(definition.read_text(encoding="utf-8"))["runs"].get("using")
        == "composite"
    ]


def steps_as_workflow(action_text: str) -> str:
    """Return a workflow whose one job, ``action``, has the action's steps.

    The ``steps:`` block under ``runs:`` moves two spaces in, under ``jobs:``
    and ``  action:``, so the workflow reader of the ci-scripts check reads
    each step's ``run:`` as it reads a workflow's.
    """
    lines = action_text.splitlines()
    start = next(
        index for index, line in enumerate(lines) if line.rstrip() == STEPS_KEY
    )
    steps = [lines[start]]
    for line in lines[start + 1 :]:
        # The block ends at the first line after it that isn't blank and isn't
        # indented past the steps: key.
        if line.strip() and len(line) - len(line.lstrip(" ")) <= STEPS_INDENT:
            break
        steps.append(line)
    return "\n".join(["jobs:", "  action:", *(f"  {line}" for line in steps)])


def test_composite_action_run_steps_are_one_command():
    actions = composite_actions()
    assert actions, "no composite action under .github/actions"
    longer_steps = []
    for action in actions:
        text = action.read_text(encoding="utf-8")
        jobs, problems = parse_jobs(steps_as_workflow(text))
        assert problems == [], action
        run_blocks = jobs["action"].run_blocks
        # The reader found every run step that a YAML parser finds, so no
        # step goes unchecked.
        run_steps = [
            step for step in yaml.safe_load(text)["runs"]["steps"] if "run" in step
        ]
        assert len(run_blocks) == len(run_steps), action
        relative = action.relative_to(ROOT).as_posix()
        longer_steps += [
            f"{relative} :: {block.step}"
            for block in run_blocks
            if not block.single_line
        ]
    # Move each step's commands into a tested script directly under .github,
    # and call it with one command.
    assert longer_steps == []


def test_every_python_script_under_github_is_named_by_a_test():
    this_file = Path(__file__).resolve()
    test_texts = [
        path.read_text(encoding="utf-8", errors="replace")
        for pattern in TEST_GLOBS
        for path in ROOT.glob(pattern)
        if path.is_file() and path.resolve() != this_file
    ]
    scripts = sorted(GITHUB.glob("*.py"))
    assert scripts, "no Python script directly under .github"
    untested = [
        script.name
        for script in scripts
        if not any(script.name in text for text in test_texts)
    ]
    # Add a test that runs or loads each script, in a file under tests/.
    assert untested == []
