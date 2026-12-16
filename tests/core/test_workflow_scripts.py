"""Composite-action steps are one command, and every .github Python script is tested.

The ci-scripts check (scripts/rules/ci_scripts.py) reads the workflows under
.github/workflows and the shell scripts directly under .github. These tests
cover the two kinds of file it doesn't read: the composite actions under
.github/actions, whose run steps must be one command as workflow steps are,
and the Python scripts directly under .github, whose file names a test file
must contain, as the check requires of the shell scripts a workflow calls.
"""

from pathlib import Path

import pytest
import yaml

from scripts.rules.workflows import chains_commands, code_lines, parse_jobs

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


def is_one_command(script: str) -> bool:
    """Return whether a run: script, as YAML gives it, is one command.

    It is when it holds at most one text line of code, comment text lines
    aside, and chains no commands with &&, || or ;, as the ci-scripts check
    counts them.
    """
    code = "\n".join(
        line for line in script.splitlines() if not line.lstrip().startswith("#")
    )
    return code_lines(code) <= 1 and not chains_commands(code)


def longer_run_steps(action_text: str) -> list[str]:
    """Return the name of each run: step of a composite action that isn't one command.

    The ci-scripts check's workflow reader reads each step as it reads a
    workflow's, counting each text line of a folded (>) script. A YAML parser
    reads the script as the runner gets it, joining a plain or quoted value
    continued on another text line, which the reader doesn't follow. A step
    fails when either finds more than one line of code or a command chained
    with &&, || or ;.
    """
    jobs, problems = parse_jobs(steps_as_workflow(action_text))
    assert problems == []
    run_blocks = jobs["action"].run_blocks
    # The reader found every run step that a YAML parser finds, so no step
    # goes unchecked.
    run_steps = [
        step for step in yaml.safe_load(action_text)["runs"]["steps"] if "run" in step
    ]
    assert len(run_blocks) == len(run_steps)
    return [
        block.step
        for block, step in zip(run_blocks, run_steps, strict=True)
        if not block.single_line or not is_one_command(step["run"])
    ]


def test_composite_action_run_steps_are_one_command():
    actions = composite_actions()
    assert actions, "no composite action under .github/actions"
    longer_steps = [
        f"{action.relative_to(ROOT).as_posix()} :: {step}"
        for action in actions
        for step in longer_run_steps(action.read_text(encoding="utf-8"))
    ]
    # Move each step's commands into a tested script directly under .github,
    # and call it with one command.
    assert longer_steps == []


def test_a_command_continued_on_another_text_line_is_not_one_command():
    action = (
        "runs:\n"
        "  using: composite\n"
        "  steps:\n"
        "    - name: Continued\n"
        "      shell: bash\n"
        "      run: echo one\n"
        "        && echo two\n"
        "    - name: Quoted\n"
        "      shell: bash\n"
        '      run: "echo one;\n'
        '        echo two"\n'
        "    - name: Folded\n"
        "      shell: bash\n"
        "      run: >\n"
        "        echo one\n"
        "        echo two\n"
        "    - name: One command\n"
        "      shell: bash\n"
        "      run: |\n"
        "        # A comment text line runs nothing.\n"
        "        bash core/.github/example.sh\n"
    )
    assert longer_run_steps(action) == ["Continued", "Quoted", "Folded"]


# Composite actions whose one run: step is one command, each written in a way
# the check must accept.
ONE_COMMAND_ACTIONS = {
    "comment-after-the-command": """\
runs:
  using: composite
  steps:
    - name: Run
      shell: bash
      run: |
        bash core/.github/example.sh  # then a; b && c || d
""",
    "quoted-operators": """\
runs:
  using: composite
  steps:
    - name: Run
      shell: bash
      run: echo "one; two && three || four"
""",
    "expression-operators": """\
runs:
  using: composite
  steps:
    - name: Run
      shell: bash
      run: bash core/.github/example.sh "${{ inputs.first && inputs.second }}"
""",
    "action-input-named-run": """\
runs:
  using: composite
  steps:
    - name: Action
      uses: example/action@v1
      with:
        run: one; two
    - name: Run
      shell: bash
      run: bash core/.github/example.sh
""",
    "comment-after-the-steps-key": """\
runs:
  using: composite
  steps:  # The steps run in order.
    - name: Run
      shell: bash
      run: bash core/.github/example.sh
""",
}


@pytest.mark.parametrize(
    "action", list(ONE_COMMAND_ACTIONS.values()), ids=list(ONE_COMMAND_ACTIONS)
)
def test_a_step_that_runs_one_command_passes(action):
    assert longer_run_steps(action) == []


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
