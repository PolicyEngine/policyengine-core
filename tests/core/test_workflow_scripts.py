"""Composite-action steps are one command, and every .github Python script is tested.

The ci-scripts check (scripts/rules/ci_scripts.py) reads the workflows under
.github/workflows and the shell scripts directly under .github. These tests
cover the two kinds of file it doesn't read: the composite actions under
.github/actions, whose run steps must be one command, and the Python scripts
directly under .github, whose file names a test file must contain, as the
check requires of the shell scripts a workflow calls.
"""

from pathlib import Path

import pytest
import yaml

from policyengine_core.tools._rules.load import load_registry
from policyengine_core.tools._rules.workflows import parse_jobs

ROOT = Path(__file__).resolve().parents[2]
GITHUB = ROOT / ".github"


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


def mapping_value(node: yaml.Node | None, key: str) -> yaml.Node | None:
    """Return the node under ``key`` in a YAML mapping node, or None."""
    assert isinstance(node, yaml.MappingNode), f"{key}: is not under a mapping"
    return next(
        (value for key_node, value in node.value if key_node.value == key), None
    )


def run_scripts(action_text: str) -> list[tuple[str, str]]:
    """Return the label and script of each run: step of a composite action.

    A step's label is its name, or ``step <number>`` counting from 1. Its
    script is the text YAML gives the runner, which joins a plain or quoted
    value continued on another text line; a folded (>) script keeps each of
    its text lines, because the ci-scripts check counts each line written in
    a workflow.
    """
    steps = mapping_value(mapping_value(yaml.compose(action_text), "runs"), "steps")
    assert isinstance(steps, yaml.SequenceNode), "runs: has no list of steps"
    scripts = []
    for number, step in enumerate(steps.value, 1):
        run = mapping_value(step, "run")
        if run is None:
            continue
        assert isinstance(run, yaml.ScalarNode), f"step {number}'s run: isn't text"
        name = mapping_value(step, "name")
        label = (isinstance(name, yaml.ScalarNode) and name.value) or f"step {number}"
        script = run.value
        if run.style == ">":
            # The text lines after the > indicator, as written.
            written = action_text[run.start_mark.index : run.end_mark.index]
            script = "\n".join(written.splitlines()[1:])
        scripts.append((label, script))
    return scripts


def is_one_command(script: str) -> bool:
    """Return whether a run: script is one command, as the ci-scripts check counts.

    The check's workflow reader reads the script as a literal (|) script. It
    is one command when it holds at most one text line of code, comments
    aside, and chains no commands with &&, || or ; outside quotes and ${{ }}
    expressions.
    """
    indented = "".join(f"          {line}\n" for line in script.splitlines())
    jobs, problems = parse_jobs(
        f"jobs:\n  check:\n    steps:\n      - run: |\n{indented}"
    )
    assert problems == [], problems
    return all(block.single_line for block in jobs["check"].run_blocks)


def longer_run_steps(action_text: str) -> list[str]:
    """Return the label of each composite-action run: step that isn't one command."""
    return [
        label
        for label, script in run_scripts(action_text)
        if not is_one_command(script)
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
        "    - name: Two lines\n"
        "      shell: bash\n"
        "      run: |\n"
        "        echo one\n"
        "        echo two\n"
        "    - name: Chained\n"
        "      shell: bash\n"
        "      run: echo one && echo two\n"
        "    - shell: bash\n"
        "      run: echo one; echo two\n"
    )
    assert longer_run_steps(action) == [
        "Continued",
        "Quoted",
        "Folded",
        "Two lines",
        "Chained",
        "step 7",
    ]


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
    "steps-at-the-steps-key-column": """\
runs:
  using: composite
  steps:
  - name: Run
    shell: bash
    run: bash core/.github/example.sh
""",
    "comment-between-steps": """\
runs:
  using: composite
  steps:
    - name: First
      shell: bash
      run: bash core/.github/example.sh
# The second step runs after the first.
    - name: Second
      shell: bash
      run: bash core/.github/example.sh
""",
    "four-space-indentation": """\
runs:
    using: composite
    steps:
        - name: Run
          shell: bash
          run: bash core/.github/example.sh
""",
    "name-continued-on-another-line": """\
runs:
  using: composite
  steps:
    - name: Run the
        example script
      shell: bash
      run: bash core/.github/example.sh
""",
    "name-with-a-doubled-quote": """\
runs:
  using: composite
  steps:
    - name: 'Run the example''s script'
      shell: bash
      run: bash core/.github/example.sh
""",
    "name-read-as-a-boolean": """\
runs:
  using: composite
  steps:
    - name: Yes
      shell: bash
      run: bash core/.github/example.sh
""",
    "quoted-script-with-a-comment": """\
runs:
  using: composite
  steps:
    - name: Run
      shell: bash
      run: "bash core/.github/example.sh # then a; b && c || d"
""",
    "run-step-named-like-an-action-with-an-input-named-run": """\
runs:
  using: composite
  steps:
    - name: Run
      uses: example/action@v1
      with:
        run: one; two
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


def ci_scripts_test_globs() -> tuple[str, ...]:
    """Return the test files the ci-scripts check searches for a script's name.

    They are the globs [ci_scripts] test_globs in rules/registry.toml lists.
    """
    registry, violations = load_registry(ROOT)
    assert registry is not None, violations
    assert registry.ci_scripts is not None, "rules/registry.toml has no [ci_scripts]"
    return registry.ci_scripts.test_globs


def test_every_python_script_under_github_is_named_by_a_test():
    this_file = Path(__file__).resolve()
    # Read as the ci-scripts check reads them, leaving out a virtual
    # environment, and this file, which names no script.
    test_texts = [
        path.read_text(encoding="utf-8", errors="replace")
        for pattern in ci_scripts_test_globs()
        for path in ROOT.glob(pattern)
        if path.is_file() and ".venv" not in path.parts and path.resolve() != this_file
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
