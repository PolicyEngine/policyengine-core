"""Tests for the GitHub Actions subset reader.

They are pinned against both repos' real PR workflows. The functions at the end
check how the guard reads the steps of a repository's own actions.
"""

from __future__ import annotations

import unittest
from pathlib import Path

import pytest

from policyengine_core.tools._rules.workflows import JobBlock, RunBlock, parse_jobs
from tests.core.tools.rules.support import REGISTRY, WORKFLOW, Repo

FIXTURES = Path(__file__).parent / "fixtures"


class RealWorkflowTest(unittest.TestCase):
    def test_policyengine_api_pr_workflow(self) -> None:
        jobs, problems = parse_jobs(
            (FIXTURES / "policyengine_api_pr.yml").read_text(encoding="utf-8")
        )
        self.assertEqual(problems, [])
        self.assertIn("make test", jobs["test"].run_text)
        self.assertIn("ruff format --check", jobs["lint"].run_text)
        self.assertIn("run_quality_guards.py", jobs["quality-guards"].run_text)
        self.assertIn("unittest discover", jobs["quality-guards"].run_text)
        self.assertTrue(jobs["alembic-v1-check"].invokes("alembic-v1-check.yml"))
        self.assertEqual(jobs["typecheck-v2"].name, "Type-check API v2")

    def test_policyengine_sim_api_pr_workflow(self) -> None:
        jobs, problems = parse_jobs(
            (FIXTURES / "policyengine_sim_api_pr.yml").read_text(encoding="utf-8")
        )
        self.assertEqual(problems, [])
        self.assertIn(
            "projects/policyengine-simulation-entry", jobs["test"].matrix["project"]
        )
        self.assertIn(
            "libs/policyengine-stage12-persistence", jobs["test"].matrix["project"]
        )
        self.assertIn("uv run pytest tests/", jobs["test"].run_text)
        self.assertIn("ruff format --check", jobs["lint"].run_text)
        self.assertIn("run_quality_guards.py", jobs["quality-guards"].run_text)
        self.assertTrue(jobs["docker-build"].invokes("docker/build-push-action"))


class SubsetTest(unittest.TestCase):
    def test_block_scalar_stops_at_sibling_key(self) -> None:
        text = """
jobs:
  build:
    steps:
      - name: Build
        run: |
          make build
        env:
          FLAG: make test
"""
        jobs, _ = parse_jobs(text)
        self.assertFalse(jobs["build"].invokes("make test"))
        self.assertTrue(jobs["build"].invokes("make build"))

    def test_comments_are_ignored(self) -> None:
        text = (
            "jobs:\n  a:\n    steps:\n      # run: make test\n"
            "      - run: echo hi # make test\n"
        )
        jobs, _ = parse_jobs(text)
        self.assertFalse(jobs["a"].invokes("make test"))

    def test_quoted_hash_is_not_a_comment(self) -> None:
        jobs, _ = parse_jobs(
            'jobs:\n  a:\n    steps:\n      - run: "echo #1 && make test"\n'
        )
        self.assertTrue(jobs["a"].invokes("make test"))

    def test_inline_matrix_list(self) -> None:
        jobs, _ = parse_jobs(
            "jobs:\n  a:\n    strategy:\n      matrix:\n"
            '        python: ["3.12", "3.13"]\n'
        )
        self.assertEqual(jobs["a"].matrix["python"], ("3.12", "3.13"))

    def test_anchors_are_reported(self) -> None:
        _, problems = parse_jobs("jobs:\n  a: &base\n    steps: []\n")
        self.assertTrue(problems)


def matrix_job(matrix_lines: str) -> str:
    """Return a workflow whose one job, test, has the given matrix lines."""
    return (
        "jobs:\n  test:\n    strategy:\n      matrix:\n"
        "        os: [ubuntu-latest, macos-latest]\n"
        "        project:\n          - .\n          - packages/interface\n"
        + matrix_lines
        + "    steps:\n      - run: make test\n"
    )


class MatrixTest(unittest.TestCase):
    """include: and exclude: change which values the job runs with."""

    def matrix(self, matrix_lines: str) -> dict[str, tuple[str, ...]]:
        jobs, problems = parse_jobs(matrix_job(matrix_lines))
        self.assertEqual(problems, [])
        return jobs["test"].matrix

    def test_excluding_some_combinations_keeps_every_value(self) -> None:
        self.assertEqual(
            self.matrix(
                "        exclude:\n"
                "          - os: macos-latest\n"
                "            project: .\n"
            ),
            {
                "os": ("ubuntu-latest", "macos-latest"),
                "project": (".", "packages/interface"),
            },
        )

    def test_excluding_every_combination_of_a_value_drops_it(self) -> None:
        self.assertEqual(
            self.matrix("        exclude:\n          - project: .\n"),
            {
                "os": ("ubuntu-latest", "macos-latest"),
                "project": ("packages/interface",),
            },
        )

    def test_include_adds_its_values(self) -> None:
        self.assertEqual(
            self.matrix(
                "        include:\n"
                "          - project: extra\n"
                '            python: "3.14"\n'
                "          - os: windows-latest\n"
            ),
            {
                "os": ("ubuntu-latest", "macos-latest", "windows-latest"),
                "project": (".", "packages/interface", "extra"),
                "python": ("3.14",),
            },
        )

    def test_include_is_applied_after_exclude(self) -> None:
        self.assertEqual(
            self.matrix(
                "        exclude:\n          - project: .\n"
                "        include:\n          - os: ubuntu-latest\n"
                "            project: .\n"
            ),
            {
                "os": ("ubuntu-latest", "macos-latest"),
                "project": ("packages/interface", "."),
            },
        )

    def test_an_inline_include_or_exclude_is_reported(self) -> None:
        for key in ("include", "exclude"):
            with self.subTest(key=key):
                jobs, problems = parse_jobs(
                    matrix_job(f"        {key}: [{{project: .}}]\n")
                )

                self.assertEqual(
                    problems,
                    [
                        (
                            f"job 'test': a matrix {key} written inline is not "
                            "supported; write it as a block list"
                        )
                    ],
                )
                self.assertNotIn(key, jobs["test"].matrix)


SYNTHETIC_WORKFLOW = """
name: Synthetic
on: push
jobs:
  test:
    name: "Quoted name"
    strategy:
      matrix:
        project: [a, "b", 'c']
        python:
          - "3.11"
          - 3.12

          - '3.13'
        include:
          - project: x
    steps:
      - name: First
        run: >
          folded one
          folded two
      -   uses: actions/checkout@v4
      - run: echo a && echo b
      - "just a string"
      - name: Third
        run: |
          echo "a; b"

          echo ${{ x || y }}
      - name: Fourth
        uses: org/action@v1
        with:
          - name: not a step
  reusable:
    uses: org/repo/.github/workflows/x.yml@main
  other:
    steps:
    - name: Unindented list
      run: make test
    - run: |
        multi
        line
      name: Named after run
permissions: {}
"""


class JobParsingTest(unittest.TestCase):
    """Pins every field the reader extracts from a job, quirks included."""

    def setUp(self) -> None:
        self.jobs, self.problems = parse_jobs(SYNTHETIC_WORKFLOW)

    def test_jobs_end_at_the_next_top_level_key(self) -> None:
        self.assertEqual(self.problems, [])
        self.assertEqual(list(self.jobs), ["test", "reusable", "other"])

    def test_job_with_matrix_and_steps(self) -> None:
        self.assertEqual(
            self.jobs["test"],
            JobBlock(
                id="test",
                name="Quoted name",
                run_text=(
                    'folded one\nfolded two\necho a && echo b\necho "a; b"\n\n'
                    "echo ${{ x || y }}"
                ),
                uses="",
                step_names=("First", "Third", "Fourth", "not a step"),
                step_uses=("actions/checkout@v4", "org/action@v1"),
                # A blank line ends a block-style matrix list. The include
                # entry adds its project to the values.
                matrix={
                    "project": ("a", "b", "c", "x"),
                    "python": ("3.11", "3.12"),
                },
                run_blocks=(
                    RunBlock(
                        step="First",
                        code_lines=2,
                        chained=False,
                        text="folded one\nfolded two",
                    ),
                    RunBlock(
                        step="step 3",
                        code_lines=1,
                        chained=True,
                        text="echo a && echo b",
                    ),
                    RunBlock(
                        step="Third",
                        code_lines=2,
                        chained=False,
                        text='echo "a; b"\n\necho ${{ x || y }}',
                    ),
                ),
            ),
        )

    def test_reusable_workflow_job(self) -> None:
        self.assertEqual(
            self.jobs["reusable"],
            JobBlock(
                id="reusable",
                name="reusable",
                run_text="",
                uses="org/repo/.github/workflows/x.yml@main",
                step_names=(),
            ),
        )

    def test_steps_listed_at_the_key_indent(self) -> None:
        self.assertEqual(
            self.jobs["other"],
            JobBlock(
                id="other",
                name="other",
                run_text="make test\nmulti\nline",
                uses="",
                step_names=("Unindented list", "Named after run"),
                run_blocks=(
                    RunBlock(
                        step="Unindented list",
                        code_lines=1,
                        chained=False,
                        text="make test",
                    ),
                    RunBlock(
                        step="Named after run",
                        code_lines=2,
                        chained=False,
                        text="multi\nline",
                    ),
                ),
            ),
        )

    def test_flow_style_jobs_are_reported(self) -> None:
        self.assertEqual(
            parse_jobs("jobs: {a: 1}\n"),
            ({}, ["flow-style 'jobs:' mapping is not supported"]),
        )

    def test_workflow_without_jobs(self) -> None:
        self.assertEqual(parse_jobs("name: x\n"), ({}, []))

    def test_stray_job_level_line_is_reported(self) -> None:
        jobs, problems = parse_jobs(
            "jobs:\n  a:\n    steps: []\n  - stray\n  b:\n    name: B\n"
        )
        self.assertEqual(list(jobs), ["a", "b"])
        self.assertEqual(jobs["b"].name, "B")
        self.assertEqual(problems, ["unexpected line at job level: '- stray'"])


FORMAT_STEP = """      - name: Format
        run: |
          pip install ruff
          ruff format --check .
"""
ACTION = """
name: Lint
description: Check the formatting.
runs:
  using: composite
  steps:
    # The lint job's only step runs this action.
    - name: Format
      shell: bash
      run: |
        pip install ruff
        ruff format --check .
"""
FORMAT_NOT_RUN = (
    "[ex.quality.format] ci: job 'lint' in .github/workflows/pr.yml does not run "
    "'ruff format --check'. Fix: correct rule.ci.invocation, or make the job run it."
)


def workflow_using(action: str) -> str:
    """Return the example workflow with ``action`` in place of its Format step."""
    assert FORMAT_STEP in WORKFLOW
    return WORKFLOW.replace(FORMAT_STEP, f"      - uses: {action}\n")


def files_with_action(path: str, text: str = ACTION) -> dict[str, str]:
    """Return the files of a repository whose lint job runs its own action."""
    return {
        ".github/workflows/pr.yml": workflow_using("./.github/actions/lint"),
        path: text,
    }


@pytest.mark.parametrize("name", ["action.yaml", "action.yml"])
def test_a_local_actions_commands_count_as_the_jobs(name: str) -> None:
    with Repo(files_with_action(f".github/actions/lint/{name}")) as repo:
        assert repo.messages() == []


def test_a_command_the_action_lost_is_reported() -> None:
    action = ".github/actions/lint/action.yaml"
    with Repo(files_with_action(action)) as repo:
        repo.edit(action, "ruff format --check .", "ruff check .")
        assert repo.messages() == [FORMAT_NOT_RUN]


def test_an_action_inside_an_action_counts() -> None:
    outer = """
runs:
  using: composite
  steps:
    - uses: ./.github/actions/format
    - uses: ./.github/actions/lint
"""
    files = files_with_action(".github/actions/lint/action.yaml", outer)
    files[".github/actions/format/action.yml"] = ACTION
    with Repo(files) as repo:
        assert repo.messages() == []


def test_a_step_an_enforcer_names_may_be_an_actions() -> None:
    registry = REGISTRY.replace(
        'kind = "ruff"\nmode = "format"', 'kind = "workflow-job"\nstep = "Format"'
    ).replace("ruff format --check", "ruff check")
    action = ".github/actions/lint/action.yaml"
    files = files_with_action(action, ACTION.replace("format --check", "check"))
    with Repo({**files, "rules/registry.toml": registry}) as repo:
        assert repo.messages() == []
        repo.edit(action, "name: Format", "name: Other")
        assert repo.messages() == [
            (
                "[ex.quality.format] enforcer: job 'lint' has no step named like "
                "'Format'. Fix: fix enforcer.step."
            )
        ]


def test_a_check_that_only_an_action_runs_needs_a_rule() -> None:
    before, rule, after = REGISTRY.partition('[[rule]]\nid = "ex.quality.format"')
    _, next_rule, rest = after.partition("[[rule]]\n")
    registry = (before + next_rule + rest).replace(
        'job = "typecheck"\ninvocation = "mypy"',
        'job = "typecheck"\ninvocation = "mypy"\n[[rule.ci]]\n'
        'workflow = ".github/workflows/pr.yml"\njob = "lint"\ninvocation = "pip"',
    )
    assert rule
    files = files_with_action(".github/actions/lint/action.yaml")
    with Repo({**files, "rules/registry.toml": registry}) as repo:
        assert repo.messages() == [
            (
                "[registry] hidden-rule: CI runs 'ruff format' but no rule describes "
                "it. Fix: add a ruff format rule."
            )
        ]


def test_an_action_that_does_not_exist_is_reported_once() -> None:
    registry = REGISTRY.replace('job = "typecheck"', 'job = "lint"').replace(
        'invocation = "mypy"', 'invocation = "pip"'
    )
    workflow = workflow_using("./.github/actions/lint")
    with Repo(
        {"rules/registry.toml": registry, ".github/workflows/pr.yml": workflow}
    ) as repo:
        messages = repo.messages()
    assert [message for message in messages if "actions/lint" in message] == [
        (
            "[registry] ci: job 'lint' in .github/workflows/pr.yml uses "
            "./.github/actions/lint, which holds no action.yml or action.yaml. "
            "Fix: add the action file, or correct the step's uses."
        )
    ]


def test_an_action_missing_from_a_proofs_job_is_reported() -> None:
    proof = """[rule.proof]
bad_fixture = "docs/guide.md"
good_fixture = "docs/guide.md"
test = "tests/unit/test_boundaries.py::test_routes_have_no_sql"
workflow = ".github/workflows/proof.yml"
job = "proof"
invocation = "pytest tests/unit"

[[rule]]
id = "ex.quality.format"
"""
    registry = REGISTRY.replace('[[rule]]\nid = "ex.quality.format"\n', proof)
    workflow = """jobs:
  proof:
    steps:
      - uses: ./.github/actions/none
      - run: python -m pytest tests/unit
"""
    files = {"rules/registry.toml": registry, ".github/workflows/proof.yml": workflow}
    with Repo(files) as repo:
        (message,) = repo.messages()
    assert "job 'proof' in .github/workflows/proof.yml uses" in message


def test_an_action_that_is_only_a_dockerfile_has_no_steps() -> None:
    files = files_with_action(".github/actions/lint/Dockerfile", "FROM scratch\n")
    with Repo(files) as repo:
        assert repo.messages() == [FORMAT_NOT_RUN]


def test_an_action_the_reader_cannot_read_is_reported() -> None:
    action = ACTION.replace("name: Lint", "name: &name Lint\nalias: *name")
    with Repo(files_with_action(".github/actions/lint/action.yaml", action)) as repo:
        (message,) = repo.messages()
    assert message == (
        "[registry] ci: job 'lint' in .github/workflows/pr.yml uses "
        ".github/actions/lint/action.yaml, which can't be read: line 3: YAML "
        "anchors/aliases/merge keys are not supported. "
        "Fix: keep workflows and actions within the supported YAML subset."
    )


@pytest.mark.parametrize(
    "uses", ["PolicyEngine/actions/lint@v1", "./core/.github/actions/lint"]
)
def test_an_action_from_elsewhere_is_read_by_its_name_only(uses: str) -> None:
    files = {
        ".github/workflows/pr.yml": workflow_using(uses),
        ".github/actions/lint/action.yaml": ACTION,
    }
    with Repo(files) as repo:
        assert repo.messages() == [FORMAT_NOT_RUN]


if __name__ == "__main__":
    unittest.main()
