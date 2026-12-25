"""Tests that a rule's CI job really collects its test nodes and matrix project."""

from __future__ import annotations

import unittest

import pytest

from policyengine_core.tools._rules.model import (
    CiRef,
    Enforcer,
    Kind,
    Proof,
    Rule,
    Status,
    Tier,
)
from policyengine_core.tools._rules.resolve import resolve_ci, resolve_proof_ci
from tests.core.tools.rules.support import REGISTRY, Repo

PR_WORKFLOW = ".github/workflows/pr.yml"
WORKFLOW = """
jobs:
  test:
    strategy:
      matrix:
        project: [projects/alpha, projects/beta]
    steps:
      - run: make test
  unit:
    steps:
      - run: python -m unittest discover -s tools/tests -t .
  unit-pattern:
    steps:
      - run: python -m unittest discover -s tools/tests -p 'test_release_*.py'
  unit-default:
    steps:
      - run: python -m unittest discover
  other:
    steps:
      - run: tox -e py
  narrowed:
    strategy:
      matrix:
        os: [ubuntu-latest, macos-latest]
        project: [projects/alpha, projects/beta]
        exclude:
          - os: macos-latest
            project: projects/alpha
          - project: projects/beta
    steps:
      - run: make test
"""
MAKEFILE = (
    "test:\n"
    "\tpython -m pytest tests/unit tests/contract/test_a.py --disable-pytest-warnings\n"
)
MAKE_TEST = "'make test' (collects ['tests/unit', 'tests/contract/test_a.py'])"
UNITTEST = "'unittest discover -s tools/tests' (collects test*.py in ['tools/tests'])"


def make_rule(
    fields: dict[str, object],
    ci: tuple[CiRef, ...] = (),
    proof: dict[str, object] | None = None,
    kind: Kind = Kind.PYTEST,
) -> Rule:
    return Rule(
        id="ex.r",
        category="checks",
        statement="A statement.",
        rationale="docs/guide.md",
        scope=("pkg/*.py",),
        tier=Tier.MECHANICAL,
        status=Status.ENFORCED,
        autofix=False,
        enforcer=Enforcer(kind, fields),
        ci=ci,
        proof=Proof(proof) if proof is not None else None,
    )


def not_collected(check: str, path: str, command: str) -> str:
    return (
        f"[ex.r] {check}: {path} is not collected by {command}. "
        "Fix: add it to what the job runs, or move the test."
    )


def not_in_matrix(check: str, project: str) -> str:
    return (
        f"[ex.r] {check}: project {project} is not in the matrix of job 'test'. "
        "Fix: add the project to the job matrix."
    )


class TestCoverageTest(unittest.TestCase):
    def setUp(self) -> None:
        self.repo = Repo({PR_WORKFLOW: WORKFLOW, "Makefile": MAKEFILE}, render=False)
        self.addCleanup(self.repo.__exit__)

    def ci_messages(self, rule: Rule) -> list[str]:
        return [str(violation) for violation in resolve_ci(rule, self.repo.root)]

    def proof_messages(self, rule: Rule) -> list[str]:
        return [str(violation) for violation in resolve_proof_ci(rule, self.repo.root)]

    def test_make_target_must_collect_every_node(self) -> None:
        rule = make_rule(
            {
                "nodes": [
                    "tests/unit/test_a.py::t",
                    "tests/other/test_b.py::t",
                    "tests/contract/test_a.py",
                    "tests/unitx/test_c.py",
                ]
            },
            (CiRef(PR_WORKFLOW, "test", "make test"),),
        )
        self.assertEqual(
            self.ci_messages(rule),
            [
                not_collected("ci", "tests/other/test_b.py", MAKE_TEST),
                not_collected("ci", "tests/unitx/test_c.py", MAKE_TEST),
            ],
        )

    def test_project_must_be_in_the_job_matrix(self) -> None:
        missing = make_rule(
            {"project": "projects/gamma", "nodes": ["tests/test_g.py::t"]},
            (CiRef(PR_WORKFLOW, "test", "make test"),),
        )
        self.assertEqual(
            self.ci_messages(missing),
            [
                not_collected("ci", "projects/gamma/tests/test_g.py", MAKE_TEST),
                not_in_matrix("ci", "projects/gamma"),
            ],
        )
        listed = make_rule(
            {"project": "projects/alpha", "nodes": ["tests/test_g.py::t"]},
            (CiRef(PR_WORKFLOW, "test", "make test"),),
        )
        self.assertEqual(
            self.ci_messages(listed),
            [not_collected("ci", "projects/alpha/tests/test_g.py", MAKE_TEST)],
        )

    def test_the_matrix_is_read_after_its_exclusions(self) -> None:
        # projects/alpha still runs on one system; projects/beta runs nowhere.
        def messages(project: str) -> list[str]:
            rule = make_rule(
                {"project": project, "nodes": ["tests/test_g.py::t"]},
                (CiRef(PR_WORKFLOW, "narrowed", "make test"),),
            )
            return [
                message for message in self.ci_messages(rule) if "matrix" in message
            ]

        self.assertEqual(messages("projects/alpha"), [])
        self.assertEqual(
            messages("projects/beta"),
            [
                not_in_matrix("ci", "projects/beta").replace(
                    "job 'test'", "job 'narrowed'"
                )
            ],
        )

    def test_unittest_start_directory_must_hold_every_node(self) -> None:
        rule = make_rule(
            {
                "nodes": [
                    "tools/tests/test_a.py::T::t",
                    "tools/testsx/test_b.py",
                    "other/test_c.py",
                ]
            },
            (CiRef(PR_WORKFLOW, "unit", "unittest discover -s tools/tests"),),
        )
        self.assertEqual(
            self.ci_messages(rule),
            [
                not_collected("ci", "tools/testsx/test_b.py", UNITTEST),
                not_collected("ci", "other/test_c.py", UNITTEST),
            ],
        )

    def test_unittest_pattern_must_match_every_file(self) -> None:
        # The invocation may leave out the pattern that the job's command has.
        for invocation in (
            "unittest discover -s tools/tests -p 'test_release_*.py'",
            "unittest discover -s tools/tests",
        ):
            rule = make_rule(
                {"nodes": ["tools/tests/test_release_a.py", "tools/tests/test_b.py"]},
                (CiRef(PR_WORKFLOW, "unit-pattern", invocation),),
            )
            command = f"'{invocation}' (collects test_release_*.py in ['tools/tests'])"
            self.assertEqual(
                self.ci_messages(rule),
                [not_collected("ci", "tools/tests/test_b.py", command)],
            )

    def test_unittest_collects_only_test_files_without_a_pattern(self) -> None:
        rule = make_rule(
            {"nodes": ["tools/tests/checks.py"]},
            (CiRef(PR_WORKFLOW, "unit", "unittest discover -s tools/tests"),),
        )
        self.assertEqual(
            self.ci_messages(rule),
            [not_collected("ci", "tools/tests/checks.py", UNITTEST)],
        )

    def test_other_commands_are_trusted(self) -> None:
        default_discovery = make_rule(
            {"nodes": ["other/test_c.py"]},
            (CiRef(PR_WORKFLOW, "unit-default", "unittest discover"),),
        )
        other_command = make_rule(
            {"project": "projects/gamma", "nodes": ["other/test_c.py"]},
            (CiRef(PR_WORKFLOW, "other", "tox"),),
        )
        self.assertEqual(self.ci_messages(default_discovery), [])
        self.assertEqual(self.ci_messages(other_command), [])

    def test_named_proof_job_must_collect_the_proof(self) -> None:
        rule = make_rule(
            {"paths": ["pkg"]},
            proof={
                "test": "elsewhere/test_p.py::t",
                "project": "projects/gamma/",
                "workflow": PR_WORKFLOW,
                "job": "test",
                "invocation": "make test",
            },
            kind=Kind.MYPY,
        )
        self.assertEqual(
            self.proof_messages(rule),
            [
                not_collected("proof", "projects/gamma/elsewhere/test_p.py", MAKE_TEST),
                not_in_matrix("proof", "projects/gamma/"),
            ],
        )

    def test_pytest_proof_runs_in_each_ci_job(self) -> None:
        rule = make_rule(
            {"nodes": ["tests/unit/test_a.py::t"]},
            (
                CiRef(PR_WORKFLOW, "unit", "unittest discover -s tools/tests"),
                CiRef(PR_WORKFLOW, "other", "tox"),
            ),
            proof={"test": "tests/unit/test_p.py::t"},
        )
        self.assertEqual(
            self.ci_messages(rule),
            [not_collected("ci", "tests/unit/test_a.py", UNITTEST)],
        )
        self.assertEqual(
            self.proof_messages(rule),
            [not_collected("proof", "tests/unit/test_p.py", UNITTEST)],
        )


BOUNDARIES = "tests/unit/test_boundaries.py"
FIRST_NODE = f'"{BOUNDARIES}::test_routes_have_no_sql"'
SECOND_NODE = f'"{BOUNDARIES}::TestServices::test_no_http"'
WHOLE_FILE = REGISTRY.replace(FIRST_NODE, f'"{BOUNDARIES}"')


def messages_for(registry: str, boundaries: str | None = None) -> list[str]:
    """Return what the guard reports for a registry and its boundary tests."""
    files = {"rules/registry.toml": registry}
    if boundaries is not None:
        files[BOUNDARIES] = boundaries
    with Repo(files) as repo:
        return repo.messages()


def test_a_node_may_name_a_whole_file() -> None:
    only_whole_files = WHOLE_FILE.replace(SECOND_NODE, f'"{BOUNDARIES}"')
    assert messages_for(only_whole_files) == []


@pytest.mark.parametrize(
    "tests",
    [
        (
            "import unittest\n\nclass Boundaries(unittest.TestCase):\n"
            "    def test_no_http(self): pass\n"
        ),
        (
            "from unittest import IsolatedAsyncioTestCase\n\n"
            "class Boundaries(IsolatedAsyncioTestCase):\n"
            "    async def test_no_http(self): pass\n"
        ),
    ],
)
def test_unittest_classes_hold_tests_whatever_their_name(tests: str) -> None:
    registry = WHOLE_FILE.replace(
        SECOND_NODE, f'"{BOUNDARIES}::Boundaries::test_no_http"'
    )
    assert messages_for(registry, tests) == []


def test_tests_in_blocks_and_nested_classes_are_found() -> None:
    tests = """
import sys

if sys.platform != "win32":
    def test_routes_have_no_sql(): pass
else:
    try:
        def test_on_windows(): pass
    finally:
        pass


class TestServices:
    class TestClients:
        def test_no_http(self): pass
"""
    nested = REGISTRY.replace("TestServices::", "TestServices::TestClients::")
    messages = messages_for(nested, tests)
    assert len(messages) == 1
    assert f"guard test {BOUNDARIES}::test_on_windows is not" in messages[0]


def test_a_test_file_that_does_not_parse_is_reported() -> None:
    problem = f"{BOUNDARIES} is not valid Python"
    fix = "Fix: point enforcer.nodes at an existing test, or restore the test."
    assert messages_for(REGISTRY, "def test_routes_have_no_sql(:\n") == [
        f"[ex.layers.no-sql-in-routes] enforcer: {problem}. {fix}",
        f"[ex.layers.services-no-http] enforcer: {problem}. {fix}",
        (
            f"[registry] hidden-rule: guard test file {problem}, so its tests can't "
            "be read. Fix: correct its syntax."
        ),
    ]


def test_a_test_file_may_start_with_a_byte_order_mark() -> None:
    tests = "\ufeffdef test_routes_have_no_sql(): pass\n\n"
    tests += "class TestServices:\n    def test_no_http(self): pass\n"
    assert messages_for(REGISTRY, tests) == []


def test_a_whole_file_without_a_test_is_reported() -> None:
    registry = WHOLE_FILE.replace(SECOND_NODE, f'"{BOUNDARIES}"')
    fix = "Fix: point enforcer.nodes at an existing test, or restore the test."
    assert messages_for(registry, "def helper():\n    pass\n") == [
        f"[ex.layers.no-sql-in-routes] enforcer: {BOUNDARIES} has no test. {fix}",
        f"[ex.layers.services-no-http] enforcer: {BOUNDARIES} has no test. {fix}",
    ]


@pytest.mark.parametrize(
    ("node", "problem"),
    [
        ("tests/unit/test_none.py", "test file tests/unit/test_none.py does not exist"),
        (f"{BOUNDARIES}::", f"'{BOUNDARIES}::' names no test after '::'"),
        ("tests/unit/cases.yaml", "tests/unit/cases.yaml is not a Python file"),
    ],
)
def test_a_node_that_names_no_test_file_is_reported(node: str, problem: str) -> None:
    messages = messages_for(REGISTRY.replace(FIRST_NODE, f'{FIRST_NODE}, "{node}"'))
    assert messages == [
        (
            f"[ex.layers.no-sql-in-routes] enforcer: {problem}. Fix: point "
            "enforcer.nodes at an existing test, or restore the test."
        )
    ]


def test_an_ignored_test_may_be_a_whole_file() -> None:
    ignore = f'ignore_tests = [{{ node = "{BOUNDARIES}", reason = "Checks nothing." }}]'
    globs = 'guard_test_globs = ["tests/**/test_*boundar*.py"]'
    registry = REGISTRY.replace(globs, f"{globs}\n{ignore}")
    tests = "def test_routes_have_no_sql(): pass\n\ndef test_new(): pass\n\n"
    tests += "class TestServices:\n    def test_no_http(self): pass\n"
    assert messages_for(registry, tests) == []
    assert messages_for(registry.replace(f'"{BOUNDARIES}", r', '"tests/a.py", r')) == [
        (
            "[registry] hidden-rule: discovery.ignore_tests: test file tests/a.py does "
            "not exist. Fix: name a test or a file that holds one, or remove the entry."
        )
    ]


@pytest.mark.parametrize(
    "entry",
    [
        f'ignore_tests = [{{ node = "{BOUNDARIES}::", reason = "Checks nothing." }}]',
        f'extra_guard_tests = ["{BOUNDARIES}::"]',
    ],
)
def test_a_discovery_entry_without_the_tests_name_is_reported(entry: str) -> None:
    globs = 'guard_test_globs = ["tests/**/test_*boundar*.py"]'
    registry = REGISTRY.replace(globs, f"{globs}\n{entry}")
    tests = "def test_routes_have_no_sql(): pass\n\ndef test_new(): pass\n\n"
    tests += "class TestServices:\n    def test_no_http(self): pass\n"
    messages = messages_for(registry, tests)
    assert [f"'{BOUNDARIES}::' names no test after '::'" in m for m in messages] == [
        True,
        False,
    ]
    assert f"guard test {BOUNDARIES}::test_new is not" in messages[1]


def test_a_proof_names_one_test() -> None:
    proof = f"""[rule.proof]
bad_fixture = "docs/guide.md"
good_fixture = "docs/guide.md"
test = "{BOUNDARIES}"

[[rule]]
id = "ex.layers.services-no-http"
"""
    registry = REGISTRY.replace('[[rule]]\nid = "ex.layers.services-no-http"\n', proof)
    assert messages_for(registry) == [
        (
            f"[ex.layers.no-sql-in-routes] proof: proof.test {BOUNDARIES} names a "
            "whole file. Fix: point proof.test at the test that runs the fixtures."
        )
    ]


if __name__ == "__main__":
    unittest.main()
