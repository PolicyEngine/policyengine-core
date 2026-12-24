"""Tests for ``policyengine-core rules``: what each command prints and returns."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

import pytest

from policyengine_core.scripts import policyengine_command
from tests.core.tools.rules.support import Repo

if TYPE_CHECKING:
    from collections.abc import Callable

    RunCommand = Callable[..., tuple[int, list[str], list[str]]]


@pytest.fixture
def run_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> RunCommand:
    """Run ``policyengine-core`` with arguments, with no base branch in the environment.

    The result is the exit code, the lines printed and the lines written to
    standard error.
    """
    monkeypatch.delenv("GITHUB_BASE_REF", raising=False)

    def run(*arguments: str) -> tuple[int, list[str], list[str]]:
        monkeypatch.setattr("sys.argv", ["policyengine-core", *arguments])
        with pytest.raises(SystemExit) as stopped:
            policyengine_command.main()
        assert isinstance(stopped.value.code, int)
        printed = capsys.readouterr()
        return stopped.value.code, printed.out.splitlines(), printed.err.splitlines()

    return run


NO_BASE_NOTE = (
    "note: no base ref (set --base-ref or GITHUB_BASE_REF); baseline comparison skipped"
)


def test_guard_runs_on_another_repository(run_command: RunCommand) -> None:
    with Repo() as repo:
        with contextlib.chdir(repo.root / "pkg"):
            valid = run_command("rules", "guard")
        repo.edit("tests/unit/test_boundaries.py", "test_no_http", "test_renamed")
        invalid = run_command("rules", "guard", "--root", str(repo.root))
    assert valid == (0, [NO_BASE_NOTE, "rules: passed"], [])
    assert invalid == (
        1,
        [
            NO_BASE_NOTE,
            (
                "  - [ex.layers.services-no-http] enforcer: "
                "tests/unit/test_boundaries.py has no test "
                "'TestServices::test_no_http'. Fix: point enforcer.nodes at an "
                "existing test, or restore the test."
            ),
            (
                "  - [registry] hidden-rule: guard test "
                "tests/unit/test_boundaries.py::TestServices::test_renamed is not "
                "referenced by any rule. Fix: add it to a pytest rule's nodes, or to "
                "discovery.ignore_tests with a reason."
            ),
            "rules: failed",
        ],
        [],
    )
