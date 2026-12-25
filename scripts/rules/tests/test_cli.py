"""Tests for ``python -m scripts.rules``: what ci-scripts prints and returns."""

from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from unittest import mock

from policyengine_core.tools._rules.model import Violation
from scripts.rules.ci_scripts import Findings
from scripts.rules.cli import main
from tests.core.tools.rules.support import REGISTRY, Repo

MISSING_REGISTRY = (
    "  - [registry] schema: rules/registry.toml is missing. "
    "Fix: create rules/registry.toml."
)
CI_SCRIPTS_TABLE = """
[ci_scripts]
workflows = ".github/workflows/*.yml"
test_globs = ["tests/**/test_*.py"]
multiline_baseline = "rules/baselines/ci-multiline-run.txt"
untested_baseline = "rules/baselines/ci-untested-scripts.txt"
shellcheck_baseline = "rules/baselines/ci-shellcheck.txt"
"""


def run_cli(*argv: str) -> tuple[int, list[str]]:
    """Run the command line and return its exit status and printed lines."""
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        status = main(list(argv))
    return status, output.getvalue().splitlines()


class CiScriptsCommandTest(unittest.TestCase):
    def test_check_prints_notes_and_violations(self) -> None:
        violation = Violation(None, "ci-scripts", "untested script x.sh", "test it")
        with (
            Repo(render=False) as repo,
            mock.patch(
                "scripts.rules.ci_scripts.run_check",
                return_value=([violation], ["shellcheck is not installed"]),
            ) as run_check,
        ):
            self.assertEqual(
                run_cli("ci-scripts", "--root", str(repo.root)),
                (
                    1,
                    [
                        "note: shellcheck is not installed",
                        (
                            "  - [registry] ci-scripts: untested script x.sh. "
                            "Fix: test it."
                        ),
                        "rules: failed",
                    ],
                ),
            )
            run_check.assert_called_once_with(repo.root.resolve())

    def test_check_without_findings_passes(self) -> None:
        with (
            Repo(render=False) as repo,
            mock.patch("scripts.rules.ci_scripts.run_check", return_value=([], [])),
        ):
            self.assertEqual(
                run_cli("ci-scripts", "--root", str(repo.root)), (0, ["rules: passed"])
            )

    def test_write_baselines_needs_a_registry(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(
                run_cli("ci-scripts", "--root", root, "--write-baselines"),
                (1, [MISSING_REGISTRY, "rules: failed"]),
            )

    def test_write_baselines_needs_a_ci_scripts_table(self) -> None:
        with Repo(render=False) as repo:
            self.assertEqual(
                run_cli("ci-scripts", "--root", str(repo.root), "--write-baselines"),
                (1, ["  - no [ci_scripts] table", "rules: failed"]),
            )

    def test_write_baselines_reports_schema_problems_first(self) -> None:
        with Repo(render=False) as repo:
            repo.edit("rules/registry.toml", 'repo = "example"', "repo = 7")
            self.assertEqual(
                run_cli("ci-scripts", "--root", str(repo.root), "--write-baselines"),
                (
                    1,
                    [
                        (
                            "  - [registry] schema: registry.repo must be a non-empty "
                            "string. Fix: set repo."
                        ),
                        "rules: failed",
                    ],
                ),
            )

    def test_write_baselines_records_the_findings(self) -> None:
        findings = Findings(
            multiline={"wf.yml :: build :: Build"},
            untested={".github/scripts/b.sh", ".github/scripts/a.sh"},
            shellcheck=None,
        )
        with (
            Repo({"rules/registry.toml": REGISTRY + CI_SCRIPTS_TABLE}) as repo,
            mock.patch("scripts.rules.ci_scripts.find", return_value=findings) as find,
        ):
            self.assertEqual(
                run_cli("ci-scripts", "--root", str(repo.root), "--write-baselines"),
                (0, ["wrote ci_scripts baselines; update the rules' baseline counts"]),
            )
            find.assert_called_once()
            self.assertEqual(find.call_args.args[1], repo.root.resolve())
            header = "# Tolerated existing violations. This list may only shrink.\n"
            self.assertEqual(
                repo.read("rules/baselines/ci-multiline-run.txt"),
                header + "wf.yml :: build :: Build\n",
            )
            self.assertEqual(
                repo.read("rules/baselines/ci-untested-scripts.txt"),
                header + ".github/scripts/a.sh\n.github/scripts/b.sh\n",
            )
            self.assertFalse((repo.root / "rules/baselines/ci-shellcheck.txt").exists())


if __name__ == "__main__":
    unittest.main()
