"""Tests for the check of Ruff's baselined rule families."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import textwrap
import tomllib
import unittest
from collections import Counter
from pathlib import Path

from scripts import ruff_baselines
from scripts.ruff_baselines import Family, RuffTables

# Trimmed copies of Ruff 0.16.10's `ruff rule --all --output-format json` (only
# the fields the check reads) and `ruff linter --output-format json`.
RULES = [
    {"code": "EM101", "linter": "flake8-errmsg"},
    {"code": "EM102", "linter": "flake8-errmsg"},
    {"code": "E501", "linter": "pycodestyle"},
    {"code": "W291", "linter": "pycodestyle"},
    {"code": "PLR0913", "linter": "Pylint"},
    {"code": "C901", "linter": "mccabe"},
    {"code": "C408", "linter": "flake8-comprehensions"},
    {"code": "COM812", "linter": "flake8-commas"},
    {"code": "ISC001", "linter": "flake8-implicit-str-concat"},
    {"code": "D203", "linter": "pydocstyle"},
    {"code": "T201", "linter": "flake8-print"},
    # Ruff 0.16.10 lists one removed rule with no code and no linter.
    {"code": None, "linter": None},
]
LINTERS = [
    {"prefix": "EM", "name": "flake8-errmsg"},
    {
        "prefix": "",
        "name": "pycodestyle",
        "categories": [
            {"prefix": "E", "name": "Error"},
            {"prefix": "W", "name": "Warning"},
        ],
    },
    {
        "prefix": "PL",
        "name": "Pylint",
        "categories": [
            {"prefix": "C", "name": "Convention"},
            {"prefix": "E", "name": "Error"},
            {"prefix": "R", "name": "Refactor"},
            {"prefix": "W", "name": "Warning"},
        ],
    },
    {"prefix": "C90", "name": "mccabe"},
    {"prefix": "C4", "name": "flake8-comprehensions"},
    {"prefix": "COM", "name": "flake8-commas"},
    {"prefix": "ISC", "name": "flake8-implicit-str-concat"},
    {"prefix": "D", "name": "pydocstyle"},
    {"prefix": "T20", "name": "flake8-print"},
]
TABLES = RuffTables(RULES, LINTERS)

ERRMSG = Family(
    rule_id="fixture.quality.ruff-baseline-flake8-errmsg",
    prefix="EM",
    baseline=Path("rules/baselines/ruff/EM.txt"),
    count=1,
)
PRINT = Family(
    rule_id="fixture.quality.ruff-baseline-flake8-print",
    prefix="T20",
    baseline=Path("rules/baselines/ruff/T20.txt"),
    count=1,
)
RUFF_SPECIFIC = Family(
    rule_id="fixture.quality.ruff-baseline-ruff-specific-rules",
    prefix="RUF",
    baseline=Path("rules/baselines/ruff/RUF.txt"),
    count=1,
)


def baseline_rule(family: Family) -> str:
    """Return a registry rule that keeps ``family``'s findings in its baseline."""
    return textwrap.dedent(
        f"""
        [[rule]]
        id = "{family.rule_id}"
        status = "ratcheted"
        [rule.enforcer]
        kind = "quality-guard"
        name = "ruff-baselines"
        [rule.baseline]
        file = "{family.baseline.as_posix()}"
        count = {family.count}
        """,
    )


def write_file(root: Path, relative_path: str, text: str) -> None:
    """Write ``text`` to ``relative_path`` under ``root``, making its directories."""
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def pyproject(ruff_version: str, ignores: list[str]) -> str:
    """Return a pyproject.toml that pins Ruff and selects every rule."""
    ignore_list = ", ".join(f'"{code}"' for code in ignores)
    return textwrap.dedent(
        f"""
        [project]
        name = "fixture"
        version = "0"

        [project.optional-dependencies]
        dev = ["ruff=={ruff_version}"]

        [tool.ruff.lint]
        select = ["ALL"]
        ignore = [{ignore_list}]
        """,
    )


def installed_ruff() -> str:
    """Return the path of the Ruff on PATH, failing the test when there is none."""
    ruff = shutil.which("ruff")
    if ruff is None:
        message = "Ruff is not on PATH; install the version pyproject.toml pins"
        raise AssertionError(message)
    return ruff


def ruff_version(ruff: str) -> str:
    """Return the version of the Ruff at ``ruff``, such as 0.16.10."""
    output = subprocess.run(
        [ruff, "--version"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return output.split()[1]


class TestFamilies(unittest.TestCase):
    """A rule code maps to the Ruff linter it belongs to."""

    def test_code_maps_to_its_ruff_linter_prefix(self) -> None:
        """Codes map by Ruff's tables, not by their leading letters."""
        expected = {
            "EM101": "EM",
            "E501": "E",
            "W291": "W",
            "PLR0913": "PL",
            "C901": "C90",
            "C408": "C4",
        }
        families = {code: TABLES.family_of(code) for code in expected}
        self.assertEqual(families, expected)

    def test_rule_without_a_code_is_not_a_rule(self) -> None:
        """Ruff's rule with no code doesn't make 'None' a rule code."""
        self.assertFalse(TABLES.is_rule("None"))

    def test_baseline_rule_id_names_its_family(self) -> None:
        """A rule whose id doesn't name its family fails.

        The registry guard compares counts by rule id, so a renamed rule would
        start again with any count.
        """
        renamed = Family(
            rule_id="fixture.quality.ruff-baseline-renamed",
            prefix="EM",
            baseline=Path("rules/baselines/ruff/EM.txt"),
            count=1,
        )
        other_prefix = Family(
            rule_id="other.quality.ruff-baseline-flake8-errmsg",
            prefix="EM",
            baseline=Path("rules/baselines/ruff/EM.txt"),
            count=1,
        )

        self.assertEqual(
            ruff_baselines.family_problems([ERRMSG], TABLES, "fixture"), []
        )
        problems = ruff_baselines.family_problems(
            [renamed, other_prefix],
            TABLES,
            "fixture",
        )
        self.assertEqual(len(problems), 2, problems)

    def test_baseline_file_no_rule_names_fails(self) -> None:
        """A file left in the baseline folder after its rule went is reported."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        write_file(root, "rules/baselines/ruff/EM.txt", "pkg/errors.py: EM101\n")
        write_file(root, "rules/baselines/ruff/I.txt", "# No findings left.\n")

        problems = ruff_baselines.stray_baseline_problems(root, [ERRMSG])

        self.assertEqual(len(problems), 1)
        self.assertIn("rules/baselines/ruff/I.txt", problems[0])


class TestCompare(unittest.TestCase):
    """Found findings must match a family's listed findings exactly."""

    def test_unlisted_finding_fails(self) -> None:
        """A finding the baseline doesn't list is reported."""
        problems = ruff_baselines.compare(
            ERRMSG,
            listed=Counter({"pkg/a.py: EM101": 1}),
            found=Counter({"pkg/a.py: EM101": 1, "pkg/b.py: EM102": 1}),
        )
        self.assertEqual(len(problems), 1)
        self.assertIn("pkg/b.py: EM102", problems[0])
        self.assertIn("not listed", problems[0])

    def test_listed_finding_that_is_gone_fails(self) -> None:
        """A listed finding that Ruff no longer reports is reported."""
        problems = ruff_baselines.compare(
            ERRMSG,
            listed=Counter({"pkg/a.py: EM101": 2}),
            found=Counter({"pkg/a.py: EM101": 1}),
        )
        self.assertEqual(len(problems), 1)
        self.assertIn("pkg/a.py: EM101", problems[0])
        self.assertIn("no longer found", problems[0])

    def test_matching_findings_pass(self) -> None:
        """Identical listed and found findings report nothing."""
        findings = Counter({"pkg/a.py: EM101": 2, "pkg/b.py: EM102": 1})
        problems = ruff_baselines.compare(ERRMSG, listed=findings, found=findings)
        self.assertEqual(problems, [])

    def test_empty_baseline_fails(self) -> None:
        """A family with nothing left to list must be removed, not kept empty."""
        problems = ruff_baselines.compare(ERRMSG, listed=Counter(), found=Counter())
        self.assertEqual(len(problems), 1)
        self.assertIn("rules/baselines/ruff/EM.txt", problems[0])
        self.assertIn("remove", problems[0])


class TestIgnoreList(unittest.TestCase):
    """A whole family is ignored exactly when it has a baseline rule."""

    def test_ignored_family_without_baseline_rule_fails(self) -> None:
        """Ignoring a family with no baseline rule would leave it unchecked."""
        problems = ruff_baselines.ignore_problems(
            ["COM812", "EM", "D"],
            baselined_prefixes=["EM"],
            tables=TABLES,
        )
        self.assertEqual(len(problems), 1)
        self.assertIn("'D'", problems[0])

    def test_baselined_family_not_ignored_fails(self) -> None:
        """A baselined family must be in the ignore list, or ruff check fails."""
        problems = ruff_baselines.ignore_problems(
            ["COM812"],
            baselined_prefixes=["EM"],
            tables=TABLES,
        )
        self.assertEqual(len(problems), 1)
        self.assertIn("'EM'", problems[0])

    def test_single_rule_ignores_are_allowed(self) -> None:
        """Single rules may be ignored without a baseline, and stay ignored."""
        ignores = ["COM812", "ISC001", "D203", "EM"]
        problems = ruff_baselines.ignore_problems(
            ignores,
            baselined_prefixes=["EM"],
            tables=TABLES,
        )
        self.assertEqual(problems, [])
        self.assertEqual(
            ruff_baselines.single_rule_ignores(ignores, TABLES),
            ["COM812", "ISC001", "D203"],
        )

    def test_lint_ignore_lists_are_read(self) -> None:
        """The check reads [tool.ruff.lint] ignore and extend-ignore only.

        settings_problems reports the top-level lists, which Ruff drops when
        [tool.ruff.lint] sets the same key.
        """
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        write_file(
            root,
            "pyproject.toml",
            textwrap.dedent(
                """
                [tool.ruff]
                ignore = ["T20"]

                [tool.ruff.lint]
                select = ["ALL"]
                ignore = ["COM812"]
                extend-ignore = ["PLR"]
                """,
            ),
        )

        self.assertEqual(ruff_baselines.ignore_entries(root), ["COM812", "PLR"])

    def test_ignore_settings_outside_the_lint_lists_fail(self) -> None:
        """Ignores the check doesn't read, or the registry doesn't check, fail.

        Ruff also applies the deprecated top-level lists (unless [tool.ruff.lint]
        sets the same key) and extend-per-file-ignores, which could switch off
        an enforced family for every file.
        """
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        write_file(
            root,
            "pyproject.toml",
            textwrap.dedent(
                """
                [tool.ruff]
                ignore = ["T20"]

                [tool.ruff.extend-per-file-ignores]
                "**" = ["C90"]

                [tool.ruff.lint]
                select = ["ALL"]
                ignore = ["COM812"]

                [tool.ruff.lint.extend-per-file-ignores]
                "**" = ["EM"]
                """,
            ),
        )

        problems = ruff_baselines.settings_problems(root)

        self.assertEqual(len(problems), 3, problems)
        self.assertTrue(any("[tool.ruff] ignore" in problem for problem in problems))

    def test_ignore_entry_covering_several_rules_fails(self) -> None:
        """A partial prefix such as PLR would hide many rules with no baseline."""
        problems = ruff_baselines.ignore_problems(
            ["COM812", "PLR", "EM"],
            baselined_prefixes=["EM"],
            tables=TABLES,
        )
        self.assertEqual(len(problems), 1)
        self.assertIn("'PLR'", problems[0])


class TestRuffVersion(unittest.TestCase):
    """The Ruff that runs and the Ruff CI names are the version pyproject.toml pins."""

    def setUp(self) -> None:
        """Make a repository that pins Ruff 0.16.10 and runs it in CI."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        write_file(self.root, "pyproject.toml", pyproject("0.16.10", ["EM"]))

    def test_other_running_ruff_version_fails(self) -> None:
        """Counting with another Ruff release would record other findings."""
        write_file(
            self.root,
            ".github/workflows/pr.yaml",
            "steps:\n  - run: uvx ruff@0.16.10 check .\n",
        )
        problems = ruff_baselines.version_problems(self.root, "0.17.7")
        self.assertEqual(len(problems), 1)
        self.assertIn("0.17.7", problems[0])
        self.assertIn("0.16.10", problems[0])

    def test_other_workflow_ruff_version_fails(self) -> None:
        """A workflow step that names another Ruff release is reported."""
        write_file(
            self.root,
            ".github/workflows/pr.yaml",
            "steps:\n"
            "  - run: uvx ruff@0.16.10 format --check .\n"
            "  - run: uvx ruff@0.16.8 check .\n",
        )
        problems = ruff_baselines.version_problems(self.root, "0.16.10")
        self.assertEqual(len(problems), 1)
        self.assertIn("0.16.8", problems[0])
        self.assertIn(".github/workflows/pr.yaml", problems[0])


class TestWrite(unittest.TestCase):
    """--write rewrites the baselines of existing families only."""

    def setUp(self) -> None:
        """Make a repository whose EM family lists one finding that is gone."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        listed_errmsg = Family(
            rule_id=ERRMSG.rule_id,
            prefix="EM",
            baseline=ERRMSG.baseline,
            count=2,
        )
        write_file(self.root, "rules/registry.toml", baseline_rule(listed_errmsg))
        write_file(
            self.root,
            "rules/baselines/ruff/EM.txt",
            "# old header\npkg/a.py: EM101\npkg/gone.py: EM102\n",
        )
        self.families = [listed_errmsg]

    def registry_baselines(self) -> dict[str, int]:
        """Return each registry baseline file with its recorded count."""
        registry = tomllib.loads(
            (self.root / "rules/registry.toml").read_text(encoding="utf-8"),
        )
        return {
            rule["baseline"]["file"]: rule["baseline"]["count"]
            for rule in registry["rule"]
            if "baseline" in rule
        }

    def test_write_rewrites_baseline_and_registry_count(self) -> None:
        """The file lists exactly the current findings, and the count follows."""
        ruff_baselines.write_baseline_files(
            self.root,
            self.families,
            {"EM": Counter({"pkg/a.py: EM101": 1})},
            "0.16.10",
            TABLES,
        )
        text = (self.root / "rules/baselines/ruff/EM.txt").read_text(encoding="utf-8")
        entries = [
            entry for entry in text.splitlines() if entry and not entry.startswith("#")
        ]
        self.assertEqual(entries, ["pkg/a.py: EM101"])
        self.assertIn("0.16.10", text)
        self.assertEqual(
            self.registry_baselines(),
            {"rules/baselines/ruff/EM.txt": 1},
        )

    def test_write_never_creates_a_family(self) -> None:
        """Findings of a family with no rule don't create a baseline for it."""
        ruff_baselines.write_baseline_files(
            self.root,
            self.families,
            {
                "EM": Counter({"pkg/a.py: EM101": 1}),
                "T20": Counter({"pkg/a.py: T201": 1}),
            },
            "0.16.10",
            TABLES,
        )
        self.assertFalse((self.root / "rules/baselines/ruff/T20.txt").exists())
        self.assertEqual(
            self.registry_baselines(),
            {"rules/baselines/ruff/EM.txt": 1},
        )

    def test_write_changes_no_file_when_a_count_cannot_be_set(self) -> None:
        """Every registry count is set before any baseline file is written."""
        unregistered = Family(
            rule_id="fixture.quality.ruff-baseline-flake8-print",
            prefix="T20",
            baseline=Path("rules/baselines/ruff/T20.txt"),
            count=0,
        )
        before = (self.root / "rules/baselines/ruff/EM.txt").read_text(encoding="utf-8")

        with self.assertRaises(ValueError):
            ruff_baselines.write_baseline_files(
                self.root,
                [*self.families, unregistered],
                {"EM": Counter({"pkg/a.py: EM101": 1}), "T20": Counter()},
                "0.16.10",
                TABLES,
            )

        after = (self.root / "rules/baselines/ruff/EM.txt").read_text(encoding="utf-8")
        self.assertEqual(after, before)
        self.assertFalse((self.root / "rules/baselines/ruff/T20.txt").exists())


class TestWriteRefusals(unittest.TestCase):
    """--write, with the real Ruff, refuses to run on a setup the check rejects."""

    def setUp(self) -> None:
        """Make a repository whose EM baseline matches its one finding."""
        self.ruff = installed_ruff()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.baseline_text = "pkg/errors.py: EM101\n"
        write_file(self.root, "rules/baselines/ruff/EM.txt", self.baseline_text)
        write_file(self.root, "pkg/__init__.py", '"""Fixture package."""\n')
        write_file(
            self.root,
            "pkg/errors.py",
            textwrap.dedent(
                '''\
                """Raise errors for the fixture."""


                def fail() -> None:
                    """Raise an error with a literal message."""
                    raise ValueError("failed")
                ''',
            ),
        )
        self.ignores = ["COM812", "ISC001", "D203", "D213", "CPY001", "EM"]

    def assert_refused(self) -> None:
        """Check --write reported problems and left the baseline as it was."""
        problems, notes = ruff_baselines.write_baselines(self.root, self.ruff)

        self.assertTrue(problems)
        self.assertEqual(notes, [])
        self.assertEqual(
            (self.root / "rules/baselines/ruff/EM.txt").read_text(encoding="utf-8"),
            self.baseline_text,
        )

    def test_write_refuses_another_ruff_release(self) -> None:
        """--write counts nothing with a Ruff other than the pinned one."""
        write_file(self.root, "pyproject.toml", pyproject("0.0.1", self.ignores))
        write_file(self.root, "rules/registry.toml", baseline_rule(ERRMSG))

        self.assert_refused()

    def test_write_refuses_a_misnamed_baseline_rule(self) -> None:
        """--write rewrites nothing for a rule whose id doesn't name its family."""
        renamed = Family(
            rule_id="fixture.quality.ruff-baseline-renamed",
            prefix="EM",
            baseline=ERRMSG.baseline,
            count=1,
        )
        write_file(
            self.root,
            "pyproject.toml",
            pyproject(ruff_version(self.ruff), self.ignores),
        )
        write_file(self.root, "rules/registry.toml", baseline_rule(renamed))

        self.assert_refused()


class TestRunRuff(unittest.TestCase):
    """The whole check, with the real Ruff, on a small repository."""

    def test_fixture_tree_findings_match_its_baselines(self) -> None:
        """A repository matching its baselines passes; a new finding fails it."""
        ruff = installed_ruff()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        ignores = ["COM812", "ISC001", "D203", "D213", "CPY001", "EM", "T20"]
        write_file(root, "pyproject.toml", pyproject(ruff_version(ruff), ignores))
        write_file(
            root,
            "rules/registry.toml",
            baseline_rule(ERRMSG) + baseline_rule(PRINT),
        )
        write_file(root, "rules/baselines/ruff/EM.txt", "pkg/errors.py: EM101\n")
        write_file(root, "rules/baselines/ruff/T20.txt", "pkg/errors.py: T201\n")
        write_file(root, "pkg/__init__.py", '"""Fixture package."""\n')
        module = textwrap.dedent(
            '''\
            """Raise and print errors for the fixture."""


            def fail() -> None:
                """Raise an error with a literal message."""
                raise ValueError("failed")


            def report() -> None:
                """Print a report."""
                print("report")
            ''',
        )
        write_file(root, "pkg/errors.py", module)

        self.assertEqual(ruff_baselines.run_check(root, ruff), [])

        write_file(root, "pkg/errors.py", module + '    print("again")\n')
        problems = ruff_baselines.run_check(root, ruff)
        self.assertEqual(len(problems), 1)
        self.assertIn("pkg/errors.py: T201", problems[0])

    def test_file_ruff_cannot_parse_fails(self) -> None:
        """A syntax error is reported, not taken as findings that are gone."""
        ruff = installed_ruff()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        ignores = ["COM812", "ISC001", "D203", "D213", "CPY001", "EM"]
        write_file(root, "pyproject.toml", pyproject(ruff_version(ruff), ignores))
        write_file(root, "rules/registry.toml", baseline_rule(ERRMSG))
        write_file(root, "rules/baselines/ruff/EM.txt", "pkg/broken.py: EM101\n")
        write_file(root, "pkg/__init__.py", '"""Fixture package."""\n')
        write_file(root, "pkg/broken.py", "def broken(:\n    pass\n")

        problems = ruff_baselines.run_check(root, ruff)

        self.assertTrue(
            any(
                problem.startswith("pkg/broken.py: Ruff reported 'invalid-syntax'")
                for problem in problems
            ),
            problems,
        )

    def test_write_refuses_a_file_ruff_cannot_parse(self) -> None:
        """--write doesn't drop a file's entries because Ruff can't parse it."""
        ruff = installed_ruff()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        ignores = ["COM812", "ISC001", "D203", "D213", "CPY001", "EM"]
        write_file(root, "pyproject.toml", pyproject(ruff_version(ruff), ignores))
        write_file(root, "rules/registry.toml", baseline_rule(ERRMSG))
        write_file(root, "rules/baselines/ruff/EM.txt", "pkg/broken.py: EM101\n")
        write_file(root, "pkg/__init__.py", '"""Fixture package."""\n')
        write_file(root, "pkg/broken.py", "def broken(:\n    pass\n")

        problems, notes = ruff_baselines.write_baselines(root, ruff)

        self.assertTrue(problems)
        self.assertEqual(notes, [])
        self.assertEqual(
            (root / "rules/baselines/ruff/EM.txt").read_text(encoding="utf-8"),
            "pkg/broken.py: EM101\n",
        )

    def test_noqa_for_an_enforced_rule_passes(self) -> None:
        """A noqa comment for a rule ruff check enforces is not an unused one.

        Run on the baselined families alone, Ruff's RUF100 would report the
        comment as naming a rule that isn't enabled, though ruff check . uses it.
        """
        ruff = installed_ruff()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        ignores = ["COM812", "ISC001", "D203", "D213", "CPY001", "RUF"]
        write_file(root, "pyproject.toml", pyproject(ruff_version(ruff), ignores))
        write_file(root, "rules/registry.toml", baseline_rule(RUFF_SPECIFIC))
        write_file(root, "rules/baselines/ruff/RUF.txt", "pkg/values.py: RUF005\n")
        write_file(root, "pkg/__init__.py", '"""Fixture package."""\n')
        long_text = "a message long enough to pass the line length Ruff allows " * 2
        write_file(
            root,
            "pkg/values.py",
            textwrap.dedent(
                f'''\
                """Join values for the fixture."""

                MESSAGE = "{long_text}"  # noqa: E501


                def joined(other: list[int]) -> list[int]:
                    """Return one followed by ``other``."""
                    return [1] + other
                ''',
            ),
        )

        self.assertEqual(ruff_baselines.run_check(root, ruff), [])


if __name__ == "__main__":
    unittest.main()
