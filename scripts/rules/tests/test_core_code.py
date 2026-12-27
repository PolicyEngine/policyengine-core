"""Tests for the core-code guard: country names, class names, returned exceptions."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import TYPE_CHECKING

from scripts.rules.core_code import (
    CLASS_NAME_RULE,
    COUNTRY_RULE,
    EXCEPTION_RULE,
    REPO_ROOT,
    Finding,
    SourceModule,
    class_name_tests,
    compare_class_name_tests,
    country_names,
    names_country,
    returned_exceptions,
    run_check,
)
from tests.core.tools.rules.support import REPOSITORY_TABLE

if TYPE_CHECKING:
    from collections.abc import Callable

FIXTURES = REPO_ROOT / "rules" / "fixtures"
# What a rejected fixture ends each row with that the check must report.
REFUSED = "# refused"
BASELINE_FILE = "rules/baselines/core-class-name-tests.txt"
REGISTRY = (
    """
schema_version = 1
repo = "example"
"""
    + REPOSITORY_TABLE
    + f"""
[[category]]
id = "quality"
title = "Quality"

[[rule]]
id = "{CLASS_NAME_RULE}"
category = "quality"
statement = "Nothing is decided by a class's name."
rationale = "docs/guide.md"
scope = ["policyengine_core/**/*.py"]
tier = "mechanical"
status = "ratcheted"
autofix = false
[rule.enforcer]
kind = "quality-guard"
name = "core-code"
[[rule.ci]]
workflow = ".github/workflows/pr.yml"
job = "quality"
invocation = "run_quality_guards.py"
[rule.baseline]
file = "{BASELINE_FILE}"
count = 1
"""
)
CLASS_NAME_TEST = """
class Population:
    def options(self, simulation):
        if type(simulation).__name__ == "Microsimulation":
            return True
"""


def _findings(check: Callable[[SourceModule], list[Finding]], text: str) -> list[int]:
    """Return the rows ``check`` reports in ``text``."""
    return [finding.line for finding in check(SourceModule("module.py", text))]


class TestCoreCodeProof(unittest.TestCase):
    """Proof: each rule's rejected fixture fails, and its accepted one passes."""

    def _assert_proof(
        self, rule: str, check: Callable[[SourceModule], list[Finding]]
    ) -> None:
        rejected = (FIXTURES / rule / "rejected_module.txt").read_text(encoding="utf-8")
        expected = [
            number
            for number, row in enumerate(rejected.splitlines(), start=1)
            if row.endswith(REFUSED)
        ]
        self.assertGreater(len(expected), 1)
        self.assertEqual(_findings(check, rejected), expected)
        accepted = (FIXTURES / rule / "accepted_module.txt").read_text(encoding="utf-8")
        self.assertEqual(_findings(check, accepted), [])

    def test_rule_proof_no_country_names(self) -> None:
        self._assert_proof(COUNTRY_RULE, country_names)

    def test_rule_proof_no_class_name_tests(self) -> None:
        self._assert_proof(CLASS_NAME_RULE, class_name_tests)

    def test_rule_proof_no_returned_exceptions(self) -> None:
        self._assert_proof(EXCEPTION_RULE, returned_exceptions)


class TestNamesCountry(unittest.TestCase):
    """Which texts name a country, its code or its package."""

    def test_countries_codes_and_packages(self) -> None:
        for text in (
            "uk",
            "US",
            "United Kingdom",
            "new-zealand",
            "policyengine_uk",
            "policyengine-us",
            "policyengine_us.variables",
            "policyengine_us_data",
            "ie",
            "gb",
            "uk_",
            "_us",
            "us/",
            "Singapore",
            "policyengine-ve",
            "ca",
        ):
            with self.subTest(text=text):
                self.assertTrue(names_country(text))

    def test_other_texts(self) -> None:
        for text in (
            "",
            "use",
            "bus",
            "status",
            "policyengine_core",
            "policyengine_users",
            # California, Illinois and gigabytes.
            "CA",
            "IL",
            "GB",
            "can_",
            "_gb",
            "the US and the UK",
        ):
            with self.subTest(text=text):
                self.assertFalse(names_country(text))


class TestClassNameBaseline(unittest.TestCase):
    """The baseline tolerates the class-name tests it lists, and may only shrink."""

    ENTRY = "policyengine_core.populations.population:Population.options"

    def _found(self, *rows: int) -> list[Finding]:
        path = "policyengine_core/populations/population.py"
        return [Finding(path, row, "Population.options", "code") for row in rows]

    def test_an_entry_names_the_module_and_the_function(self) -> None:
        self.assertEqual(self._found(4)[0].entry, self.ENTRY)
        package = Finding("policyengine_core/enums/__init__.py", 1, "<module>", "code")
        self.assertEqual(package.entry, "policyengine_core.enums:<module>")

    def test_a_listed_test_passes_and_an_unlisted_one_fails(self) -> None:
        found = self._found(4)
        self.assertEqual(
            compare_class_name_tests(found, [self.ENTRY], BASELINE_FILE), []
        )
        (violation,) = compare_class_name_tests(found, [], BASELINE_FILE)
        self.assertIn("policyengine_core/populations/population.py:4", str(violation))
        self.assertIn(self.ENTRY, str(violation))
        self.assertIn("use isinstance", str(violation))

    def test_each_entry_tolerates_one_test(self) -> None:
        (violation,) = compare_class_name_tests(
            self._found(4, 9), [self.ENTRY], BASELINE_FILE
        )
        self.assertIn("population.py:9", str(violation))

    def test_an_entry_whose_test_is_gone_fails(self) -> None:
        (violation,) = compare_class_name_tests([], [self.ENTRY], BASELINE_FILE)
        self.assertIn(f"no longer applies: {self.ENTRY}", str(violation))
        self.assertIn(BASELINE_FILE, str(violation))


class TestRunCheck(unittest.TestCase):
    """The guard on a repository: its modules, baseline and messages."""

    def _violations(self, files: dict[str, str]) -> list[str]:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for path, text in {"rules/registry.toml": REGISTRY, **files}.items():
                file = root / path
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text(text, encoding="utf-8")
            return [str(violation) for violation in run_check(root)]

    def test_the_registrys_baseline_is_read(self) -> None:
        files = {"policyengine_core/population.py": CLASS_NAME_TEST}
        (violation,) = self._violations(files)
        self.assertIn(CLASS_NAME_RULE, violation)
        files[BASELINE_FILE] = (
            "# A comment.\npolicyengine_core.population:Population.options\n"
        )
        self.assertEqual(self._violations(files), [])

    def test_only_cores_own_modules_are_read(self) -> None:
        self.assertEqual(
            self._violations(
                {
                    "policyengine_core/country_template/entities.py": CLASS_NAME_TEST,
                    "policyengine_core/extension_template/tax.py": CLASS_NAME_TEST,
                    "scripts/tool.py": CLASS_NAME_TEST,
                    "policyengine_core/notes.txt": CLASS_NAME_TEST,
                }
            ),
            [],
        )

    def test_each_message_names_the_file_the_rule_and_the_fix(self) -> None:
        text = (
            "def tax(country):\n"
            "    if country == 'uk':\n"
            "        return ValueError(country)\n"
        )
        country, exception = self._violations({"policyengine_core/tax.py": text})
        self.assertIn(f"[{COUNTRY_RULE}]", country)
        self.assertIn("policyengine_core/tax.py:2: `country == 'uk'`", country)
        self.assertIn("let the country package say what differs", country)
        self.assertIn(f"[{EXCEPTION_RULE}]", exception)
        self.assertIn("policyengine_core/tax.py:3: `return ValueError", exception)
        self.assertIn("raise it", exception)

    def test_a_module_that_does_not_parse_fails(self) -> None:
        (violation,) = self._violations({"policyengine_core/broken.py": "def ("})
        self.assertIn("policyengine_core/broken.py doesn't parse", violation)


if __name__ == "__main__":
    unittest.main()
