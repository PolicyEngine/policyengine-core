"""Tests for the noqa-comments guard: inline suppressions may not grow in number.

They may grow only up to a ``max_count`` a person recorded on the base branch.
"""

from __future__ import annotations

import tempfile
import tomllib
import unittest
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

from policyengine_core.tools._rules.baseline import check_baselines
from policyengine_core.tools._rules.load import load_text
from scripts.rules.noqa_comments import (
    REPO_ROOT,
    comment_entries,
    compare,
    find_entries,
    noqa_rule,
    run_check,
)
from tests.core.tools.rules.support import REPOSITORY_TABLE

if TYPE_CHECKING:
    from policyengine_core.tools._rules.model import Registry, Rule

FIXTURES = Path(__file__).parent / "fixtures" / "noqa_comments"
BASELINE_FILE = "rules/baselines/noqa-comments.txt"


def write_files(root: Path, files: dict[str, str]) -> None:
    """Write each ``path: text`` pair under ``root``."""
    for relative_path, text in files.items():
        target = root / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)


def violations_for(
    files: dict[str, str], baseline: list[str], rule: Rule | None = None
) -> list[str]:
    """Write ``files`` into a temporary directory; compare them with ``baseline``.

    ``rule`` is the guard's rule from the registry, or None for none.
    """
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        write_files(root, files)
        found = find_entries(root, sorted(files))
    return [
        str(violation)
        for violation in compare(found, Counter(baseline), rule, BASELINE_FILE)
    ]


def ratcheted_registry(count: int, max_count: int | None = None) -> Registry:
    """Return a registry whose noqa-comments rule tolerates ``count`` comments.

    With ``max_count``, the rule has a ``[rule.downgrade]`` that records it.
    """
    downgrade = (
        ""
        if max_count is None
        else '[rule.downgrade]\nreason = "approved comments"\nissue = 912\n'
        f"max_count = {max_count}\n"
    )
    registry, problems = load_text(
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
id = "ex.quality.inline-suppressions"
category = "quality"
statement = "The number of inline suppressions may not grow."
rationale = "docs/guide.md"
scope = ["**/*.py"]
tier = "mechanical"
status = "ratcheted"
autofix = false
[rule.enforcer]
kind = "quality-guard"
name = "noqa-comments"
[[rule.ci]]
workflow = ".github/workflows/pr.yml"
job = "quality-guards"
invocation = "run_quality_guards.py"
{downgrade}[rule.baseline]
file = "{BASELINE_FILE}"
count = {count}
"""
    )
    assert registry is not None, problems
    return registry


def base_branch_violations(base_count: int, head_count: int) -> list[str]:
    """Compare a head baseline count with the base branch's, as the guard does."""
    violations, _ = check_baselines(
        ratcheted_registry(head_count), ratcheted_registry(base_count)
    )
    return [str(violation) for violation in violations]


def fixture_violations(fixture_name: str) -> list[str]:
    """Run the guard's comparison on a proof fixture manifest."""
    manifest = tomllib.loads((FIXTURES / fixture_name).read_text())
    files = {str(entry["path"]): str(entry["text"]) for entry in manifest["file"]}
    return violations_for(files, [str(entry) for entry in manifest["baseline"]])


class TestNoqaCommentsProof(unittest.TestCase):
    """Proof: the guard rejects an unlisted suppression and accepts listed ones."""

    def test_rule_proof_inline_suppressions_only_shrink(self) -> None:
        self.assertEqual(
            fixture_violations("bad.toml"),
            [
                (
                    "[registry] noqa-comments: inline suppression not in the "
                    "baseline: pkg/cli.py: E501, T201. Fix: fix the finding instead "
                    "of suppressing it, or remove another suppression and list this "
                    "one in rules/baselines/noqa-comments.txt: the total may not grow."
                ),
                (
                    "[registry] noqa-comments: inline suppression not in the "
                    "baseline: pkg/service.py: BLE001. Fix: fix the finding instead "
                    "of suppressing it, or remove another suppression and list this "
                    "one in rules/baselines/noqa-comments.txt: the total may not grow."
                ),
            ],
        )
        self.assertEqual(fixture_violations("good.toml"), [])


class TestNewAndRemovedSuppressions(unittest.TestCase):
    def test_a_new_noqa_comment_fails(self) -> None:
        files = {
            "pkg/module.py": ("import os  # noqa: F401\nimport sys  # noqa: F401\n")
        }

        self.assertEqual(
            violations_for(files, ["pkg/module.py: F401"]),
            [
                (
                    "[registry] noqa-comments: inline suppression not in the "
                    "baseline: pkg/module.py: F401. Fix: fix the finding instead of "
                    "suppressing it, or remove another suppression and list this one "
                    "in rules/baselines/noqa-comments.txt: the total may not grow."
                )
            ],
        )

    def test_a_new_comment_under_a_max_count_may_raise_the_count(self) -> None:
        files = {
            "pkg/module.py": ("import os  # noqa: F401\nimport sys  # noqa: F401\n")
        }
        rule = noqa_rule(ratcheted_registry(1, max_count=363))

        self.assertEqual(
            violations_for(files, ["pkg/module.py: F401"], rule),
            [
                (
                    "[ex.quality.inline-suppressions] noqa-comments: inline "
                    "suppression not in the baseline: pkg/module.py: F401. Fix: fix "
                    "the finding instead of suppressing it, or list this one in "
                    "rules/baselines/noqa-comments.txt and raise the rule's baseline "
                    "count, which may grow up to the max_count the rule's "
                    "[rule.downgrade] records on the base branch; beyond that, remove "
                    "another suppression."
                )
            ],
        )

    def test_a_removed_noqa_comment_asks_for_the_baseline_to_shrink(self) -> None:
        files = {"pkg/module.py": "import os  # noqa: F401\n"}

        self.assertEqual(
            violations_for(files, ["pkg/module.py: F401", "pkg/module.py: F401"]),
            [
                (
                    "[registry] noqa-comments: baseline entry no longer applies: "
                    "pkg/module.py: F401 is listed 2 times, but the file has 1 such "
                    "directive. Fix: remove the extra entry from "
                    "rules/baselines/noqa-comments.txt and lower the rule's baseline "
                    "count."
                )
            ],
        )

    def test_a_suppression_moved_within_its_file_still_matches(self) -> None:
        files = {"pkg/module.py": "VALUE = 1\n\n\nimport os  # noqa: E402\n"}

        self.assertEqual(violations_for(files, ["pkg/module.py: E402"]), [])


class TestCommentEntries(unittest.TestCase):
    def test_each_directive_is_one_entry_with_its_codes_sorted(self) -> None:
        source = (
            "def start(self, a, b, c, d, e, f):  # noqa: PLR0917, PLR0913\n"
            "    print(a)  # noqa:T201\n"
            "    return b  # A reason first.  # noqa: RET504\n"
        )

        self.assertEqual(
            comment_entries("pkg/module.py", source),
            [
                "pkg/module.py: PLR0913, PLR0917",
                "pkg/module.py: T201",
                "pkg/module.py: RET504",
            ],
        )

    def test_a_blanket_noqa_is_an_entry_without_codes(self) -> None:
        self.assertEqual(
            comment_entries("pkg/module.py", "import os  # NOQA\n"),
            ["pkg/module.py: (all)"],
        )

    def test_text_that_only_mentions_noqa_is_not_a_suppression(self) -> None:
        source = (
            'HELP = "add # noqa: T201 to keep a print"\n'
            "# A comment that names noqa is not a directive.\n"
        )

        self.assertEqual(comment_entries("pkg/module.py", source), [])


class TestRuffSuppressionComments(unittest.TestCase):
    """Ruff's own suppression comments are suppressions too, labelled by form."""

    def test_a_ruff_ignore_comment_is_an_entry(self) -> None:
        source = (
            "try:\n    run()\nexcept Exception:  # ruff: ignore[BLE001]\n    pass\n"
        )

        self.assertEqual(
            comment_entries("pkg/module.py", source),
            ["pkg/module.py: BLE001 (ruff: ignore)"],
        )

    def test_a_ruff_disable_range_is_one_entry_and_its_enable_none(self) -> None:
        source = (
            "# ruff: disable[BLE001, S110]\n"
            "try:\n    run()\nexcept Exception:\n    pass\n"
            "# ruff: enable[BLE001, S110]\n"
        )

        self.assertEqual(
            comment_entries("pkg/module.py", source),
            ["pkg/module.py: BLE001, S110 (ruff: disable)"],
        )

    def test_a_ruff_file_ignore_comment_is_an_entry(self) -> None:
        self.assertEqual(
            comment_entries("pkg/module.py", "# ruff: file-ignore[T201]\nprint(1)\n"),
            ["pkg/module.py: T201 (ruff: file-ignore)"],
        )

    def test_a_file_level_noqa_on_its_own_line_is_an_entry(self) -> None:
        source = "# ruff: noqa: T201\n# ruff: noqa\n# flake8: noqa\nprint(1)\n"

        self.assertEqual(
            comment_entries("pkg/module.py", source),
            [
                "pkg/module.py: T201 (ruff: noqa)",
                "pkg/module.py: (all) (ruff: noqa)",
                "pkg/module.py: (all) (flake8: noqa)",
            ],
        )

    def test_a_file_level_noqa_after_code_is_not_applied_or_counted(self) -> None:
        # Ruff warns that a file-level suppression must be on its own line, and
        # applies nothing.
        self.assertEqual(
            comment_entries("pkg/module.py", "print(1)  # ruff: noqa: T201\n"), []
        )


class TestDirectivesBesideAFileLevelNoqa(unittest.TestCase):
    """A trailing file-level noqa, which Ruff does not apply, hides nothing else.

    Ruff reads every directive in a comment on its own, so the others still
    count.
    """

    def test_an_inline_noqa_before_a_trailing_file_level_noqa_counts(self) -> None:
        self.assertEqual(
            comment_entries(
                "pkg/module.py", "print(1)  # noqa: T201  # ruff: noqa: E501\n"
            ),
            ["pkg/module.py: T201"],
        )

    def test_an_inline_noqa_after_a_trailing_file_level_noqa_counts(self) -> None:
        self.assertEqual(
            comment_entries(
                "pkg/module.py", "print(1)  # ruff: noqa: E501  # noqa: T201\n"
            ),
            ["pkg/module.py: T201"],
        )

    def test_an_inline_noqa_before_a_trailing_flake8_noqa_counts(self) -> None:
        self.assertEqual(
            comment_entries(
                "pkg/module.py", "print(1)  # noqa: T201  # flake8: noqa\n"
            ),
            ["pkg/module.py: T201"],
        )

    def test_a_ruff_ignore_after_a_trailing_flake8_noqa_counts(self) -> None:
        self.assertEqual(
            comment_entries(
                "pkg/module.py",
                "print(1)  # flake8: noqa: E501  # ruff: ignore[T201]\n",
            ),
            ["pkg/module.py: T201 (ruff: ignore)"],
        )

    def test_an_own_line_file_level_noqa_and_an_inline_noqa_both_count(
        self,
    ) -> None:
        self.assertEqual(
            comment_entries("pkg/module.py", "# ruff: noqa: E501  # noqa: T201\n"),
            ["pkg/module.py: E501 (ruff: noqa)", "pkg/module.py: T201"],
        )


class TestIsortDirectives(unittest.TestCase):
    """The isort directives switch off Ruff's import sorting (I001)."""

    def test_an_isort_skip_anywhere_in_a_comment_is_an_entry(self) -> None:
        self.assertEqual(
            comment_entries("pkg/module.py", "import sys  # keep first, isort:skip\n"),
            ["pkg/module.py: I001 (isort: skip)"],
        )

    def test_an_isort_skip_file_is_an_entry(self) -> None:
        self.assertEqual(
            comment_entries("pkg/module.py", "# isort: skip_file\nimport sys\n"),
            ["pkg/module.py: I001 (isort: skip_file)"],
        )

    def test_a_ruff_isort_skip_file_is_an_entry(self) -> None:
        self.assertEqual(
            comment_entries("pkg/module.py", "# ruff: isort: skip_file\nimport sys\n"),
            ["pkg/module.py: I001 (ruff: isort: skip_file)"],
        )

    def test_an_isort_off_is_an_entry_and_its_on_none(self) -> None:
        source = "# isort: off\nimport sys\nimport os\n# isort: on\n"

        self.assertEqual(
            comment_entries("pkg/module.py", source),
            ["pkg/module.py: I001 (isort: off)"],
        )

    def test_a_ruff_isort_off_is_an_entry(self) -> None:
        self.assertEqual(
            comment_entries("pkg/module.py", "# ruff: isort: off\nimport sys\n"),
            ["pkg/module.py: I001 (ruff: isort: off)"],
        )


class TestIsortAsRuffReadsIt(unittest.TestCase):
    """The isort comments are read exactly as Ruff 0.16.10 reads them.

    Ruff takes a whole comment of skip_file, off or on, after "# isort: " or
    "# ruff: isort: ", and otherwise any comment containing "isort: skip" or
    "isort:skip", which leaves out of sorting the import that starts on the
    same line. A skip on any other line, and an off written another way,
    apply to nothing.
    """

    def test_skip_file_inside_a_longer_comment_skips_its_import(self) -> None:
        source = "import sys  # keep first, isort: skip_file\nimport os\n"

        self.assertEqual(
            comment_entries("pkg/module.py", source),
            ["pkg/module.py: I001 (isort: skip)"],
        )

    def test_skip_file_followed_by_more_comment_skips_its_import(self) -> None:
        source = "import sys  # isort:skip_file  # keep first\nimport os\n"

        self.assertEqual(
            comment_entries("pkg/module.py", source),
            ["pkg/module.py: I001 (isort: skip)"],
        )

    def test_skip_followed_by_more_letters_skips_its_import(self) -> None:
        source = "import sys  # isort: skipped, it must load first\nimport os\n"

        self.assertEqual(
            comment_entries("pkg/module.py", source),
            ["pkg/module.py: I001 (isort: skip)"],
        )

    def test_skip_followed_by_an_underscore_skips_its_import(self) -> None:
        source = "import sys  # isort:skip_this\nimport os\n"

        self.assertEqual(
            comment_entries("pkg/module.py", source),
            ["pkg/module.py: I001 (isort: skip)"],
        )

    def test_a_skip_on_its_own_line_applies_to_nothing(self) -> None:
        self.assertEqual(
            comment_entries("pkg/module.py", "# isort: skip\nimport sys\n"), []
        )

    def test_a_skip_after_code_that_is_not_an_import_applies_to_nothing(
        self,
    ) -> None:
        self.assertEqual(
            comment_entries("pkg/module.py", "VALUE = 1  # isort: skip\n"), []
        )

    def test_an_off_without_the_space_after_the_hash_applies_to_nothing(
        self,
    ) -> None:
        self.assertEqual(
            comment_entries("pkg/module.py", "#isort: off\nimport sys\n"), []
        )

    def test_an_off_without_the_space_after_the_colon_applies_to_nothing(
        self,
    ) -> None:
        self.assertEqual(
            comment_entries("pkg/module.py", "# isort:off\nimport sys\n"), []
        )


class TestCodesAsRuffReadsThem(unittest.TestCase):
    def test_codes_written_without_a_delimiter_are_separate_codes(self) -> None:
        self.assertEqual(
            comment_entries("pkg/module.py", "run()  # noqa: BLE001S110\n"),
            ["pkg/module.py: BLE001, S110"],
        )

    def test_a_space_before_the_colon_still_names_the_codes(self) -> None:
        self.assertEqual(
            comment_entries("pkg/module.py", "run()  # noqa : BLE001\n"),
            ["pkg/module.py: BLE001"],
        )

    def test_a_code_list_starting_with_a_comma_still_names_its_codes(self) -> None:
        # Ruff skips the comma, with a warning, and applies the code.
        self.assertEqual(
            comment_entries("pkg/module.py", "print(1)  # noqa: ,T201\n"),
            ["pkg/module.py: T201"],
        )

    def test_lowercase_codes_suppress_nothing_and_are_not_counted(self) -> None:
        # Ruff warns that the directive is invalid and reports the finding.
        self.assertEqual(
            comment_entries("pkg/module.py", "run()  # noqa: ble001\n"), []
        )


class TestTypeCheckerComments(unittest.TestCase):
    """Type checkers' ignore comments are suppressions too, as Pyright reads them.

    Pyright 1.1.414 reads type: ignore and pyright: ignore at the start of a
    comment or after another hash sign in it, in lowercase, with no space
    before the colon, and with ignore followed by the end of the comment, by
    spaces or tabs that no bracket follows, or by bracketed rule names it can
    read.
    """

    def test_a_type_ignore_with_codes_is_an_entry(self) -> None:
        source = "value = run()  # type: ignore[return-value, arg-type]\n"

        self.assertEqual(
            comment_entries("pkg/module.py", source),
            ["pkg/module.py: arg-type, return-value (type: ignore)"],
        )

    def test_a_bare_type_ignore_is_a_blanket_entry(self) -> None:
        source = (
            "value = run()  # type: ignore\n"
            "other = run()  # type:ignore # see the linked issue\n"
            "empty = run()  # type: ignore[]\n"
        )

        self.assertEqual(
            comment_entries("pkg/module.py", source),
            ["pkg/module.py: (all) (type: ignore)"] * 3,
        )

    def test_a_pyright_ignore_is_an_entry(self) -> None:
        source = (
            "value = run()  # pyright: ignore[reportCallIssue]\n"
            "other = run()  # pyright: ignore\n"
            "spaced = run()  # pyright:ignore [reportArgumentType, reportCallIssue]\n"
        )

        self.assertEqual(
            comment_entries("pkg/module.py", source),
            [
                "pkg/module.py: reportCallIssue (pyright: ignore)",
                "pkg/module.py: (all) (pyright: ignore)",
                "pkg/module.py: reportArgumentType, reportCallIssue (pyright: ignore)",
            ],
        )

    def test_a_type_ignore_after_another_directive_is_an_entry(self) -> None:
        source = (
            "value = run()  # noqa: E501  # type: ignore[misc]\n"
            "other = run()  # a reason first  # pyright: ignore[reportCallIssue]\n"
            "both = run()  # type: ignore[misc]  # pyright: ignore[reportCallIssue]\n"
        )

        self.assertEqual(
            comment_entries("pkg/module.py", source),
            [
                "pkg/module.py: E501",
                "pkg/module.py: misc (type: ignore)",
                "pkg/module.py: reportCallIssue (pyright: ignore)",
                "pkg/module.py: misc (type: ignore)",
                "pkg/module.py: reportCallIssue (pyright: ignore)",
            ],
        )

    def test_a_type_ignore_before_any_code_is_a_file_level_entry(self) -> None:
        # Pyright applies a type: ignore that comes before the first token to
        # the whole file. A pyright: ignore has no file-level form.
        source = (
            "#!/usr/bin/env python\n"
            "# type: ignore\n"
            "\n"
            "# type: ignore[misc]  # pyright: ignore[reportCallIssue]\n"
            "import os  # type: ignore[attr-defined]\n"
        )

        self.assertEqual(
            comment_entries("pkg/module.py", source),
            [
                "pkg/module.py: (all) (file-level type: ignore)",
                "pkg/module.py: misc (file-level type: ignore)",
                "pkg/module.py: reportCallIssue (pyright: ignore)",
                "pkg/module.py: attr-defined (type: ignore)",
            ],
        )

    def test_a_byte_order_mark_is_not_code(self) -> None:
        source = "\ufeff# type: ignore[misc]  # generated\nimport os\n"

        self.assertEqual(
            comment_entries("pkg/module.py", source),
            ["pkg/module.py: misc (file-level type: ignore)"],
        )

    def test_a_type_ignore_after_a_docstring_applies_to_its_line(self) -> None:
        source = '"""A module."""\n# type: ignore\nimport os\n'

        self.assertEqual(
            comment_entries("pkg/module.py", source),
            ["pkg/module.py: (all) (type: ignore)"],
        )

    def test_names_count_only_in_brackets_pyright_reads(self) -> None:
        source = (
            "a = run()  # type: ignore[misc:sub]\n"
            "b = run()  # pyright: ignore[report:CallIssue]\n"
            "c = run()  # type: ignore  [not.a.name]\n"
            "d = run()  #\ttype: ignore[misc]\n"
            "e = run()  # type: ignore[not.a.name]  # type: ignore[arg-type]\n"
        )

        self.assertEqual(
            comment_entries("pkg/module.py", source),
            [
                "pkg/module.py: misc:sub (type: ignore)",
                "pkg/module.py: misc (type: ignore)",
                "pkg/module.py: arg-type (type: ignore)",
            ],
        )

    def test_suppressions_in_a_stub_file_are_counted(self) -> None:
        files = {
            "pkg/module.pyi": (
                "from os import *  # noqa: F403\n"
                "def run() -> int: ...  # type: ignore[misc]\n"
            )
        }

        self.assertEqual(
            violations_for(
                files,
                ["pkg/module.pyi: F403", "pkg/module.pyi: misc (type: ignore)"],
            ),
            [],
        )

    def test_text_that_only_mentions_type_ignore_is_not_a_suppression(self) -> None:
        source = (
            "# Pyright reads type: ignore only after a hash sign.\n"
            "a = 1  # TYPE: IGNORE\n"
            "b = 1  # type : ignore\n"
            "c = 1  # type: ignored on purpose\n"
            "d = 1  # pyright: basic\n"
            "e = 1  # pyright: ignore[report.CallIssue]\n"
            "f = 1  # type: list[int]\n"
        )

        self.assertEqual(comment_entries("pkg/module.py", source), [])

    def test_a_type_ignore_in_a_string_is_not_a_suppression(self) -> None:
        source = (
            'HELP = "add # type: ignore[misc] to silence it"\n'
            'TEXT = """\n# pyright: ignore\n"""\n'
        )

        self.assertEqual(comment_entries("pkg/module.py", source), [])

    def test_a_new_type_ignore_fails_against_the_baseline(self) -> None:
        files = {
            "pkg/module.py": (
                "a = run()  # type: ignore[misc]\nb = run()  # pyright: ignore\n"
            )
        }

        self.assertEqual(
            violations_for(files, ["pkg/module.py: misc (type: ignore)"]),
            [
                (
                    "[registry] noqa-comments: inline suppression not in the "
                    "baseline: pkg/module.py: (all) (pyright: ignore). Fix: fix the "
                    "finding instead of suppressing it, or remove another "
                    "suppression and list this one in "
                    "rules/baselines/noqa-comments.txt: the total may not grow."
                )
            ],
        )


class TestTheTotalMayNotGrow(unittest.TestCase):
    """The base branch comparison counts directives only, as Anthony decided.

    Each test models a pull request as CI checks it: the base branch's files
    and baseline, then the pull request's. The guard runs on the pull request,
    and the baseline's total is compared with the base branch's. A pull
    request may add a suppression only by removing another, so the same total
    passes even when a code is added to a comment, a code is swapped for
    another or a file is renamed, once the baseline lists the result; a higher
    total fails. The base-branch comparison receives only the two totals.
    """

    def check_pull_request(
        self,
        base: tuple[dict[str, str], list[str]],
        head: tuple[dict[str, str], list[str]],
    ) -> list[str]:
        """Return CI's violations for a pull request from ``base`` to ``head``."""
        base_files, base_baseline = base
        head_files, head_baseline = head
        self.assertEqual(violations_for(base_files, base_baseline), [])
        self.assertNotEqual(Counter(base_baseline), Counter(head_baseline))
        return violations_for(head_files, head_baseline) + base_branch_violations(
            len(base_baseline), len(head_baseline)
        )

    def test_a_code_added_to_an_existing_comment_passes_at_the_same_total(
        self,
    ) -> None:
        base = ({"pkg/module.py": "run()  # noqa: BLE001\n"}, ["pkg/module.py: BLE001"])
        head = (
            {"pkg/module.py": "run()  # noqa: BLE001, S110\n"},
            ["pkg/module.py: BLE001, S110"],
        )

        self.assertEqual(self.check_pull_request(base, head), [])

    def test_a_swapped_code_passes_at_the_same_total(self) -> None:
        base = ({"pkg/module.py": "run()  # noqa: BLE001\n"}, ["pkg/module.py: BLE001"])
        head = ({"pkg/module.py": "run()  # noqa: S110\n"}, ["pkg/module.py: S110"])

        self.assertEqual(self.check_pull_request(base, head), [])

    def test_a_renamed_file_passes_at_the_same_total(self) -> None:
        base = ({"pkg/module.py": "run()  # noqa: BLE001\n"}, ["pkg/module.py: BLE001"])
        head = (
            {"pkg/renamed.py": "run()  # noqa: BLE001\n"},
            ["pkg/renamed.py: BLE001"],
        )

        self.assertEqual(self.check_pull_request(base, head), [])

    def test_a_higher_total_fails_against_the_base_branch(self) -> None:
        base = ({"pkg/module.py": "run()  # noqa: BLE001\n"}, ["pkg/module.py: BLE001"])
        head = (
            {"pkg/module.py": "run()  # noqa: BLE001\nprint(1)  # noqa: T201\n"},
            ["pkg/module.py: BLE001", "pkg/module.py: T201"],
        )

        self.assertEqual(
            self.check_pull_request(base, head),
            [
                (
                    "[ex.quality.inline-suppressions] baseline: baseline grew from 1 "
                    "to 2. Fix: fix the new violations instead of adding them to the "
                    "baseline."
                )
            ],
        )

    def test_a_comment_moved_between_two_versions_of_a_file_keeps_its_entry(
        self,
    ) -> None:
        before = "import os  # noqa: F401\n\nVALUE = 1\n"
        after = "VALUE = 1\n\n\nimport os  # noqa: F401\n"

        self.assertEqual(
            Counter(comment_entries("pkg/module.py", before)),
            Counter(comment_entries("pkg/module.py", after)),
        )


class TestThisRepository(unittest.TestCase):
    def test_the_baseline_lists_every_noqa_comment_in_this_repository(self) -> None:
        self.assertEqual([str(violation) for violation in run_check(REPO_ROOT)], [])


if __name__ == "__main__":
    unittest.main()
