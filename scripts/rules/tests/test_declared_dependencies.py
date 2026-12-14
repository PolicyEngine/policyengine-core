"""Tests for the declared-dependencies guard: deptry's findings, ratcheted."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import textwrap
import unittest
from dataclasses import replace
from datetime import date
from pathlib import Path
from unittest import mock

from scripts.rules.declared_dependencies import (
    CHECK_NAME,
    DEFAULT_UV_PYTHON,
    NOT_IMPORTED,
    OPTIONAL_EXTRAS,
    REPO_ROOT,
    REQUIRED_SETTINGS,
    DeptryUnavailableError,
    Finding,
    compare,
    declared_dependencies_rule,
    inline_ignore_violations,
    run_check,
    run_deptry,
    scanned_files_from_log,
    settings_violations,
    unparsed_file_violations,
    unscanned_file_violations,
)
from scripts.rules.load import load_text
from scripts.rules.model import Rule, RuleException, Violation
from scripts.rules.resolve import workflow_jobs

FIXTURES = (
    REPO_ROOT / "scripts" / "rules" / "tests" / "fixtures" / "declared_dependencies"
)
# The rule the test registries declare. The guard finds its rule by the
# quality guard's name, so any id works.
RULE_ID = "example.dependencies.declared-and-used"
BASELINE_FILE = "rules/baselines/deptry.txt"
REQUIRED_TABLE = textwrap.dedent(
    """
    [tool.deptry]
    known_first_party = ["policyengine_core"]
    optional_dependencies_dev_groups = ["dev"]
    """
)


def _registry_text(*, guard_name: str = CHECK_NAME, rule_id: str = RULE_ID) -> str:
    """Return a registry whose only rule is a quality guard named ``guard_name``."""
    return textwrap.dedent(
        f"""
        schema_version = 1
        repo = "example"

        [[category]]
        id = "dependencies"
        title = "Dependencies"

        [[rule]]
        id = "{rule_id}"
        category = "dependencies"
        statement = "Dependencies are declared."
        rationale = "docs/guide.md"
        scope = ["pyproject.toml"]
        tier = "mechanical"
        status = "ratcheted"
        autofix = false
        [rule.enforcer]
        kind = "quality-guard"
        name = "{guard_name}"
        [[rule.ci]]
        workflow = ".github/workflows/pr.yml"
        job = "quality-guards"
        invocation = "run_quality_guards.py"
        [rule.baseline]
        file = "{BASELINE_FILE}"
        count = 1
        """
    )


def _rule(*exceptions: RuleException) -> Rule:
    """Return the rule of ``_registry_text``, with ``exceptions``."""
    registry, problems = load_text(_registry_text())
    if registry is None:
        raise AssertionError(problems)
    (rule,) = registry.rules
    return replace(rule, exceptions=exceptions)


def _messages(violations: list[Violation]) -> list[str]:
    return [violation.message for violation in violations]


def _only(violations: list[Violation]) -> Violation:
    """Return the one violation in ``violations``; any other number fails the test."""
    if len(violations) != 1:
        msg = f"expected one violation, got {len(violations)}: {violations}"
        raise AssertionError(msg)
    return violations[0]


def _entries(findings: list[Finding]) -> set[str]:
    return {finding.entry for finding in findings}


def _finding(code: str, module: str, file: str = "pyproject.toml") -> Finding:
    line = None if file == "pyproject.toml" else 3
    return Finding(code, module, file, line, f"deptry's message for {module}")


def _start_script_exception(package: str) -> RuleException:
    return RuleException(
        path="docker/start.sh",
        reason="The start command runs it.",
        expires=date.max,
        match=package,
        category=NOT_IMPORTED,
    )


def _root_with_start_script(directory: str, text: str) -> Path:
    root = Path(directory)
    (root / "docker").mkdir()
    (root / "docker" / "start.sh").write_text(text)
    return root


def _write(root: Path, relative_path: str, text: str) -> None:
    file = root / relative_path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(text)


def _git(root: Path, *arguments: str) -> None:
    subprocess.run(["git", *arguments], cwd=root, check=True, capture_output=True)


def _accepted_copy(directory: str) -> Path:
    """Copy the accepted fixture into ``directory`` and track it in a new git repo."""
    root = Path(directory) / "project"
    shutil.copytree(FIXTURES / "accepted", root)
    _git(root, "init", "--quiet")
    _git(root, "add", ".")
    return root


def _exception_at(path: str, package: str = "openai") -> RuleException:
    return RuleException(
        path=path,
        reason="Loads it.",
        expires=date.max,
        match=package,
        category=NOT_IMPORTED,
    )


def _job_text(workflow_text: str, job_id: str) -> str:
    """Return the lines of ``job_id``'s block in a workflow, up to the next job."""
    lines = workflow_text.splitlines()
    start = lines.index(f"  {job_id}:")
    end = next(
        (
            index
            for index in range(start + 1, len(lines))
            if lines[index].startswith("  ") and not lines[index].startswith("   ")
        ),
        len(lines),
    )
    return "\n".join(lines[start:end])


class TestDeclaredDependenciesProof(unittest.TestCase):
    """Proof: deptry's findings in the rejected fixture fail, the accepted pass."""

    def test_rule_proof_declared_and_used(self) -> None:
        rejected_run = run_deptry(FIXTURES / "rejected")
        rejected = rejected_run.findings
        self.assertEqual(
            rejected_run.scanned_files, {"policyengine_core/application.py"}
        )
        self.assertEqual(
            _entries(rejected),
            {
                "DEP001 module_that_is_not_installed",
                "DEP002 asyncio",
                "DEP002 requests",
                "DEP003 dateutil",
                "DEP004 pytest",
                "DEP005 asyncio",
            },
        )
        violations = compare(FIXTURES / "rejected", rejected, set(), _rule())
        self.assertEqual(len(violations), 6)
        self.assertEqual({violation.rule_id for violation in violations}, {RULE_ID})
        self.assertEqual(run_deptry(FIXTURES / "accepted").findings, [])


class TestFindingMessages(unittest.TestCase):
    """Each deptry code gets a message that says where and what to do."""

    def test_each_code_names_the_problem_and_the_fix(self) -> None:
        cases = {
            _finding("DEP001", "yaml", "policyengine_core/config.py"): (
                (
                    "yaml is imported in policyengine_core/config.py:3, but no "
                    "declared dependency provides it"
                ),
                "declare the distribution that provides it",
            ),
            _finding("DEP002", "faiss-cpu"): (
                (
                    "faiss-cpu is declared in pyproject.toml, but policyengine_core "
                    "never imports it"
                ),
                'category = "not-imported-package"',
            ),
            _finding("DEP003", "starlette", "policyengine_core/asgi.py"): (
                (
                    "starlette is imported in policyengine_core/asgi.py:3, but is "
                    "installed only as a dependency of another package"
                ),
                "declare its distribution in [project].dependencies",
            ),
            _finding("DEP004", "pytest", "policyengine_core/asgi.py"): (
                (
                    "pytest is imported in policyengine_core/asgi.py:3, but is "
                    "declared only as a development dependency"
                ),
                "move it to [project].dependencies",
            ),
            _finding("DEP005", "json"): (
                (
                    "json is declared in pyproject.toml, but is part of the "
                    "standard library"
                ),
                "remove it from pyproject.toml",
            ),
        }
        for finding, (message, fix_text) in cases.items():
            with self.subTest(code=finding.code):
                violation = _only(compare(REPO_ROOT, [finding], set(), _rule()))
                self.assertEqual(violation.message, message)
                self.assertIn(fix_text, violation.fix)

    def test_each_fix_allows_for_an_optional_features_extra(self) -> None:
        for code in ("DEP001", "DEP003", "DEP004"):
            with self.subTest(code=code):
                finding = _finding(code, "boto3", "policyengine_core/storage.py")
                violation = _only(compare(REPO_ROOT, [finding], set(), _rule()))
                self.assertIn("an optional feature's extra", violation.fix)
        unused = _finding("DEP002", "google-cloud-storage")
        violation = _only(compare(REPO_ROOT, [unused], set(), _rule()))
        self.assertIn("remove it from pyproject.toml", violation.fix)
        self.assertNotIn("[project].dependencies", violation.fix)

    def test_repeated_imports_are_one_violation_naming_the_others(self) -> None:
        findings = [
            _finding("DEP003", "starlette", "policyengine_core/asgi.py"),
            _finding("DEP003", "starlette", "policyengine_core/routes.py"),
            _finding("DEP003", "starlette", "policyengine_core/health.py"),
        ]
        violation = _only(compare(REPO_ROOT, findings, set(), _rule()))
        self.assertEqual(
            violation.message,
            "starlette is imported in policyengine_core/asgi.py:3 and 2 other "
            "places, but is installed only as a dependency of another package",
        )

    def test_an_unknown_code_keeps_deptrys_message(self) -> None:
        violation = _only(
            compare(REPO_ROOT, [_finding("DEP999", "pkg")], set(), _rule())
        )
        self.assertEqual(violation.message, "DEP999: deptry's message for pkg")


class TestBaseline(unittest.TestCase):
    """The baseline tolerates listed findings and may only shrink."""

    def test_unlisted_finding_fails(self) -> None:
        violations = compare(
            REPO_ROOT,
            [_finding("DEP002", "openai"), _finding("DEP002", "rq")],
            {"DEP002 openai"},
            _rule(),
        )
        self.assertEqual(
            [violation.message for violation in violations],
            [
                (
                    "rq is declared in pyproject.toml, but policyengine_core never "
                    "imports it"
                )
            ],
        )

    def test_listed_finding_passes(self) -> None:
        findings = [_finding("DEP003", "numpy", "policyengine_core/utils/json.py")]
        self.assertEqual(compare(REPO_ROOT, findings, {"DEP003 numpy"}, _rule()), [])

    def test_listed_entry_deptry_no_longer_reports_fails(self) -> None:
        violations = compare(REPO_ROOT, [], {"DEP003 numpy"}, _rule())
        self.assertEqual(
            [str(violation) for violation in violations],
            [
                (
                    f"[{RULE_ID}] declared-dependencies: baseline entry no longer "
                    "applies: DEP003 numpy. Fix: remove it from "
                    f"{BASELINE_FILE} and lower the rule's baseline count."
                )
            ],
        )


class TestNotImportedExceptions(unittest.TestCase):
    """An exception tolerates an unused finding for a package loaded by name."""

    def test_exception_covers_an_unused_package_its_file_names(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = _root_with_start_script(directory, "exec gunicorn app\n")
            violations = compare(
                root,
                [_finding("DEP002", "gunicorn")],
                set(),
                _rule(_start_script_exception("gunicorn")),
            )
        self.assertEqual(violations, [])

    def test_exception_does_not_cover_other_codes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = _root_with_start_script(directory, "exec gunicorn app\n")
            violations = compare(
                root,
                [
                    _finding("DEP002", "gunicorn"),
                    _finding("DEP003", "gunicorn", "policyengine_core/asgi.py"),
                ],
                set(),
                _rule(_start_script_exception("gunicorn")),
            )
        self.assertEqual(
            [violation.message for violation in violations],
            [
                (
                    "gunicorn is imported in policyengine_core/asgi.py:3, but is "
                    "installed only as a dependency of another package"
                )
            ],
        )

    def test_exception_whose_file_no_longer_names_the_package_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = _root_with_start_script(directory, "exec hypercorn app\n")
            violations = compare(
                root,
                [_finding("DEP002", "gunicorn")],
                set(),
                _rule(_start_script_exception("gunicorn")),
            )
        self.assertEqual(
            [violation.message for violation in violations],
            [
                (
                    "gunicorn is declared in pyproject.toml, but policyengine_core "
                    "never imports it"
                ),
                (
                    "exception for docker/start.sh: no line of code in the file "
                    "names gunicorn"
                ),
            ],
        )

    def test_a_comment_naming_the_package_does_not_count(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = _root_with_start_script(
                directory,
                "# gunicorn used to run the app\n  # gunicorn\nexec hypercorn\n",
            )
            violations = compare(
                root,
                [_finding("DEP002", "gunicorn")],
                set(),
                _rule(_start_script_exception("gunicorn")),
            )
        self.assertEqual(
            [violation.message for violation in violations][1:],
            [
                (
                    "exception for docker/start.sh: no line of code in the file "
                    "names gunicorn"
                )
            ],
        )

    def test_exception_for_a_package_deptry_no_longer_reports_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = _root_with_start_script(directory, "exec gunicorn app\n")
            violations = compare(
                root, [], set(), _rule(_start_script_exception("gunicorn"))
            )
        self.assertEqual(
            [violation.message for violation in violations],
            [
                (
                    "exception for docker/start.sh no longer applies: deptry "
                    "doesn't report gunicorn as unused"
                )
            ],
        )

    def test_an_exception_with_an_empty_match_or_category_fails(self) -> None:
        """Core's registry loader gives an empty string for a missing field."""
        exceptions = (
            RuleException(path="docker/start.sh", reason="Runs it.", expires=date.max),
            RuleException(
                path="docker/start.sh",
                reason="Runs it.",
                expires=date.max,
                match="gunicorn",
                category="pinned-tool",
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = _root_with_start_script(directory, "exec gunicorn app\n")
            violations = compare(root, [], set(), _rule(*exceptions))
        self.assertEqual(
            _messages(violations),
            [
                "exception for docker/start.sh has no match naming the package",
                (
                    "exception for docker/start.sh has no category; this rule allows "
                    f"only '{NOT_IMPORTED}'"
                ),
                (
                    "exception for docker/start.sh has category 'pinned-tool'; this "
                    f"rule allows only '{NOT_IMPORTED}'"
                ),
            ],
        )


class TestExceptionPaths(unittest.TestCase):
    """An exception names, by its exact path, one file core runs from."""

    def _messages_for(self, path: str, files: tuple[str, ...] = ()) -> list[str]:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for listed in files:
                _write(root, listed, "openai --serve\n")
            violations = compare(
                root,
                [_finding("DEP002", "openai")],
                set(),
                _rule(_exception_at(path)),
            )
            return [violation.message for violation in violations]

    def test_a_glob_or_an_unnormalized_path_fails(self) -> None:
        for path in ("*.sh", "start.s[h]", "./start.sh", "/etc/start.sh"):
            with self.subTest(path=path):
                self.assertEqual(
                    self._messages_for(path, ("start.sh",))[1:],
                    [
                        (
                            f"exception for {path} must name one file by its exact "
                            "path from the repository root"
                        )
                    ],
                )

    def test_a_file_core_does_not_run_from_fails(self) -> None:
        for path in (
            "pyproject.toml",
            "uv.lock",
            "rules/registry.toml",
            "rules/baselines/deptry.txt",
            "docs/generated/rules.md",
            "changelog.d/4175.added.md",
            "tests/unit/test_server.py",
            "scripts/serve.py",
        ):
            with self.subTest(path=path):
                self.assertEqual(
                    self._messages_for(path, (path,))[1:],
                    [
                        (
                            f"exception for {path} names a file core doesn't run from: "
                            "it must be a shell script, a Dockerfile or a module in "
                            "policyengine_core"
                        )
                    ],
                )

    def test_a_script_a_dockerfile_or_a_package_module_covers_the_finding(
        self,
    ) -> None:
        for path in (
            "docker/start.sh",
            "docker/Dockerfile",
            "policyengine_core/data/dataset.py",
        ):
            with self.subTest(path=path):
                self.assertEqual(self._messages_for(path, (path,)), [])

    def test_a_missing_file_fails(self) -> None:
        self.assertEqual(
            self._messages_for("docker/start.sh")[1:],
            ["exception for docker/start.sh: the file doesn't exist"],
        )


class TestSettings(unittest.TestCase):
    """pyproject.toml's [tool.deptry] holds only the settings the rule requires."""

    def _settings_violations(self, pyproject_text: str) -> list[Violation]:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "pyproject.toml").write_text(pyproject_text)
            return settings_violations(root, RULE_ID)

    def _violations_for(self, pyproject_text: str) -> list[str]:
        return _messages(self._settings_violations(pyproject_text))

    def test_required_settings_pass(self) -> None:
        self.assertEqual(self._violations_for(REQUIRED_TABLE), [])
        self.assertEqual(
            REQUIRED_SETTINGS,
            {
                "known_first_party": ["policyengine_core"],
                "optional_dependencies_dev_groups": ["dev"],
            },
        )

    def test_an_ignore_setting_fails(self) -> None:
        messages = self._violations_for(
            REQUIRED_TABLE + "[tool.deptry.per_rule_ignores]\nDEP003 = ['numpy']\n"
        )
        self.assertEqual(
            messages,
            ["pyproject.toml's [tool.deptry] sets per_rule_ignores"],
        )

    def test_the_fix_does_not_suggest_a_baseline(self) -> None:
        """The registry guard refuses a baseline on an enforced rule, as core's is."""
        violation = _only(
            self._settings_violations(
                REQUIRED_TABLE + "[tool.deptry.per_rule_ignores]\nDEP003 = ['numpy']\n"
            )
        )
        self.assertNotIn("baseline", violation.fix)
        self.assertIn(f"{NOT_IMPORTED} exception", violation.fix)

    def test_a_changed_setting_fails(self) -> None:
        messages = self._violations_for(
            "[tool.deptry]\nknown_first_party = ['policyengine_core', 'scripts']\n"
            "optional_dependencies_dev_groups = ['dev']\n"
        )
        self.assertEqual(
            messages,
            [
                (
                    "pyproject.toml's [tool.deptry] sets known_first_party to "
                    "['policyengine_core', 'scripts'], not ['policyengine_core']"
                )
            ],
        )

    def test_a_missing_table_fails(self) -> None:
        self.assertEqual(
            self._violations_for("[project]\nname = 'example'\n"),
            [
                "pyproject.toml's [tool.deptry] doesn't set known_first_party",
                (
                    "pyproject.toml's [tool.deptry] doesn't set "
                    "optional_dependencies_dev_groups"
                ),
            ],
        )

    def test_the_deprecated_name_for_the_dev_groups_fails(self) -> None:
        messages = self._violations_for(
            "[tool.deptry]\nknown_first_party = ['policyengine_core']\n"
            "pep621_dev_dependency_groups = ['dev']\n"
        )
        self.assertEqual(
            messages,
            [
                (
                    "pyproject.toml's [tool.deptry] doesn't set "
                    "optional_dependencies_dev_groups"
                ),
                "pyproject.toml's [tool.deptry] sets pep621_dev_dependency_groups",
            ],
        )

    def test_a_dependency_with_an_environment_marker_fails(self) -> None:
        violation = _only(
            self._settings_violations(
                '[project]\ndependencies = ["requests", '
                "\"python-dateutil; python_version < '3.12'\"]\n" + REQUIRED_TABLE
            )
        )
        self.assertEqual(
            violation.message,
            "pyproject.toml declares python-dateutil; python_version < '3.12' with "
            "an environment marker, which deptry ignores",
        )
        self.assertIn("several Python versions", violation.fix)
        self.assertNotIn("Cloud Run", violation.fix)

    def test_an_extra_that_is_not_a_dev_group_fails(self) -> None:
        violation = _only(
            self._settings_violations(
                "[project.optional-dependencies]\ndev = ['pytest']\n"
                "server = ['starlette']\n" + REQUIRED_TABLE
            )
        )
        self.assertEqual(
            violation.message,
            "pyproject.toml's [project.optional-dependencies] has the group server, "
            "which deptry counts as runtime dependencies",
        )
        self.assertIn("install core without extras", violation.fix)
        self.assertNotIn("Cloud Run", violation.fix)

    def test_the_optional_extras_pass(self) -> None:
        self.assertEqual(OPTIONAL_EXTRAS, ("gcs",))
        self.assertEqual(
            self._violations_for(
                "[project.optional-dependencies]\ndev = ['pytest']\n"
                "gcs = ['google-cloud-storage']\n" + REQUIRED_TABLE
            ),
            [],
        )

    def test_an_environment_marker_in_an_optional_extra_fails(self) -> None:
        self.assertEqual(
            self._violations_for(
                "[project.optional-dependencies]\n"
                "dev = [\"build; python_version < '3.12'\"]\n"
                "gcs = [\"google-cloud-storage; python_version < '3.12'\"]\n"
                + REQUIRED_TABLE
            ),
            [
                (
                    "pyproject.toml declares google-cloud-storage; python_version < "
                    "'3.12' with an environment marker, which deptry ignores"
                )
            ],
        )


class TestRule(unittest.TestCase):
    """The guard finds its rule by the quality guard's name, whatever its id."""

    def test_the_rule_is_found_by_its_guard_name(self) -> None:
        registry, _problems = load_text(
            _registry_text(rule_id="example.dependencies.another-id")
        )
        if registry is None:
            self.fail("the test registry doesn't load")
        rule = declared_dependencies_rule(registry)
        if rule is None:
            self.fail("the rule wasn't found by its guard's name")
        self.assertEqual(rule.id, "example.dependencies.another-id")
        violation = _only(compare(REPO_ROOT, [_finding("DEP002", "rq")], set(), rule))
        self.assertEqual(violation.rule_id, "example.dependencies.another-id")

    def test_a_registry_without_the_rule_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write(
                root,
                "rules/registry.toml",
                _registry_text(guard_name="another-guard"),
            )
            self.assertEqual(
                _messages(run_check(root)),
                [
                    (
                        "rules/registry.toml has no rule for the declared-dependencies "
                        "quality guard"
                    )
                ],
            )


class TestIgnoreComments(unittest.TestCase):
    """An inline deptry ignore comment in the package fails."""

    def test_each_inline_ignore_comment_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write(
                root,
                "policyengine_core/module.py",
                "import yaml  # deptry: ignore\n"
                "import numpy  #deptry:ignore[DEP003]\n"
                "import flask\n",
            )
            _write(
                root, "policyengine_core/notebook.ipynb", '"import x  # deptry: ignore"'
            )
            _write(root, "scripts/tool.py", "import yaml  # deptry: ignore\n")
            messages = [
                violation.message
                for violation in inline_ignore_violations(root, RULE_ID)
            ]
        self.assertEqual(
            messages,
            [
                "policyengine_core/module.py:1 has a deptry ignore comment",
                "policyengine_core/module.py:2 has a deptry ignore comment",
                "policyengine_core/notebook.ipynb:1 has a deptry ignore comment",
            ],
        )

    def test_the_fix_does_not_suggest_a_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _write(root, "policyengine_core/module.py", "import yaml  # deptry: ignore")
            violation = _only(inline_ignore_violations(root, RULE_ID))
        self.assertNotIn("baseline", violation.fix)
        self.assertIn(f"{NOT_IMPORTED} exception", violation.fix)

    def test_the_package_has_no_inline_ignore_comment(self) -> None:
        self.assertEqual(inline_ignore_violations(REPO_ROOT, RULE_ID), [])


class TestScannedFiles(unittest.TestCase):
    """Every tracked package file is scanned and parsed by deptry."""

    def test_reads_the_scanned_files_from_deptrys_log(self) -> None:
        log = (
            "Collecting Python files to scan...\n"
            "Python files to scan for imports:\n"
            "policyengine_core/a.py\n"
            "policyengine_core/sub/b.py\n"
            "\n"
            "Scanning 2 files...\n"
        )
        self.assertEqual(
            scanned_files_from_log(log),
            {"policyengine_core/a.py", "policyengine_core/sub/b.py"},
        )

    def test_a_log_without_the_scanned_files_is_an_error(self) -> None:
        with self.assertRaises(DeptryUnavailableError) as raised:
            scanned_files_from_log("Scanning 2 files...\n")
        self.assertIn("doesn't list the files it scanned", str(raised.exception))

    def test_a_tracked_file_deptry_did_not_scan_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _git(root, "init", "--quiet")
            _write(root, "policyengine_core/hidden.py", "import yaml\n")
            _write(root, "policyengine_core/module.py", "import flask\n")
            _git(root, "add", "policyengine_core")
            _write(root, "policyengine_core/untracked.py", "import yaml\n")
            messages = [
                violation.message
                for violation in unscanned_file_violations(
                    root, {"policyengine_core/module.py"}, RULE_ID
                )
            ]
        self.assertEqual(
            messages,
            [
                (
                    "policyengine_core/hidden.py is tracked, but deptry didn't scan "
                    "it, so its imports aren't checked"
                )
            ],
        )

    def test_an_ignore_file_that_hides_a_package_file_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = _accepted_copy(directory)
            _write(root, "policyengine_core/hidden.py", "import yaml\n")
            _git(root, "add", "policyengine_core/hidden.py")
            _write(root, ".ignore", "policyengine_core/hidden.py\n")
            run = run_deptry(root)
            messages = [
                violation.message
                for violation in unscanned_file_violations(
                    root, run.scanned_files, RULE_ID
                )
            ]
        self.assertEqual(run.findings, [])
        self.assertEqual(
            messages,
            [
                (
                    "policyengine_core/hidden.py is tracked, but deptry didn't scan "
                    "it, so its imports aren't checked"
                )
            ],
        )

    def test_an_ignore_file_listing_no_package_file_passes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = _accepted_copy(directory)
            _write(root, ".ignore", "uv.lock\ndocs/generated/\n")
            run = run_deptry(root)
            self.assertEqual(
                unscanned_file_violations(root, run.scanned_files, RULE_ID), []
            )

    def test_a_file_deptry_cannot_parse_fails(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = _accepted_copy(directory)
            _write(root, "policyengine_core/broken.py", "import yaml\ndef broken(:\n")
            run = run_deptry(root)
        self.assertEqual(run.unparsed_files, ("policyengine_core/broken.py",))
        self.assertEqual(
            [violation.message for violation in unparsed_file_violations(run, RULE_ID)],
            [
                (
                    "deptry couldn't parse policyengine_core/broken.py, so it didn't "
                    "check that file's imports"
                )
            ],
        )


class TestWorkflows(unittest.TestCase):
    """Every CI job that runs the guards can run deptry in the uv.lock environment."""

    def test_every_job_running_the_guards_has_uv_on_python_3_13(self) -> None:
        self.assertEqual(DEFAULT_UV_PYTHON, "3.13")
        guard_jobs = []
        for workflow in sorted((REPO_ROOT / ".github" / "workflows").glob("*.y*ml")):
            for job in workflow_jobs(workflow)[0].values():
                if "run_quality_guards.py" not in job.run_text:
                    continue
                guard_jobs.append(f"{workflow.name}:{job.id}")
                with self.subTest(job=f"{workflow.name}:{job.id}"):
                    self.assertTrue(
                        any(
                            uses.startswith("astral-sh/setup-uv@")
                            for uses in job.step_uses
                        )
                    )
                    # setup-uv's python-version input sets UV_PYTHON.
                    self.assertIn(
                        f'python-version: "{DEFAULT_UV_PYTHON}"',
                        _job_text(workflow.read_text(), job.id),
                    )
                    self.assertIn("uv sync --frozen --all-extras", job.run_text)
        self.assertEqual(guard_jobs, ["pr.yaml:rules"])

    def test_the_tools_in_the_rules_job_cannot_import_locked_packages(self) -> None:
        """The tools use only the standard library, and the job's .venv has more."""
        jobs, _problems = workflow_jobs(REPO_ROOT / ".github/workflows/pr.yaml")
        commands = [
            command.strip()
            for command in jobs["rules"].run_text.splitlines()
            if "uv run" in command
        ]
        self.assertEqual(len(commands), 3)
        for command in commands:
            with self.subTest(command=command):
                self.assertIn("uv run --isolated --no-project python", command)


class TestDeptryCommand(unittest.TestCase):
    """deptry runs with every extra installed, on the CI job's Python."""

    def _command_and_environment(
        self, environment: dict[str, str]
    ) -> tuple[list[str], dict[str, str]]:
        """Return what ``run_deptry`` passes to ``subprocess.run``."""
        no_report = subprocess.CompletedProcess(args=[], returncode=2, stderr="")
        with (
            mock.patch.dict(os.environ, environment),
            mock.patch(
                "scripts.rules.declared_dependencies.subprocess.run",
                return_value=no_report,
            ) as run,
        ):
            if "UV_PYTHON" not in environment:
                os.environ.pop("UV_PYTHON", None)
            with self.assertRaises(DeptryUnavailableError):
                run_deptry(FIXTURES / "accepted")
        return run.call_args.args[0], run.call_args.kwargs["env"]

    def test_every_extra_of_the_locked_environment_is_installed(self) -> None:
        command, _environment = self._command_and_environment({})
        self.assertEqual(command[1:4], ["run", "--frozen", "--all-extras"])

    def test_uv_python_decides_the_python_and_defaults_to_the_jobs(self) -> None:
        for environment, expected in (
            ({}, DEFAULT_UV_PYTHON),
            ({"UV_PYTHON": "3.14"}, "3.14"),
        ):
            with self.subTest(environment=environment):
                _command, passed = self._command_and_environment(environment)
                self.assertEqual(passed["UV_PYTHON"], expected)


class TestDeptryUnavailable(unittest.TestCase):
    """A deptry that cannot run is an error, never an empty set of findings."""

    def test_missing_uv_is_an_error(self) -> None:
        with (
            mock.patch("scripts.rules.declared_dependencies.shutil.which") as which,
            self.assertRaises(DeptryUnavailableError) as raised,
        ):
            which.return_value = None
            run_deptry(FIXTURES / "accepted")
        self.assertIn("uv is not installed", str(raised.exception))

    def test_deptry_that_writes_no_report_is_an_error(self) -> None:
        failed_run = subprocess.CompletedProcess(
            args=["uv"], returncode=2, stdout="", stderr="error: no such option\n"
        )
        with (
            mock.patch(
                "scripts.rules.declared_dependencies.subprocess.run",
                return_value=failed_run,
            ),
            self.assertRaises(DeptryUnavailableError) as raised,
        ):
            run_deptry(FIXTURES / "accepted")
        self.assertIn("exited with 2", str(raised.exception))
        self.assertIn("error: no such option", str(raised.exception))

    def test_the_guard_fails_when_deptry_cannot_run(self) -> None:
        with mock.patch(
            "scripts.rules.declared_dependencies.run_deptry",
            side_effect=DeptryUnavailableError("no uv here"),
        ):
            violation = _only(run_check(REPO_ROOT))
        self.assertEqual(violation.message, "deptry did not run: no uv here")
        self.assertIn("uv sync --frozen --all-extras", violation.fix)


class TestRepository(unittest.TestCase):
    """The repository has no deptry finding outside the baseline and exceptions."""

    def test_repository_has_no_violations(self) -> None:
        self.assertEqual([str(violation) for violation in run_check(REPO_ROOT)], [])


if __name__ == "__main__":
    unittest.main()
