"""The declared-dependencies quality guard: deptry's findings, ratcheted.

deptry reads ``[project]`` in pyproject.toml and the imports in
policyengine_core, in the repository's uv.lock environment, and reports:

- DEP001: an import whose top-level module no declared distribution provides;
- DEP002: a declared runtime dependency that the package never imports;
- DEP003: an imported module installed only as another package's dependency;
- DEP004: an import of a module declared only as a development dependency;
- DEP005: a standard-library module declared as a dependency.

A finding fails unless the rule has a baseline file that lists it, as
``<code> <module>``; core's rule has none. A baseline entry deptry no longer
reports fails too, so a baseline only shrinks. A declared package core loads by
name rather than by import (a command it runs, a plugin it names in a string)
is a ``[[rule.exception]]`` with ``category = "not-imported-package"``,
``match`` set to the package's name and ``path`` set to the file that loads it;
it covers only that package's DEP002 finding. ``path`` must be one file's exact
path from the repository root, and a file core runs from: a shell script, a
Dockerfile or a module in the package. The exception fails once no
line in the file other than a whole-line comment names the package, or once
deptry stops reporting it.

Tolerated findings live only in ``rules/``. So the guard also fails when
anything else would hide a finding from deptry:

- a ``[tool.deptry]`` table in pyproject.toml other than ``REQUIRED_SETTINGS``;
- a ``[project.optional-dependencies]`` group other than the dev groups and
  ``OPTIONAL_EXTRAS``, which deptry would count as runtime dependencies
  although the packages that depend on core install it without extras;
- an entry of ``[project].dependencies`` or of an ``OPTIONAL_EXTRAS`` group with
  an environment marker, which deptry ignores, so a package could be missing on
  one of the Python versions or platforms core supports;
- an inline ``# deptry: ignore`` comment in the package;
- a tracked package file deptry didn't scan (an ignore rule lists it: a
  ``.gitignore``, ``.git/info/exclude``, the global git excludes file, or an
  ``.ignore`` file here or in a parent directory), or one it couldn't parse.
  The guard reads the files deptry scanned from its verbose log.

The rule: docs/engineering/skills/dependencies.md#we-declare-what-we-import.
Standard library only; it runs deptry through ``uv run --frozen --all-extras``,
so uv first syncs .venv to uv.lock, on Python 3.13 unless ``UV_PYTHON`` says
otherwise.

Copied from PolicyEngine/policyengine-api at 76dfcbd5d153
(scripts/rules/declared_dependencies.py and
scripts/rules/tests/test_declared_dependencies.py), with these changes for
policyengine-core:

- the guard finds its rule by its enforcer, the quality guard named
  ``declared-dependencies`` (``declared_dependencies_rule``), as the emitter's
  guards do, rather than by API v1's rule id, which core's rule prefix doesn't
  allow. ``compare`` takes that rule in place of its baseline file and
  exceptions, and the other checks take its id;
- it checks ``policyengine_core``, on Python 3.13 by default, which is what the
  CI job that runs the guards uses;
- ``OPTIONAL_EXTRAS`` names the extras that hold an optional feature's packages.
  API v1 allows none. deptry runs with every extra installed, since it reads
  which modules a package provides from the installed package, and an
  environment marker in one of these extras fails as one in
  ``[project].dependencies`` does;
- the baseline is read with ``file_length.baseline_entries``, the emitter's
  name for API v1's ``baseline_paths``;
- an exception's ``match`` and ``category`` are missing when they are empty,
  which is how core's registry loader leaves them;
- the messages give core's reasons for refusing other extras and environment
  markers, not API v1's deployment. They say how to declare a package of an
  optional feature, what core loads by name, which files core runs from, and
  how to install the environment when deptry can't run;
- the proof's fixtures are in scripts/rules/tests/fixtures/declared_dependencies,
  not in rules/fixtures, and import packages core declares;
- the tests read core's workflow, which runs the tools directly rather than
  through make, and also check that the job's other tools run outside .venv, how
  deptry is run, and the changes above;
- strings joined across lines inside a list or tuple are in parentheses (Ruff's
  ISC004).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import tomllib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

from scripts.rules.file_length import baseline_entries
from scripts.rules.load import load_registry
from scripts.rules.model import Kind, Registry, Rule, RuleException, Violation

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECK_NAME = "declared-dependencies"
PACKAGE = "policyengine_core"
NOT_IMPORTED = "not-imported-package"
UNUSED = "DEP002"
DEV_GROUPS = ["dev"]
# The extras that each hold the packages of one optional feature, which core
# imports only when that feature is used: gcs, for gs:// dataset URLs.
OPTIONAL_EXTRAS = ("gcs",)
REQUIRED_SETTINGS = {
    "known_first_party": [PACKAGE],
    "optional_dependencies_dev_groups": DEV_GROUPS,
}
# deptry skips an import on a line with this comment (``# deptry: ignore`` or
# ``# deptry: ignore[DEP001,DEP003]``).
INLINE_IGNORE = re.compile(r"#\s*deptry\s*:\s*ignore", re.IGNORECASE)
SCANNED_SUFFIXES = (".py", ".ipynb")
# The files an exception may name: those core runs from. Any other file
# (pyproject.toml, uv.lock, the registry, docs, a changelog fragment) could
# mention a package without loading it.
SHELL_SCRIPT_SUFFIX = ".sh"
DOCKERFILE_NAME = "Dockerfile"
GLOB_CHARACTERS = frozenset("*?[")
# deptry's verbose log lists the files it scans after this line, one per line,
# and ends the list with a blank line.
SCANNED_FILES_HEADING = "Python files to scan for imports:"
UNPARSED_FILE = re.compile(
    r"^Warning: Skipping processing of (?P<path>.+?) because of the following error:",
    re.MULTILINE,
)
_HIDDEN_FIX = (
    "remove it and fix what deptry then reports; only a package core loads by name "
    f"may be tolerated, as a {NOT_IMPORTED} exception in rules/registry.toml"
)
# uv runs deptry on the Python of the CI job that runs the guards, unless
# UV_PYTHON says otherwise, so a run on a developer's computer reports what CI
# does.
DEFAULT_UV_PYTHON = "3.13"
DEPTRY_TIMEOUT_SECONDS = 600
STDERR_TAIL_LINES = 20

_DEPENDENCIES = (
    "[project].dependencies in pyproject.toml (or an optional feature's extra, if "
    "only that feature imports it)"
)
_DECLARE_FIX = (
    f"declare the distribution that provides it in {_DEPENDENCIES} and run uv "
    "lock, or remove the import"
)
_UNUSED_FIX = (
    "remove it from pyproject.toml and run uv lock, "
    "or move it to the dev extra if only tests or tools use it. A package core "
    "loads by name rather than by import (a command it runs, a plugin it names "
    "in a string) is a [[rule.exception]] on this rule with "
    f'category = "{NOT_IMPORTED}", match = the package\'s name and '
    "path = the file that loads it"
)
_TRANSITIVE_FIX = f"declare its distribution in {_DEPENDENCIES} and run uv lock"
_DEV_ONLY_FIX = (
    f"move it to {_DEPENDENCIES} and run uv lock, or stop importing it from {PACKAGE}"
)
_SKIPPED_FILE_FIX = (
    "find the rule that hides it (git check-ignore -v --no-index <path>, or an "
    ".ignore file in its directory or a parent directory) and remove it"
)
_STANDARD_LIBRARY_FIX = "remove it from pyproject.toml and run uv lock"
_UNKNOWN_FIX = "see https://deptry.com/rules-violations/ for what the code means"


class DeptryUnavailableError(Exception):
    """deptry could not run, or ran without writing its report and file list."""


@dataclass(frozen=True)
class Finding:
    """One problem deptry reported, at one place."""

    code: str
    module: str
    file: str
    line: int | None
    message: str

    @property
    def entry(self) -> str:
        """The finding as a baseline entry: ``<code> <module>``."""
        return f"{self.code} {self.module}"

    @property
    def location(self) -> str:
        """``file:line``, or just the file when deptry gives no line."""
        return self.file if self.line is None else f"{self.file}:{self.line}"


def _deptry_command(output: Path) -> list[str]:
    uv = shutil.which("uv")
    if uv is None:
        msg = "uv is not installed, so deptry cannot run in the uv.lock environment"
        raise DeptryUnavailableError(msg)
    return [
        uv,
        "run",
        "--frozen",
        # deptry reads which modules a package provides from the installed
        # package, so an optional extra's packages must be installed too.
        "--all-extras",
        "--project",
        str(REPO_ROOT),
        "deptry",
        PACKAGE,
        # The verbose log lists the files deptry scanned and those it skipped.
        "--verbose",
        "--json-output",
        str(output),
    ]


def _stderr_tail(stderr: str) -> str:
    return "\n".join(stderr.strip().splitlines()[-STDERR_TAIL_LINES:])


def _parse_report(report: object) -> list[Finding]:
    if not isinstance(report, list):
        msg = "deptry's JSON report is not a list"
        raise DeptryUnavailableError(msg)
    findings = []
    for item in report:
        try:
            findings.append(
                Finding(
                    code=item["error"]["code"],
                    module=item["module"],
                    file=item["location"]["file"],
                    line=item["location"]["line"],
                    message=item["error"]["message"],
                )
            )
        except (KeyError, TypeError) as error:
            msg = f"deptry's JSON report has an unexpected entry: {item!r}"
            raise DeptryUnavailableError(msg) from error
    return findings


def scanned_files_from_log(log: str) -> frozenset[str]:
    """Return the files deptry's verbose log says it scanned for imports.

    Raise DeptryUnavailableError when the log has no such list.
    """
    lines = log.splitlines()
    if SCANNED_FILES_HEADING not in lines:
        msg = "deptry's verbose log doesn't list the files it scanned"
        raise DeptryUnavailableError(msg)
    start = lines.index(SCANNED_FILES_HEADING) + 1
    scanned = []
    for line in lines[start:]:
        if not line.strip():
            break
        scanned.append(Path(line.strip()).as_posix())
    return frozenset(scanned)


@dataclass(frozen=True)
class DeptryRun:
    """What one deptry run reported, and which files it read."""

    findings: list[Finding]
    scanned_files: frozenset[str]
    unparsed_files: tuple[str, ...]


def run_deptry(root: Path) -> DeptryRun:
    """Run deptry on ``root``'s policyengine_core and return what it reports.

    deptry reads ``root``'s pyproject.toml and runs in this repository's
    uv.lock environment, which has every package a proof fixture imports.
    Raise DeptryUnavailableError when it cannot run, writes no report, or its
    log doesn't list the files it scanned.
    """
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "deptry.json"
        environment = {**os.environ}
        environment.setdefault("UV_PYTHON", DEFAULT_UV_PYTHON)
        try:
            completed = subprocess.run(
                _deptry_command(output),
                cwd=root,
                env=environment,
                capture_output=True,
                text=True,
                check=False,
                timeout=DEPTRY_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as error:
            msg = f"deptry did not finish within {DEPTRY_TIMEOUT_SECONDS} seconds"
            raise DeptryUnavailableError(msg) from error
        if not output.is_file():
            msg = (
                f"deptry exited with {completed.returncode} without writing its "
                f"report:\n{_stderr_tail(completed.stderr)}"
            )
            raise DeptryUnavailableError(msg)
        try:
            report = json.loads(output.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            msg = f"deptry's JSON report doesn't parse: {error}"
            raise DeptryUnavailableError(msg) from error
    unparsed = sorted(
        Path(match.group("path")).as_posix()
        for match in UNPARSED_FILE.finditer(completed.stderr)
    )
    return DeptryRun(
        findings=_parse_report(report),
        scanned_files=scanned_files_from_log(completed.stderr),
        unparsed_files=tuple(unparsed),
    )


def settings_violations(root: Path, rule_id: str) -> list[Violation]:
    """Report pyproject.toml settings that would change what deptry reports.

    ``[tool.deptry]`` must equal ``REQUIRED_SETTINGS``, and every
    ``[project.optional-dependencies]`` group must be a dev group or one of
    ``OPTIONAL_EXTRAS``.
    """
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    settings = pyproject.get("tool", {}).get("deptry", {})
    fix = (
        f"set [tool.deptry] in pyproject.toml to exactly {REQUIRED_SETTINGS}; "
        "only a package core loads by name may be tolerated, as a "
        f"{NOT_IMPORTED} exception in rules/registry.toml, not in a deptry setting"
    )
    violations = []
    for key, required in REQUIRED_SETTINGS.items():
        if key not in settings:
            message = f"pyproject.toml's [tool.deptry] doesn't set {key}"
        elif settings[key] != required:
            message = (
                f"pyproject.toml's [tool.deptry] sets {key} to {settings[key]}, "
                f"not {required}"
            )
        else:
            continue
        violations.append(Violation(rule_id, CHECK_NAME, message, fix))
    violations.extend(
        Violation(
            rule_id, CHECK_NAME, f"pyproject.toml's [tool.deptry] sets {key}", fix
        )
        for key in sorted(set(settings) - set(REQUIRED_SETTINGS))
    )
    project = pyproject.get("project", {})
    extras = project.get("optional-dependencies", {})
    requirements = [
        *project.get("dependencies", []),
        *(
            requirement
            for group in OPTIONAL_EXTRAS
            for requirement in extras.get(group, [])
        ),
    ]
    violations.extend(
        Violation(
            rule_id,
            CHECK_NAME,
            (
                f"pyproject.toml declares {requirement} with an environment "
                "marker, which deptry ignores"
            ),
            (
                "remove the marker: core supports several Python versions and "
                "platforms, and where the marker doesn't hold the package would "
                "be missing although core imports it"
            ),
        )
        for requirement in requirements
        if ";" in requirement
    )
    violations.extend(
        Violation(
            rule_id,
            CHECK_NAME,
            (
                "pyproject.toml's [project.optional-dependencies] has the group "
                f"{group}, which deptry counts as runtime dependencies"
            ),
            (
                "the country packages and policyengine.py install core without "
                "extras, so declare a runtime dependency in "
                "[project].dependencies; a group of development tools goes in "
                "DEV_GROUPS in scripts/rules/declared_dependencies.py and in "
                "optional_dependencies_dev_groups under [tool.deptry] in "
                "pyproject.toml, and a group of packages core imports only when "
                "an optional feature is used goes in OPTIONAL_EXTRAS in that "
                "module"
            ),
        )
        for group in sorted(set(extras) - set(DEV_GROUPS) - set(OPTIONAL_EXTRAS))
    )
    return violations


def _package_files(root: Path) -> list[Path]:
    """Return the files under ``root``'s package that deptry scans for imports."""
    package = root / PACKAGE
    return sorted(
        path
        for path in package.rglob("*")
        if path.is_file() and path.suffix in SCANNED_SUFFIXES
    )


def inline_ignore_violations(root: Path, rule_id: str) -> list[Violation]:
    """Report every inline ``# deptry: ignore`` comment in the package."""
    violations = []
    for path in _package_files(root):
        text = path.read_text(encoding="utf-8", errors="replace")
        violations.extend(
            Violation(
                rule_id,
                CHECK_NAME,
                (
                    f"{path.relative_to(root).as_posix()}:{number} has a deptry "
                    "ignore comment"
                ),
                _HIDDEN_FIX,
            )
            for number, line in enumerate(text.splitlines(), start=1)
            if INLINE_IGNORE.search(line)
        )
    return violations


def _tracked_package_files(root: Path) -> list[str]:
    """Return the package's tracked files that deptry should scan.

    A directory that isn't a git checkout (a proof fixture, a test's temporary
    tree) has every such file under the package counted.
    """
    if not (root / ".git").exists():
        return [path.relative_to(root).as_posix() for path in _package_files(root)]
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", PACKAGE],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\0")
    return sorted(
        path
        for path in listed
        if path.endswith(SCANNED_SUFFIXES) and (root / path).is_file()
    )


def unscanned_file_violations(
    root: Path, scanned: Iterable[str], rule_id: str
) -> list[Violation]:
    """Report tracked package files that deptry didn't scan.

    deptry's file walker skips what ``.gitignore``, ``.git/info/exclude``, the
    global git excludes file and ``.ignore`` files list. An untracked file
    deptry scanned or skipped is not reported.
    """
    scanned = set(scanned)
    return [
        Violation(
            rule_id,
            CHECK_NAME,
            (
                f"{path} is tracked, but deptry didn't scan it, so its imports "
                "aren't checked"
            ),
            _SKIPPED_FILE_FIX.replace("<path>", path),
        )
        for path in _tracked_package_files(root)
        if path not in scanned
    ]


def unparsed_file_violations(run: DeptryRun, rule_id: str) -> list[Violation]:
    """Report the files deptry skipped because it couldn't parse them."""
    return [
        Violation(
            rule_id,
            CHECK_NAME,
            f"deptry couldn't parse {path}, so it didn't check that file's imports",
            f"fix the error deptry reports for it (deptry {PACKAGE} prints it)",
        )
        for path in run.unparsed_files
    ]


def _where(findings: Sequence[Finding]) -> str:
    first = findings[0].location
    others = len(findings) - 1
    if others == 0:
        return first
    places = "place" if others == 1 else "places"
    return f"{first} and {others} other {places}"


def _finding_violation(findings: Sequence[Finding], rule_id: str) -> Violation:
    """Describe one ``<code> <module>`` finding, wherever deptry found it."""
    finding = findings[0]
    module = finding.module
    descriptions = {
        "DEP001": (
            (
                f"{module} is imported in {_where(findings)}, but no declared "
                "dependency provides it"
            ),
            _DECLARE_FIX,
        ),
        "DEP002": (
            f"{module} is declared in pyproject.toml, but {PACKAGE} never imports it",
            _UNUSED_FIX,
        ),
        "DEP003": (
            (
                f"{module} is imported in {_where(findings)}, but is installed only "
                "as a dependency of another package"
            ),
            _TRANSITIVE_FIX,
        ),
        "DEP004": (
            (
                f"{module} is imported in {_where(findings)}, but is declared only "
                "as a development dependency"
            ),
            _DEV_ONLY_FIX,
        ),
        "DEP005": (
            (
                f"{module} is declared in pyproject.toml, but is part of the "
                "standard library"
            ),
            _STANDARD_LIBRARY_FIX,
        ),
    }
    message, fix = descriptions.get(
        finding.code, (f"{finding.code}: {finding.message}", _UNKNOWN_FIX)
    )
    return Violation(rule_id, CHECK_NAME, message, fix)


def _exception_problems(root: Path, exception: RuleException) -> list[str]:
    """Return what makes ``exception`` unusable; empty when it can cover a finding."""
    where = f"exception for {exception.path}"
    problems = []
    if not exception.match:
        problems.append(f"{where} has no match naming the package")
    if not exception.category:
        problems.append(
            f"{where} has no category; this rule allows only '{NOT_IMPORTED}'"
        )
    elif exception.category != NOT_IMPORTED:
        problems.append(
            f"{where} has category '{exception.category}'; this rule allows only "
            f"'{NOT_IMPORTED}'"
        )
    if problems:
        return problems
    path = PurePosixPath(exception.path)
    if (
        GLOB_CHARACTERS & set(exception.path)
        or path.is_absolute()
        or path.as_posix() != exception.path
        or any(part in {".", ".."} for part in exception.path.split("/"))
    ):
        return [
            f"{where} must name one file by its exact path from the repository root"
        ]
    if not (
        path.suffix == SHELL_SCRIPT_SUFFIX
        or path.name == DOCKERFILE_NAME
        or (path.parts[0] == PACKAGE and path.suffix == ".py")
    ):
        return [
            (
                f"{where} names a file core doesn't run from: it must be a shell "
                f"script, a Dockerfile or a module in {PACKAGE}"
            )
        ]
    file = root / exception.path
    if not file.is_file():
        return [f"{where}: the file doesn't exist"]
    if not any(
        exception.match in line
        for line in file.read_text(encoding="utf-8", errors="replace").splitlines()
        if not line.lstrip().startswith("#")
    ):
        problems.append(f"{where}: no line of code in the file names {exception.match}")
    return problems


def _exception_fix(exception: RuleException, rule_id: str) -> str:
    return (
        f"correct or remove the [[rule.exception]] for {exception.path} on "
        f"{rule_id} in rules/registry.toml"
    )


def compare(
    root: Path,
    findings: Iterable[Finding],
    baseline: set[str],
    rule: Rule,
) -> list[Violation]:
    """Report findings no baseline entry or exception covers, and stale entries.

    ``baseline`` holds the entries of ``rule``'s baseline file, and ``root`` is
    where its exceptions' paths are read from.
    """
    grouped: dict[str, list[Finding]] = defaultdict(list)
    for finding in findings:
        grouped[finding.entry].append(finding)

    violations: list[Violation] = []
    covered: set[str] = set()
    exception_violations = []
    for exception in rule.exceptions:
        problems = _exception_problems(root, exception)
        if not problems and f"{UNUSED} {exception.match}" not in grouped:
            problems.append(
                f"exception for {exception.path} no longer applies: deptry "
                f"doesn't report {exception.match} as unused"
            )
        if not problems:
            covered.add(f"{UNUSED} {exception.match}")
        exception_violations.extend(
            Violation(rule.id, CHECK_NAME, problem, _exception_fix(exception, rule.id))
            for problem in problems
        )

    violations.extend(
        _finding_violation(grouped[entry], rule.id)
        for entry in sorted(grouped)
        if entry not in baseline and entry not in covered
    )
    baseline_file = rule.baseline.file if rule.baseline is not None else None
    violations.extend(
        Violation(
            rule.id,
            CHECK_NAME,
            f"baseline entry no longer applies: {entry}",
            f"remove it from {baseline_file} and lower the rule's baseline count",
        )
        for entry in sorted(baseline - set(grouped))
    )
    violations.extend(exception_violations)
    return violations


def declared_dependencies_rule(registry: Registry) -> Rule | None:
    """Return the rule this guard enforces, if the registry has one."""
    return next(
        (
            rule
            for rule in registry.rules
            if rule.enforcer.kind is Kind.QUALITY_GUARD
            and rule.enforcer.get("name") == CHECK_NAME
        ),
        None,
    )


def run_check(root: Path = REPO_ROOT) -> list[Violation]:
    """Load the rule from the registry under ``root`` and run deptry on it."""
    registry, violations = load_registry(root)
    if registry is None:
        return violations
    rule = declared_dependencies_rule(registry)
    if rule is None:
        return [
            Violation(
                None,
                CHECK_NAME,
                (
                    "rules/registry.toml has no rule for the "
                    "declared-dependencies quality guard"
                ),
                "register the rule",
            )
        ]
    violations = [
        *settings_violations(root, rule.id),
        *inline_ignore_violations(root, rule.id),
    ]
    try:
        run = run_deptry(root)
    except DeptryUnavailableError as error:
        return [
            *violations,
            Violation(
                rule.id,
                CHECK_NAME,
                f"deptry did not run: {error}",
                (
                    "install uv and the locked environment (uv sync --frozen "
                    "--all-extras), then run python scripts/run_quality_guards.py "
                    "again"
                ),
            ),
        ]
    return [
        *violations,
        *unscanned_file_violations(root, run.scanned_files, rule.id),
        *unparsed_file_violations(run, rule.id),
        *compare(root, run.findings, baseline_entries(root, rule), rule),
    ]


def check() -> list[str]:
    """Adapter for scripts/run_quality_guards.py."""
    return [str(violation) for violation in run_check(REPO_ROOT)]
