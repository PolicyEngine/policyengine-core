"""``[[include]]``: rules core declares, included by name in a registry.

An include names a package, one of core's shared checks and the rules of that
check that apply to the package. The guard calls ``validate_includes``, which
checks that what the table names exists and that a CI job runs the check.

The check itself calls ``scan_against_base``, which scans the package twice, as
it is and as it was in the base branch (``base_files``). ``compare_with_base``
then fails on the findings that were added. So a finding the base branch already
has never fails a pull request, and no file has to list those findings. A
registry accepts a finding for good with an ``[[include.exception]]`` row, but
not a new finding of a rule whose list only shrinks (``only_shrinks``).
"""

from __future__ import annotations

import ast
import gc
import json
import subprocess
import tarfile
import tempfile
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple, TypeVar

from policyengine_core.tools._rules import shared
from policyengine_core.tools._rules.baseline import BaseUnavailableError
from policyengine_core.tools._rules.load import REGISTRY_PATH, load_registry
from policyengine_core.tools._rules.model import (
    Include,
    IncludeException,
    Registry,
    Violation,
    normalized_package,
)
from policyengine_core.tools._rules.resolve import job_for

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

INCLUDE = "include"
# The reason a suggested row holds until its author writes one.
REASON_TO_WRITE = "<why this finding may stay>"


class PackageError(Exception):
    """A package's folder is missing, or a check can't read one of its files."""


class NoFilesError(PackageError):
    """A package's folder holds no file that a check reads."""


@dataclass(frozen=True)
class Finding:
    """An expression in the package that breaks an included rule.

    ``path`` is the file's path from the repository's root, with ``/``.
    ``function`` is the dotted name of the function or class that holds the
    expression, such as ``income_tax.formula``, or empty outside any.
    """

    rule: str
    path: str
    function: str
    expression: str
    # What to use instead, where the check can tell. It isn't part of what a row names.
    instead: str = field(default="", compare=False)

    def __str__(self) -> str:
        """Format as ``path, in function: expression``."""
        return _site(self.path, self.function, self.expression)


def _site(path: str, function: str, expression: str) -> str:
    where = f"{path}, in {function}" if function else path
    return f"{where}: {expression}"


# --- checking the tables ----------------------------------------------------


def validate_includes(
    registry: Registry, root: Path
) -> tuple[list[Violation], list[str]]:
    """Check that what each ``[[include]]`` names exists; return (violations, notes).

    A rule of the same check that the registry leaves out is only a note: a
    later core may add one, and that must not fail the repository's checks.
    """
    violations: list[Violation] = []
    notes: list[str] = []
    own_rules = {rule.id for rule in registry.rules}
    included: set[tuple[str, str]] = set()
    for include in registry.includes:
        package = normalized_package(include.package)
        if (package, include.check) in included:
            violations.append(
                Violation(
                    include.check,
                    INCLUDE,
                    f"{include.check} is included twice for {package}",
                    "list all its rules in one [[include]]",
                )
            )
        included.add((package, include.check))
        rule_violations, rule_notes = _validate_rules(include, own_rules)
        violations += rule_violations
        notes += rule_notes
        if not _is_folder(root, package):
            violations.append(
                Violation(
                    include.check,
                    INCLUDE,
                    f"package folder {include.package} does not exist",
                    "name the folder that the check reads, from the repository's root",
                )
            )
        violations += _validate_ci(include, root)
        violations += _validate_exceptions(include, root)
    return violations, notes


def _is_folder(root: Path, package: str) -> bool:
    """Whether ``package`` is a folder of the repository at ``root``."""
    return _is_inside(package, ".") and (root / package).is_dir()


def _is_inside(path: str, folder: str) -> bool:
    """Whether a normalized relative path is ``folder`` or under it."""
    pure = PurePosixPath(path)
    return (
        not Path(path).is_absolute()
        and ".." not in pure.parts
        and pure.is_relative_to(folder)
    )


def _validate_rules(
    include: Include, own_rules: set[str]
) -> tuple[list[Violation], list[str]]:
    """Check that core has the check and each rule; return (violations, notes)."""
    shared_rules = shared.load_shared_rules()
    if shared_rules.check(include.check) is None:
        known = [check.id for check in shared_rules.checks]
        return [
            Violation(
                include.check,
                INCLUDE,
                f"the installed core has no shared check '{include.check}'",
                f"use one of {known}, or install a core that has it"
                if known
                else "install a core that has it",
            )
        ], []
    available = shared_rules.rules_of(include.check)
    violations = []
    for rule_id, times in Counter(include.rules).items():
        if rule_id not in available:
            violations.append(
                Violation(
                    include.check,
                    INCLUDE,
                    f"{include.check} has no rule '{rule_id}' in the installed core",
                    f"use {sorted(available)}, or install a core that has it",
                )
            )
        if times > 1:
            violations.append(
                Violation(
                    include.check,
                    INCLUDE,
                    f"the include for {include.package} names '{rule_id}' twice",
                    "name it once",
                )
            )
        if rule_id in own_rules:
            violations.append(
                Violation(
                    rule_id,
                    INCLUDE,
                    "this registry has a rule of its own with that id",
                    "remove that [[rule]], or don't include core's",
                )
            )
    notes = [
        f"{include.check} for {include.package} doesn't include {rule.id}: "
        f"{rule.statement}"
        for rule in available.values()
        if rule.id not in include.rules
    ]
    return violations, notes


def _validate_ci(include: Include, root: Path) -> list[Violation]:
    """Check that at least one CI job is named, and that each runs its invocation.

    Whether the invocation runs the check is the registry's to say: it may be a
    script or a make target that does.
    """
    if not include.ci:
        shared_check = shared.load_shared_rules().check(include.check)
        command = shared_check.command if shared_check else include.check
        return [
            Violation(
                include.check,
                INCLUDE,
                f"the include for {include.package} names no job, so no CI job runs it",
                f"add [[include.ci]] with the job that runs '{command}'",
            )
        ]
    violations = []
    for ref in include.ci:
        _, problems = job_for(include.check, ref, root, INCLUDE, "include.ci")
        violations += problems
    return violations


def _validate_exceptions(include: Include, root: Path) -> list[Violation]:
    """Check that each row's rule is included and that its file and function exist."""
    package = normalized_package(include.package)
    violations = []
    for exception in include.exceptions:
        if exception.rule not in include.rules:
            violations.append(
                Violation(
                    include.check,
                    INCLUDE,
                    f"an exception names '{exception.rule}', which this table "
                    "doesn't include",
                    f"use one of {list(include.rules)}, or remove the row",
                )
            )
        if exception.reason == REASON_TO_WRITE:
            violations.append(
                Violation(
                    exception.rule,
                    INCLUDE,
                    f"the exception for {_exception_site(exception)} has no reason yet",
                    "write why the finding may stay",
                )
            )
        problem = _place_problem(exception, package, root)
        if problem:
            violations.append(
                Violation(
                    exception.rule,
                    INCLUDE,
                    f"an exception names a place that isn't there: {problem}",
                    "correct the row, or remove it",
                )
            )
    return violations


def _place_problem(exception: IncludeException, package: str, root: Path) -> str | None:
    """Describe what is wrong with a row's path or function, or return None."""
    path = normalized_package(exception.path)
    if not _is_inside(path, package):
        return f"{exception.path} is not in {package}"
    file = root / path
    if not file.is_file():
        return f"{exception.path} does not exist"
    if not exception.function or file.suffix != ".py":
        # In a parameter file, it is the key that holds the finding.
        return None
    try:
        names = set(_definitions(ast.parse(file.read_bytes())))
    except (SyntaxError, ValueError):
        return f"{exception.path} doesn't parse"
    if exception.function not in names:
        return f"{exception.path} has no function '{exception.function}'"
    return None


def _definitions(
    node: ast.AST, prefix: str = "", *, in_class: bool = False
) -> Iterator[str]:
    """Yield the dotted name of every function and class under ``node``.

    A name that a class's body assigns counts too, since it can be a method, as in
    ``__int__ = __float__ = refuse``.
    """
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield prefix + child.name
            is_class = isinstance(child, ast.ClassDef)
            yield from _definitions(child, f"{prefix}{child.name}.", in_class=is_class)
        elif isinstance(child, ast.Name):
            if in_class and isinstance(child.ctx, ast.Store):
                yield prefix + child.id
        else:
            yield from _definitions(child, prefix, in_class=in_class)


# --- comparing findings with the base branch ---------------------------------


# A finding, or a row that accepts one: both have the path of a file.
_Located = TypeVar("_Located", Finding, IncludeException)


@dataclass(frozen=True)
class PackageScan:
    """How a check finds what breaks its rules in a package."""

    # Returns the findings, given a repository's folder and the package's path in it.
    find: Callable[[Path, str], Iterable[Finding]]
    # The folder around the package that is read, if that is more than the package.
    folder: str | None = None
    # The ending of each kind of file that is read, with what to call such a file.
    file_types: Mapping[str, str] = MappingProxyType({".py": "Python"})


def scan_against_base(
    root: Path, include: Include, base_ref: str, scan: PackageScan
) -> tuple[list[Violation], list[str]]:
    """Return the violations that a change adds to a package, and notes for its reader.

    The package is scanned in ``root``, and in a copy of it as it was where the change
    left ``base_ref``. Nothing is scanned when the change touches neither a file that
    the check reads nor the registry. Nothing is compared when a file doesn't parse in
    the base branch, so that a change can repair it.
    """
    package = normalized_package(include.package)
    if not (root / package).is_dir():
        message = f"{REGISTRY_PATH} includes {package}, but {package} isn't a folder"
        raise PackageError(message)
    folder = scan.folder or package
    patterns = [f":(glob){folder}/**/*{ending}" for ending in scan.file_types]
    if not changed_files(root, base_ref, *patterns, str(REGISTRY_PATH)):
        names = " or ".join(dict.fromkeys(scan.file_types.values()))
        note = f"no {names} file of {folder} and no exception has changed"
        return [], [f"{note} since {base_ref}, so nothing was scanned"]
    findings = _included(include, scan.find(root, package))
    # The first scan's syntax trees refer to each other: free them before the second.
    gc.collect()
    base_findings: list[Finding] = []
    with _package_before(root, include, base_ref, folder) as before:
        try:
            if before.package is not None:
                base_findings = _included(
                    include, scan.find(before.root, before.package)
                )
        except NoFilesError:
            # Without a file to check, the base branch has no finding.
            base_findings = []
        except PackageError as error:
            return [], [f"{error} in the base branch, so nothing was compared"]
    base_include = before.include
    if base_include is not None and before.package not in {None, package}:
        former = normalized_package(base_include.package)
        base_findings = _moved(base_findings, former, package)
        exceptions = tuple(_moved(base_include.exceptions, former, package))
        base_include = replace(base_include, exceptions=exceptions)
    return compare_with_base(include, findings, base_include, base_findings)


def _moved(located: Iterable[_Located], former: str, package: str) -> list[_Located]:
    """Return findings, or rows, with the paths that they have after a package moves."""
    moved = []
    for each in located:
        path = PurePosixPath(normalized_package(each.path))
        if path.is_relative_to(former):
            path = package / path.relative_to(former)
        moved.append(replace(each, path=path.as_posix()))
    return moved


class _PackageBefore(NamedTuple):
    """What the base branch has of a package that a registry includes."""

    # A copy of the base branch's files.
    root: Path
    # The package's path in it, or None when it isn't there.
    package: str | None
    # The base branch's own include of the package, if it has one.
    include: Include | None


@contextmanager
def _package_before(
    root: Path, include: Include, base_ref: str, folder: str
) -> Iterator[_PackageBefore]:
    """Find a package in the base branch, also when the change moves it.

    A package that isn't there has moved when it is the only one that the change adds to
    those that the registry includes for the check, and the change takes only one out.
    """
    package = normalized_package(include.package)
    with base_files(root, base_ref, folder) as base_folder:
        includes = _includes_by_package(base_folder, include.check)
        is_there = (base_folder / package).is_dir()
        now = _includes_by_package(root, include.check)
        taken_out = [each for each in includes if each not in now]
        added = [each for each in now if each not in includes]
        has_moved = not is_there and added == [package] and len(taken_out) == 1
        if not has_moved:
            here = package if is_there else None
            yield _PackageBefore(base_folder, here, includes.get(package))
            return
    # What was around the package may have moved too, so read all of its top folder.
    former = taken_out[0]
    top_folder = next(iter(PurePosixPath(former).parts), former)
    with base_files(root, base_ref, top_folder) as base_folder:
        yield _PackageBefore(base_folder, former, includes[former])


def _includes_by_package(root: Path, check: str) -> dict[str, Include]:
    """Return a registry's includes for a check, by the path of their package."""
    registry, _ = load_registry(root)
    return {
        normalized_package(each.package): each
        for each in (registry.includes if registry else ())
        if each.check == check
    }


def _included(include: Include, findings: Iterable[Finding]) -> list[Finding]:
    """Return the findings of the rules that a registry includes."""
    return [finding for finding in findings if finding.rule in include.rules]


def compare_with_base(
    include: Include,
    findings: Sequence[Finding],
    base_include: Include | None,
    base_findings: Sequence[Finding],
) -> tuple[list[Violation], list[str]]:
    """Fail each rule that has more findings than in the base branch.

    ``findings`` are the check's for ``include``'s rules in the working tree,
    and ``base_findings`` the same check's for the same rules in the base
    branch's files. Each side's own registry excepts findings on that side;
    ``base_include`` is None when the base branch has no such include. A
    finding of the base branch that ``include`` excepts isn't counted there
    either, so a new row for an old finding makes no room for a new finding.
    An exception that matches no finding fails too, unless the base branch
    already has the same one matching none there.

    A rule whose list only shrinks also fails when it has more findings than in
    the base branch before any is excepted, so no row accepts a new one.

    Return (violations, notes); the notes give each rule's count on both sides.
    """
    shared_rules = shared.load_shared_rules().rules_of(include.check)
    base_exceptions = base_include.exceptions if base_include else ()
    violations = _unused_exceptions(include, findings, base_exceptions, base_findings)
    notes = []
    remaining = _without_accepted(findings, include.exceptions)
    base_remaining = _without_accepted(
        base_findings, [*base_exceptions, *include.exceptions]
    )
    for rule_id in include.rules:
        head = [finding for finding in remaining if finding.rule == rule_id]
        base = [finding for finding in base_remaining if finding.rule == rule_id]
        notes.append(f"{rule_id}: {_counts(include, head, base)}, exceptions left out")
        refused: list[Finding] = []
        rule = shared_rules.get(rule_id)
        if rule is not None and rule.only_shrinks:
            every = [finding for finding in findings if finding.rule == rule_id]
            every_base = [each for each in base_findings if each.rule == rule_id]
            counts = _counts(include, every, every_base)
            notes.append(
                f"{rule_id}: {counts}, exceptions included. This list only shrinks"
            )
            refused = _added(every, every_base)
            violations.extend(
                Violation(
                    rule_id,
                    include.check,
                    f"{finding} is new. {_growth(include, every, every_base)}",
                    "take it out, because no exception accepts a new one. "
                    f"{rule.statement} {rule.guide} says what to use instead",
                )
                for finding in refused
            )
        violations.extend(
            Violation(
                rule_id,
                include.check,
                f"{finding} is {_change(finding, base_exceptions)}. "
                f"{_growth(include, head, base)}",
                f"{_correction(finding)}, or accept it by adding this "
                f"row to the [[include]] for {include.package} in {REGISTRY_PATH}",
                example=exception_row(finding),
            )
            for finding in _added(head, base)
            if finding not in refused
        )
    return violations, notes


def _correction(finding: Finding) -> str:
    """Say how to correct a finding, with what to use instead where that is known."""
    instead = f" ({finding.instead})" if finding.instead else ""
    return f"write it without breaking the rule{instead}"


def _counts(include: Include, head: Sequence[Finding], base: Sequence[Finding]) -> str:
    return f"{_count(head)} in {include.package}, {len(base)} in the base branch"


def _growth(include: Include, head: Sequence[Finding], base: Sequence[Finding]) -> str:
    counts = f"{_count(head)}, up from {len(base)} in the base branch"
    return f"{include.package} now has {counts}"


def _change(finding: Finding, base_exceptions: Sequence[IncludeException]) -> str:
    """Say why a finding counts now: it is new, or its row is gone."""
    excepted = any(_accepts(exception, finding) for exception in base_exceptions)
    return "no longer excepted" if excepted else "new"


def _count(findings: Sequence[Finding]) -> str:
    return f"{len(findings)} finding{'' if len(findings) == 1 else 's'}"


def _accepts(exception: IncludeException, finding: Finding) -> bool:
    """Whether a row accepts a finding; without a function it covers the file."""
    return (
        exception.rule == finding.rule
        and normalized_package(exception.path) == finding.path
        and exception.finding == finding.expression
        and exception.function in ("", finding.function)
    )


def _without_accepted(
    findings: Iterable[Finding], exceptions: Sequence[IncludeException]
) -> list[Finding]:
    return [
        finding
        for finding in findings
        if not any(_accepts(exception, finding) for exception in exceptions)
    ]


def _unused_exceptions(
    include: Include,
    findings: Sequence[Finding],
    base_exceptions: Sequence[IncludeException],
    base_findings: Sequence[Finding],
) -> list[Violation]:
    """Report each row that accepts nothing, unless the base branch has it unused."""
    unused_in_base = {
        _covered(exception) for exception in _unused(base_exceptions, base_findings)
    }
    return [
        Violation(
            exception.rule,
            include.check,
            f"the exception for {_exception_site(exception)} accepts no finding",
            f"remove the row from {REGISTRY_PATH}, or correct it",
        )
        for exception in _unused(include.exceptions, findings)
        if _covered(exception) not in unused_in_base
    ]


def _unused(
    exceptions: Iterable[IncludeException], findings: Sequence[Finding]
) -> list[IncludeException]:
    return [
        exception
        for exception in exceptions
        if not any(_accepts(exception, finding) for finding in findings)
    ]


def _covered(exception: IncludeException) -> tuple[str, str, str, str]:
    """Return what a row covers, whatever its reason."""
    path = normalized_package(exception.path)
    return exception.rule, path, exception.function, exception.finding


def _exception_site(exception: IncludeException) -> str:
    return _site(exception.path, exception.function, exception.finding)


def _added(head: Sequence[Finding], base: Sequence[Finding]) -> list[Finding]:
    """Return the findings the base branch doesn't have, in the order found.

    There are none unless ``head`` holds more findings than ``base``. A finding
    that only moved to another file, in a function of the same name, is one the
    base branch has. Each pass pairs one finding with one, so at least one is left.
    """
    if len(head) <= len(base):
        return []
    new = _unpaired(head, base, lambda finding: finding)
    gone = _unpaired(base, head, lambda finding: finding)
    return _unpaired(new, gone, lambda finding: (finding.function, finding.expression))


def _unpaired(
    findings: Iterable[Finding],
    others: Iterable[Finding],
    key: Callable[[Finding], object],
) -> list[Finding]:
    """Return ``findings`` less one for each of ``others`` with the same key."""
    available = Counter(key(finding) for finding in others)
    unpaired = []
    for finding in findings:
        if available[key(finding)] > 0:
            available[key(finding)] -= 1
        else:
            unpaired.append(finding)
    return unpaired


def exception_row(finding: Finding) -> str:
    """Return the registry row that would accept ``finding``."""
    values = {"rule": finding.rule, "path": finding.path}
    if finding.function:
        values["function"] = finding.function
    values |= {"finding": finding.expression, "reason": REASON_TO_WRITE}
    rows = [f"{key} = {_toml_string(value)}" for key, value in values.items()]
    return "\n".join(["[[include.exception]]", *rows])


def _toml_string(value: str) -> str:
    """Write a TOML basic string: JSON's escapes, and TOML's for DEL."""
    return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")


# --- the base branch's files --------------------------------------------------


@contextmanager
def base_files(root: Path, base_ref: str, package: str) -> Iterator[Path]:
    """Yield a temporary folder with the package and registry of the base branch.

    They are those of the commit where ``HEAD`` left ``base_ref``, so what
    others merged since doesn't count as this branch's change. What that
    commit doesn't have is missing from the folder too. Raise
    BaseUnavailableError when the two have no commit in common here.
    """
    commit = _merge_base(root, base_ref)
    with tempfile.TemporaryDirectory(prefix="rules-base-") as temporary:
        folder = Path(temporary) / "files"
        folder.mkdir()
        wanted = [normalized_package(package), str(REGISTRY_PATH)]
        listed = _git(root, "ls-tree", "-z", "--name-only", commit, "--", *wanted)
        paths = [path for path in listed.split("\0") if path]
        # Without a path, git archive would write the whole repository.
        if paths:
            archive = Path(temporary) / "files.tar"
            _git(root, "archive", f"--output={archive}", commit, "--", *paths)
            with tarfile.open(archive) as members:
                members.extractall(folder, filter="data")
        yield folder


def changed_files(root: Path, base_ref: str, *patterns: str) -> list[str]:
    """Return the files that differ from the base branch's, among git's ``patterns``.

    The base is the commit that ``base_files`` reads, and a file that git doesn't
    track yet counts as changed.
    """
    commit = _merge_base(root, base_ref)
    changed = _git(
        root, "diff", "--name-only", "--relative", "-z", commit, "--", *patterns
    )
    untracked = ["ls-files", "--others", "--exclude-standard", "-z", "--", *patterns]
    return [path for path in (changed + _git(root, *untracked)).split("\0") if path]


def _merge_base(root: Path, base_ref: str) -> str:
    try:
        return _git(root, "merge-base", "HEAD", base_ref).strip()
    except subprocess.CalledProcessError as error:
        message = f"HEAD and {base_ref} have no commit in common in this checkout"
        reason = error.stderr.strip()
        raise BaseUnavailableError(
            f"{message}: {reason}" if reason else message
        ) from error


def _git(root: Path, *arguments: str) -> str:
    """Run git in ``root`` and return its output."""
    return subprocess.run(
        ["git", *arguments],
        cwd=root,
        capture_output=True,
        encoding="utf-8",
        check=True,
    ).stdout
