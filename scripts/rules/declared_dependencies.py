"""The declared-dependencies quality guard, before it checks anything."""

from __future__ import annotations

import shutil  # noqa: F401  # the tests patch shutil.which here
import subprocess  # noqa: F401  # the tests patch subprocess.run here
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

    from scripts.rules.model import Registry, Rule, Violation

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECK_NAME = "declared-dependencies"
NOT_IMPORTED = "not-imported-package"
OPTIONAL_EXTRAS: tuple[str, ...] = ()
REQUIRED_SETTINGS: dict[str, list[str]] = {}
DEFAULT_UV_PYTHON = ""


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


@dataclass(frozen=True)
class DeptryRun:
    """What one deptry run reported, and which files it read."""

    findings: list[Finding]
    scanned_files: frozenset[str]
    unparsed_files: tuple[str, ...]


def scanned_files_from_log(log: str) -> frozenset[str]:  # noqa: ARG001  # stub
    """Return no file."""
    return frozenset()


def run_deptry(root: Path) -> DeptryRun:  # noqa: ARG001  # stub
    """Report nothing."""
    return DeptryRun([], frozenset(), ())


def settings_violations(root: Path, rule_id: str) -> list[Violation]:  # noqa: ARG001  # stub
    """Report nothing."""
    return []


def inline_ignore_violations(root: Path, rule_id: str) -> list[Violation]:  # noqa: ARG001  # stub
    """Report nothing."""
    return []


def unscanned_file_violations(
    root: Path,  # noqa: ARG001  # stub
    scanned: Iterable[str],  # noqa: ARG001  # stub
    rule_id: str,  # noqa: ARG001  # stub
) -> list[Violation]:
    """Report nothing."""
    return []


def unparsed_file_violations(run: DeptryRun, rule_id: str) -> list[Violation]:  # noqa: ARG001  # stub
    """Report nothing."""
    return []


def compare(
    root: Path,  # noqa: ARG001  # stub
    findings: Iterable[Finding],  # noqa: ARG001  # stub
    baseline: set[str],  # noqa: ARG001  # stub
    rule: Rule,  # noqa: ARG001  # stub
) -> list[Violation]:
    """Report nothing."""
    return []


def declared_dependencies_rule(registry: Registry) -> Rule | None:  # noqa: ARG001  # stub
    """Find no rule."""
    return None


def run_check(root: Path = REPO_ROOT) -> list[Violation]:  # noqa: ARG001  # stub
    """Report nothing."""
    return []


def check() -> list[str]:
    """Adapter for scripts/run_quality_guards.py."""
    return [str(violation) for violation in run_check(REPO_ROOT)]
