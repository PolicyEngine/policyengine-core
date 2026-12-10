"""The suppressions quality guard: every noqa and type: ignore is explained.

Placeholder with the guard's interface; the check itself follows in the next
commit.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

    from scripts.rules.model import Registry, Rule, Violation

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECK_NAME = "suppressions"
SEPARATOR = " :: "


@dataclass(frozen=True)
class Suppression:
    """A suppression comment that names no code, gives no reason, or both."""

    path: str
    line: int
    comment: str
    source_line: str
    missing: tuple[str, ...]

    @property
    def entry(self) -> str:
        """The suppression as a baseline entry: ``<path> :: <source line>``."""
        return f"{self.path}{SEPARATOR}{self.source_line.strip()}"


def comment_problems(comment: str) -> tuple[str, ...]:
    """Return what a comment's suppressions lack (not checked yet)."""
    del comment
    return ()


def unexplained_suppressions(path: str, text: str) -> list[Suppression]:
    """Return the suppressions that lack a code or reason (not checked yet)."""
    del path, text
    return []


def suppressions_rule(registry: Registry) -> Rule | None:
    """Return the rule this guard enforces (not looked up yet)."""
    del registry
    return None


def compare(
    found: Iterable[Suppression],
    baseline: Iterable[str],
    baseline_file: str | None,
    rule_id: str | None = None,
) -> list[Violation]:
    """Compare suppressions with the baseline (not checked yet)."""
    del found, baseline, baseline_file, rule_id
    return []


def run_check(root: Path = REPO_ROOT) -> list[Violation]:
    """Scan the repository (not checked yet)."""
    del root
    return []


def check() -> list[str]:
    """Adapter for scripts/run_quality_guards.py."""
    return [str(violation) for violation in run_check(REPO_ROOT)]
