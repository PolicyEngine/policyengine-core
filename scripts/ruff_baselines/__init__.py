"""Check Ruff's baselined rule families against their recorded findings.

Stub: the functions below return empty results until the check is built.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

GUARD_NAME = "ruff-baselines"


@dataclass(frozen=True)
class Family:
    """A Ruff rule family whose findings are listed in a baseline file."""

    rule_id: str
    prefix: str
    baseline: Path
    count: int


class RuffTables:
    """Ruff's tables of rules and linters, which map a rule code to its family."""

    def __init__(
        self,
        rules: Sequence[Mapping[str, object]],
        linters: Sequence[Mapping[str, object]],
    ) -> None:
        """Keep Ruff's rule and linter tables."""
        self.rules = rules
        self.linters = linters

    def family_of(self, code: str) -> str:
        """Return the prefix of the family that the rule ``code`` belongs to."""
        del code
        return ""


def compare(family: Family, listed: Counter[str], found: Counter[str]) -> list[str]:
    """Return the differences between a family's listed and found findings."""
    del family, listed, found
    return []


def ignore_problems(
    ignores: Sequence[str],
    baselined_prefixes: Sequence[str],
    tables: RuffTables,
) -> list[str]:
    """Return problems with the whole families that Ruff's ignore list holds."""
    del ignores, baselined_prefixes, tables
    return []


def single_rule_ignores(ignores: Sequence[str], tables: RuffTables) -> list[str]:
    """Return the ignore entries that aren't whole families."""
    del ignores, tables
    return []


def version_problems(root: Path, running_version: str) -> list[str]:
    """Return problems with the Ruff versions that run and that CI names."""
    del root, running_version
    return []


def write_baseline_files(
    root: Path,
    families: Sequence[Family],
    findings: Mapping[str, Counter[str]],
    ruff_version: str,
    tables: RuffTables,
) -> list[str]:
    """Rewrite each family's baseline file and registry count from ``findings``."""
    del root, families, findings, ruff_version, tables
    return []


def run_check(root: Path, ruff: str) -> list[str]:
    """Run the whole check on the repository at ``root`` with the Ruff at ``ruff``."""
    del root, ruff
    return []
