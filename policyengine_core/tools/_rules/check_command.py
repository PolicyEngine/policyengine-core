"""What the commands of core's shared checks have in common.

``check-formulas`` and ``check-usage`` each compare the packages that a repository's
registry includes with the base branch.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from policyengine_core.tools._rules.command import print_result
from policyengine_core.tools._rules.load import (
    REGISTRY_PATH,
    find_root,
    load_registry,
)

if TYPE_CHECKING:
    import argparse
    from collections.abc import Callable

    from policyengine_core.tools._rules.model import Include, Violation


class UsageError(Exception):
    """A command can't run on what it was given."""


def add_root_argument(parser: argparse.ArgumentParser) -> None:
    """Add the option that names the repository's folder."""
    parser.add_argument(
        "--root",
        type=Path,
        metavar="FOLDER",
        help=f"the repository's folder, with --base-ref (default: the one that holds "
        f"{REGISTRY_PATH}, looked for from the current folder upwards)",
    )


def compare_includes(
    named_root: Path | None,
    base_ref: str,
    check: str,
    check_against_base: Callable[
        [Path, Include, str], tuple[list[Violation], list[str]]
    ],
) -> int:
    """Compare each package that includes a check's rules, and return the exit code."""
    root = _repository(named_root)
    registry, violations = load_registry(root)
    if registry is None or violations:
        return print_result(violations)
    includes = [each for each in registry.includes if each.check == check]
    if not includes:
        message = f"{root / REGISTRY_PATH} includes no rule of {check}"
        raise UsageError(message)
    notes: list[str] = []
    for include in includes:
        added, counts = check_against_base(root, include, base_ref)
        violations += added
        notes += counts
    return print_result(violations, notes)


def _repository(named: Path | None) -> Path:
    root = find_root(Path.cwd()) if named is None else named.resolve()
    if root is None or not (root / REGISTRY_PATH).is_file():
        message = f"no {REGISTRY_PATH} in {root or Path.cwd()}"
        raise UsageError(message)
    return root
