"""The ``policyengine-core check-formulas`` command.

It reads a country package's source text, without importing the package, and finds
what its formulas do that core's shared formula rules refuse. With ``--base-ref`` it
fails when a rule has more findings than in the base branch, for each package that the
repository's registry includes. With ``--package`` it prints every finding.

Exit codes: 0 no rule has more findings, or ``--package``; 1 one has; 2 a usage error.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

from policyengine_core.tools._formula_rules.check import (
    CHECK,
    check_against_base,
    check_package,
)
from policyengine_core.tools._formula_rules.modules import PackageError
from policyengine_core.tools._formula_rules.rules import RULES
from policyengine_core.tools._rules.baseline import BaseUnavailableError
from policyengine_core.tools._rules.command import print_result
from policyengine_core.tools._rules.load import (
    REGISTRY_PATH,
    find_root,
    load_registry,
)

if TYPE_CHECKING:
    import argparse

NO_VIOLATION = 0
USAGE_ERROR = 2


class UsageError(Exception):
    """The command can't run on what it was given."""


def add_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add the command's options."""
    parser.add_argument(
        "--root",
        type=Path,
        metavar="FOLDER",
        help=f"the repository's folder, with --base-ref (default: the one that holds "
        f"{REGISTRY_PATH}, looked for from the current folder upwards)",
    )
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument(
        "--base-ref",
        metavar="REF",
        help="the git ref to compare each package in the registry with",
    )
    what.add_argument(
        "--package",
        type=Path,
        metavar="FOLDER",
        help="print every finding in this package's folder, without a registry",
    )
    return parser


def main(arguments: argparse.Namespace) -> int:
    """Run the command and return its exit code."""
    try:
        if arguments.package is not None:
            return _print_findings(arguments.package)
        return _compare(_root(arguments.root), arguments.base_ref)
    except (UsageError, PackageError, BaseUnavailableError) as error:
        sys.stderr.write(f"policyengine-core {CHECK}: {error}\n")
        return USAGE_ERROR


def _root(named: Path | None) -> Path:
    root = find_root(Path.cwd()) if named is None else named.resolve()
    if root is None or not (root / REGISTRY_PATH).is_file():
        message = f"no {REGISTRY_PATH} in {root or Path.cwd()}"
        raise UsageError(message)
    return root


def _print_findings(folder: Path) -> int:
    path = folder.name if folder.is_absolute() else folder.as_posix()
    findings = check_package(folder.resolve(), path)
    counts = Counter(finding.rule for finding in findings)
    lines = [f"{finding.rule}: {finding}" for finding in findings]
    lines += [
        f"{rule}: {counts[rule]} finding{'' if counts[rule] == 1 else 's'}"
        for rule in RULES
    ]
    sys.stdout.write("\n".join(lines) + "\n")
    return NO_VIOLATION


def _compare(root: Path, base_ref: str) -> int:
    registry, violations = load_registry(root)
    if registry is None or violations:
        return print_result(violations)
    includes = [each for each in registry.includes if each.check == CHECK]
    if not includes:
        message = f"{root / REGISTRY_PATH} includes no rule of {CHECK}"
        raise UsageError(message)
    notes: list[str] = []
    for include in includes:
        added, counts = check_against_base(root, include, base_ref)
        violations += added
        notes += counts
    return print_result(violations, notes)
