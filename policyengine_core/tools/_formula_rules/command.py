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
from policyengine_core.tools._rules.check_command import (
    UsageError,
    add_root_argument,
    compare_includes,
)

if TYPE_CHECKING:
    import argparse

NO_VIOLATION = 0
USAGE_ERROR = 2


def add_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add the command's options."""
    add_root_argument(parser)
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
        return compare_includes(
            arguments.root, arguments.base_ref, CHECK, check_against_base
        )
    except (UsageError, PackageError, BaseUnavailableError) as error:
        sys.stderr.write(f"policyengine-core {CHECK}: {error}\n")
        return USAGE_ERROR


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
