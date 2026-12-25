"""The ``policyengine-core check-formulas`` command.

It reads a country package's source text, without importing the package, and prints
what its formulas do that core's shared formula rules refuse.

Exit codes: 0 the package was read; 2 a usage error.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

from policyengine_core.tools._formula_rules.check import (
    CHECK,
    check_package,
)
from policyengine_core.tools._formula_rules.modules import PackageError
from policyengine_core.tools._formula_rules.rules import RULES

if TYPE_CHECKING:
    import argparse

NO_VIOLATION = 0
USAGE_ERROR = 2


def add_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add the command's options."""
    parser.add_argument(
        "--package",
        type=Path,
        required=True,
        metavar="FOLDER",
        help="print every finding in this package's folder",
    )
    return parser


def main(arguments: argparse.Namespace) -> int:
    """Run the command and return its exit code."""
    try:
        return _print_findings(arguments.package)
    except PackageError as error:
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
