"""The ``policyengine-core check-usage`` command.

It reads a package's files, without importing the package, and finds where they use
the installed core in a way that core doesn't support: its private names, assignments
onto its classes, modules and functions, and replacements of its classes' methods.
Given a folder, it prints every finding. With ``--base-ref`` it fails on the findings
that a change adds, for each package that the repository's registry includes.

Exit codes: 0 no finding, or none added; 1 at least one; 2 a usage error.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

from policyengine_core.tools._rules.baseline import BaseUnavailableError
from policyengine_core.tools._rules.check_command import (
    UsageError,
    add_root_argument,
    compare_includes,
)
from policyengine_core.tools._rules.include import PackageError
from policyengine_core.tools._usage_check.check import (
    CHECK,
    check_against_base,
    findings_by_kind,
)
from policyengine_core.tools._usage_check.core_names import CoreNames
from policyengine_core.tools._usage_check.package import Package

if TYPE_CHECKING:
    import argparse

NO_FINDING = 0
FINDINGS = 1
USAGE_ERROR = 2


def add_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add the command's options."""
    add_root_argument(parser)
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument(
        "folder",
        type=Path,
        nargs="?",
        help="print every finding in this package's folder, such as policyengine_us, "
        "without a registry",
    )
    what.add_argument(
        "--base-ref",
        metavar="REF",
        help="the git ref to compare each package in the registry with",
    )
    parser.add_argument(
        "--include-tests",
        action="store_true",
        help="with a folder, also check the package's tests: its tests folders, and "
        "its files named test_*.py and conftest.py",
    )
    return parser


def main(arguments: argparse.Namespace) -> int:
    """Run the command and return its exit code."""
    try:
        if arguments.folder is not None:
            return _print_findings(arguments.folder, tests=arguments.include_tests)
        return _compare(arguments)
    except (UsageError, PackageError, BaseUnavailableError, RecursionError) as error:
        sys.stderr.write(f"policyengine-core {CHECK}: {error}\n")
        return USAGE_ERROR


def _compare(arguments: argparse.Namespace) -> int:
    if arguments.include_tests:
        message = "--include-tests goes with a folder, not with --base-ref"
        raise UsageError(message)
    return compare_includes(
        arguments.root, arguments.base_ref, CHECK, check_against_base
    )


def _print_findings(folder: Path, *, tests: bool) -> int:
    """Print the findings under a heading for each kind, and return the exit code."""
    package = Package.read(folder, CoreNames.installed(), include_tests=tests)
    findings = findings_by_kind(package)
    sections = []
    for kind, found in findings.items():
        heading = f"{kind}: {len(found)} finding{'' if len(found) == 1 else 's'}"
        sections.append("\n".join([heading, *map(str, found)]))
    _write("\n\n".join(sections) + "\n")
    return FINDINGS if any(findings.values()) else NO_FINDING


def _write(text: str) -> None:
    """Print text, with an escape for a character that the output's encoding lacks."""
    encoding = sys.stdout.encoding or "utf-8"
    sys.stdout.write(text.encode(encoding, "backslashreplace").decode(encoding))
