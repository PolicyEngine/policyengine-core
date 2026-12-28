"""The ``policyengine-core check-usage`` command.

It reads a package's files, without importing the package, and prints where they use
the installed core in a way that core doesn't support: its private names, assignments
onto its classes, modules and functions, replacements of its classes' methods, and the
names and import paths that it has deprecated.

Exit codes: 0 no finding; 1 at least one; 2 a usage error.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING

from policyengine_core.tools._usage_check.core_names import CoreNames
from policyengine_core.tools._usage_check.files import SourceError
from policyengine_core.tools._usage_check.package import Package
from policyengine_core.tools._usage_check.scan import (
    assignments,
    class_body_names,
    deprecated_calls,
    deprecated_names,
    deprecated_parameter_keys,
    import_paths,
    imports,
    modules_of_core,
    overrides,
    private_names,
    star_import_names,
)

if TYPE_CHECKING:
    import argparse

NO_FINDING = 0
FINDINGS = 1
USAGE_ERROR = 2
# Each heading, with the functions that find what is printed under it.
KINDS = {
    "private-names": (imports, private_names),
    "assignments": (assignments,),
    "overrides": (overrides,),
    "deprecated": (
        deprecated_names,
        class_body_names,
        star_import_names,
        deprecated_calls,
        deprecated_parameter_keys,
        import_paths,
        modules_of_core,
    ),
}


def add_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add the command's options."""
    parser.add_argument(
        "folder",
        type=Path,
        help="the folder of the package to check, such as policyengine_us",
    )
    parser.add_argument(
        "--include-tests",
        action="store_true",
        help="also check the package's tests: its tests folders, and its files named "
        "test_*.py and conftest.py",
    )
    return parser


def main(arguments: argparse.Namespace) -> int:
    """Print the findings under a heading for each kind, and return the exit code."""
    try:
        package = Package.read(
            arguments.folder,
            CoreNames.installed(),
            include_tests=arguments.include_tests,
        )
        findings = {
            kind: sorted(found for find in finders for found in find(package))
            for kind, finders in KINDS.items()
        }
    except (SourceError, RecursionError) as error:
        sys.stderr.write(f"policyengine-core check-usage: {error}\n")
        return USAGE_ERROR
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
