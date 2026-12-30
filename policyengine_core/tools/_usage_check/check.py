"""Check how a package uses core against the shared usage rules."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from policyengine_core.tools._rules.include import (
    Finding,
    PackageScan,
    scan_against_base,
)
from policyengine_core.tools._rules.model import normalized_package
from policyengine_core.tools._usage_check.core_names import CoreNames
from policyengine_core.tools._usage_check.files import SourceError, outermost_package
from policyengine_core.tools._usage_check.package import PARAMETER_FILES, Package
from policyengine_core.tools._usage_check.scan import (
    MODULE_LEVEL,
    assignments,
    class_body_names,
    deprecated_calls,
    deprecated_names,
    deprecated_parameter_keys,
    import_paths,
    imports,
    internal_names,
    modules_of_core,
    overrides,
    private_names,
    star_import_names,
)

if TYPE_CHECKING:
    from policyengine_core.tools._rules.model import Include, Violation
    from policyengine_core.tools._usage_check import scan

CHECK = "check-usage"

# Each kind of finding, with the functions that find it.
KINDS = {
    "private-names": (imports, private_names),
    "core-internal": (internal_names,),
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
# The shared rule that each kind of finding breaks.
RULES = {
    "private-names": "core.usage.private-names",
    "core-internal": "core.usage.core-internal-names",
    "assignments": "core.usage.swapped-functions",
    "overrides": "core.usage.replaced-methods",
    "deprecated": "core.usage.deprecated-names",
}


def findings_by_kind(package: Package) -> dict[str, list[scan.Finding]]:
    """Return what a package does that core doesn't support, sorted in each kind."""
    return {
        kind: sorted(found for find in finders for found in find(package))
        for kind, finders in KINDS.items()
    }


def check_package(folder: Path, path: Path | None = None) -> list[Finding]:
    """Return every finding of the shared usage rules in a package, tests left out.

    ``path`` starts each finding's path, and is the folder's name when left out.
    """
    try:
        package = Package.read(
            folder, CoreNames.installed(), include_tests=False, printed_as=path
        )
        found = findings_by_kind(package)
    except RecursionError as error:
        message = f"following the names in {folder} passes Python's recursion limit"
        raise SourceError(message) from error
    return [
        Finding(
            rule,
            each.path,
            "" if each.function == MODULE_LEVEL else each.function,
            each.expression,
            # The record can write a replacement for the middle of a sentence.
            each.instead.rstrip(","),
        )
        for kind, rule in RULES.items()
        for each in found[kind]
    ]


def check_against_base(
    root: Path, include: Include, base_ref: str
) -> tuple[list[Violation], list[str]]:
    """Return the violations that a change adds to a package, and notes for its reader.

    Both versions of the package are compared with the core that is installed, so a
    newer core adds no violation.
    """
    package = normalized_package(include.package)

    def scan_package(repository: Path, folder: str) -> list[Finding]:
        return check_package(repository / folder, Path(folder))

    package_scan = PackageScan(
        scan_package,
        _package_around(root, package),
        {".py": "Python", **dict.fromkeys(PARAMETER_FILES, "parameter")},
    )
    return scan_against_base(root, include, base_ref, package_scan)


def _package_around(root: Path, folder: str) -> str:
    """Return the outermost package that a folder is in, which names are followed in."""
    outermost = outermost_package(root / folder)
    if outermost is None or outermost == root or not outermost.is_relative_to(root):
        return folder
    return outermost.relative_to(root).as_posix()
