"""The ``policyengine-core rules`` command.

It checks the ``rules/registry.toml`` of any repository that installs core:

- ``validate`` checks the registry's fields and the files it names;
- ``render`` writes ``docs/generated/rules.md`` and the block in ``AGENTS.md``;
- ``guard`` runs every check that CI runs, and compares with the base branch.

Exit codes: 0 no violation, 1 at least one, each listed, 2 a usage error or no
registry.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

from policyengine_core.tools._rules.guard import run_guard
from policyengine_core.tools._rules.include import validate_includes
from policyengine_core.tools._rules.load import (
    REGISTRY_PATH,
    find_root,
    load_registry,
)
from policyengine_core.tools._rules.render import write_outputs
from policyengine_core.tools._rules.resolve import clear_caches
from policyengine_core.tools._rules.validate import validate

if TYPE_CHECKING:
    import argparse
    from collections.abc import Sequence

    from policyengine_core.tools._rules.model import Violation

COMMANDS = {
    "validate": "check the registry's fields and the files it names",
    "render": "write docs/generated/rules.md and the rules block in AGENTS.md",
    "guard": "run every check of the registry, and compare it with the base branch",
}
USAGE_ERROR = 2


def add_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add ``validate``, ``render`` and ``guard``, each with its options."""
    subparsers = parser.add_subparsers(
        title="rules commands", dest="rules_command", required=True
    )
    for name, description in COMMANDS.items():
        command_parser = subparsers.add_parser(
            name, help=description, description=description
        )
        command_parser.add_argument(
            "--root",
            type=Path,
            metavar="FOLDER",
            help=f"the repository's folder (default: the one that holds "
            f"{REGISTRY_PATH}, looked for from the current folder upwards)",
        )
        if name == "guard":
            command_parser.add_argument(
                "--base-ref",
                metavar="REF",
                help="the git ref to compare the registry with (default: "
                "origin/$GITHUB_BASE_REF, which GitHub Actions sets for a pull "
                "request)",
            )
    return parser


def main(arguments: argparse.Namespace) -> int:
    """Run the command that ``arguments`` name and return its exit code."""
    root = _root(arguments.root)
    if root is None:
        return USAGE_ERROR
    if arguments.rules_command == "guard":
        result = run_guard(root, base_ref=arguments.base_ref)
        return print_result(result.violations, result.notes)
    return _registry_command(root, render=arguments.rules_command == "render")


def _root(named: Path | None) -> Path | None:
    """Return the repository's folder, or say why there is none and return None."""
    if named is None:
        current = Path.cwd()
        root = find_root(current)
        if root is None:
            _report_usage_error(
                f"no {REGISTRY_PATH} in {current} or a folder above it; name the "
                "repository's folder with --root"
            )
        return root
    root = named.resolve()
    if not (root / REGISTRY_PATH).is_file():
        _report_usage_error(f"{root} has no {REGISTRY_PATH}")
        return None
    return root


def _report_usage_error(message: str) -> None:
    print(f"policyengine-core rules: {message}", file=sys.stderr)


def _registry_command(root: Path, *, render: bool) -> int:
    """Validate the registry and, for ``render``, write its views once it is valid."""
    clear_caches()
    registry, violations = load_registry(root)
    if registry is None:
        return print_result(violations)
    include_violations, notes = validate_includes(registry, root)
    violations += [*validate(registry, root, date.today()), *include_violations]
    if not render:
        return print_result(violations, notes)
    if violations:
        print("render refused: fix the registry first")
        return print_result(violations)
    if not registry.repository.generated_docs:
        print("nothing to write: generated_docs is false")
        return 0
    for path in write_outputs(registry, root):
        print(f"wrote {path.relative_to(root).as_posix()}")
    return 0


def print_result(violations: Sequence[Violation], notes: Sequence[str] = ()) -> int:
    """Print the notes, then each violation, and return the exit code."""
    printed = [f"note: {note}" for note in notes]
    printed += [f"  - {violation}" for violation in violations]
    printed.append("rules: failed" if violations else "rules: passed")
    print_escaped("\n".join(printed))
    return 1 if violations else 0


def print_escaped(text: str) -> None:
    """Print text, with an escape for a character that the output's encoding lacks."""
    encoding = sys.stdout.encoding or "utf-8"
    print(text.encode(encoding, "backslashreplace").decode(encoding))
