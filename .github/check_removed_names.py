"""Fail a pull request that removes a public name too soon.

The interface only: the next commit checks.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from datetime import date
    from types import ModuleType

ROOT = Path(__file__).resolve().parent.parent


def load_by_path(name: str, location: Path) -> ModuleType:
    """Load the module at ``location``, by its path."""
    spec = importlib.util.spec_from_file_location(name, location)
    if spec is None or spec.loader is None:
        message = f"Could not load {location}"
        raise ImportError(message)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


deprecated_names = load_by_path(
    "deprecated_names",
    ROOT / "policyengine_core" / "_public_names" / "deprecated_names.py",
)


def removed_names(base: dict, head: dict) -> list[str]:
    """Return the public names in ``base`` that ``head`` doesn't have."""
    del base, head
    return []


def release_dates(changelog: str) -> dict[str, date]:
    """Return each release's date from CHANGELOG.md's headings."""
    del changelog
    return {}


def problems(
    removed: list[str],
    entries: dict,
    dates: dict[str, date],
    today: date,
    *,
    breaking: bool,
) -> list[str]:
    """Return why the removal of ``removed`` is refused."""
    del removed, entries, dates, today, breaking
    return []


def main() -> int:
    """Return 0 when the pull request removes no public name too soon."""
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
