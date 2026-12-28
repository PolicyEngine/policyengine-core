"""Find the Python files of a package, and the package that a folder is in."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from policyengine_core.tools._rules.include import PackageError

if TYPE_CHECKING:
    from pathlib import Path

PACKAGE_FILE = "__init__.py"
# The folders that hold no code of the package that they are in.
LEFT_OUT = frozenset({"__pycache__", "node_modules", "site-packages"})


class SourceError(PackageError):
    """A folder or a file can't be read as Python source."""


def python_files(folder: Path) -> list[Path]:
    """Return a folder's Python files, sorted."""
    return files_ending(folder, (".py",))


def files_ending(folder: Path, endings: tuple[str, ...]) -> list[Path]:
    """Return the files in a folder whose names end in one of a few ways, sorted.

    Hidden files and folders are left out, and those of installed packages.
    """

    def refuse(error: OSError) -> None:
        message = f"can't read {error.filename}: {error.strerror}"
        raise SourceError(message) from error

    found: list[Path] = []
    for path, folders, files in os.walk(folder, onerror=refuse):
        here = folder / path
        folders[:] = [name for name in folders if not _is_left_out(here / name)]
        found.extend(
            here / name
            for name in files
            if name.endswith(endings) and not name.startswith(".")
        )
    return sorted(found)


def _is_left_out(folder: Path) -> bool:
    is_hidden = folder.name.startswith(".")
    is_environment = (folder / "pyvenv.cfg").is_file()
    return is_hidden or is_environment or folder.name in LEFT_OUT


def outermost_package(folder: Path) -> Path | None:
    """Return the outermost package that is or holds a folder.

    A folder inside a package can lack an ``__init__.py``, so the search goes on to the
    folder of the repository or of the installed packages, which isn't a package.
    A repository's ``tests`` folder can be one, but not of the packages inside it.
    """
    packages: list[Path] = []
    for each in (folder, *folder.parents):
        if _is_repository(each) or _is_left_out(each):
            break
        if _is_package(each):
            packages.append(each)
    if len(packages) > 1 and packages[-1].name == "tests":
        inside = packages[:-1]
        while len(inside) > 1 and inside[1] == inside[0].parent:
            inside.pop(0)
        return inside[0]
    return packages[-1] if packages else None


def _is_repository(folder: Path) -> bool:
    """Whether a folder has a repository's files. A package can have a ``setup.py``."""
    names = [".git", "pyproject.toml", *([] if _is_package(folder) else ["setup.py"])]
    return any((folder / name).exists() for name in names)


def _is_package(folder: Path) -> bool:
    return (folder / PACKAGE_FILE).is_file()


def module_name(file: Path, root: Path) -> str:
    """Return a file's full module name, as the code beside it imports it."""
    parts = list(file.relative_to(root).with_suffix("").parts)
    folder = root
    for position, part in enumerate(parts[:-1]):
        folder /= part
        if _is_package(folder):
            parts = parts[position:]
            break
    if parts[-1] == "__init__" and len(parts) > 1:
        parts.pop()
    return ".".join(parts)
