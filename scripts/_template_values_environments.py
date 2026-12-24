"""Export and install the two versions of core that template_values.py compares."""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable


class CommandError(Exception):
    """A failure of the command itself; ``main`` reports it and exits with 2."""


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _git(repository: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments],
        cwd=repository,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        msg = f"`git {' '.join(arguments)}` failed: {result.stderr.strip()}"
        raise CommandError(msg)
    return result.stdout.strip()


def default_base() -> str:
    """Return the commit where this branch left ``origin/master``.

    Raises ``CommandError`` when git can't find their merge base.
    """
    try:
        return _git(_repository_root(), "merge-base", "HEAD", "origin/master")
    except CommandError as error:
        msg = (
            f"Could not find where this branch left origin/master ({error}). "
            "Run `git fetch origin master`, or pass --base <git ref>."
        )
        raise CommandError(msg) from error


def _environment_python(environment: Path) -> Path:
    if os.name == "nt":
        return environment / "Scripts" / "python.exe"
    return environment / "bin" / "python"


def _run_command(arguments: list[str], cwd: Path | None = None) -> str:
    result = subprocess.run(
        arguments, cwd=cwd, capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        msg = (
            f"`{' '.join(arguments)}` failed with exit code {result.returncode}:\n"
            f"{result.stdout}{result.stderr}"
        )
        raise CommandError(msg)
    return result.stdout


def export_commit(source_root: Path, reference: str, destination: Path) -> str:
    """Copy the files of one commit of ``source_root``; return the commit's hash."""
    try:
        commit = _git(source_root, "rev-parse", "--verify", f"{reference}^{{commit}}")
    except CommandError as error:
        msg = f"Unknown base {reference!r}: {error}"
        raise CommandError(msg) from error
    archive = subprocess.run(
        ["git", "archive", "--format=tar", commit],
        cwd=source_root,
        check=True,
        capture_output=True,
    ).stdout
    destination.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        if not hasattr(tarfile, "data_filter"):
            msg = "Extracting the base commit needs Python 3.11.4 or later."
            raise CommandError(msg)
        tar.extractall(destination, filter="data")
    return commit


def export_working_tree(source_root: Path, destination: Path) -> None:
    """Copy the files git tracks or would track, as they are on disk.

    Uncommitted changes and new files are copied; ignored files and files
    deleted from the working tree are not. ``run`` installs from this copy
    because uv reuses its build of a local folder until the folder's
    ``pyproject.toml`` changes, so installing the checkout itself could
    install an earlier state of its code.
    """
    listing = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=source_root,
        check=True,
        capture_output=True,
    ).stdout
    destination.mkdir(parents=True)
    relative_paths = {name for name in listing.decode("utf-8").split("\0") if name}
    for relative_path in sorted(relative_paths):
        source = source_root / relative_path
        # A file deleted from the working tree is still listed as tracked.
        if not source.is_file():
            continue
        target = destination / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def _requirements_other_than_core(frozen: str) -> list[str]:
    return [
        requirement.strip()
        for requirement in frozen.splitlines()
        if requirement.strip()
        and not requirement.lower().startswith(
            ("policyengine-core", "policyengine_core", "-e ")
        )
    ]


def constraints_from_freeze(frozen: str) -> str:
    """Pin every package ``uv pip freeze`` lists, except core itself."""
    return "".join(
        f"{requirement}\n" for requirement in _requirements_other_than_core(frozen)
    )


def _versions_by_package(frozen: str) -> dict[str, str]:
    versions = {}
    for requirement in _requirements_other_than_core(frozen):
        name, separator, version = requirement.partition("==")
        # A package installed from a URL or a path is written as
        # ``name @ location``; its location stands for its version.
        if not separator:
            name, _, version = requirement.partition(" @ ")
        versions[name.strip().lower()] = version.strip()
    return versions


def package_version_differences(
    base_freeze: str, working_tree_freeze: str
) -> list[str]:
    """List each package other than core whose version differs, by name.

    Each is written as ``name: <base version> -> <working tree version>``,
    with ``(none)`` for a side that does not have the package.
    """
    base_versions = _versions_by_package(base_freeze)
    working_tree_versions = _versions_by_package(working_tree_freeze)
    differences = []
    for name in sorted(set(base_versions) | set(working_tree_versions)):
        base_version = base_versions.get(name, "(none)")
        working_tree_version = working_tree_versions.get(name, "(none)")
        if base_version != working_tree_version:
            differences.append(f"{name}: {base_version} -> {working_tree_version}")
    return differences


def install_base(
    install: Callable[[Path, Path, Path | None], Path],
    source: Path,
    environment: Path,
    constraints: Path,
) -> tuple[Path, bool]:
    """Install the base with the working tree's package versions if it accepts them.

    An older base can require versions of other packages that the working
    tree's versions fall outside, such as an older pytest or numpy. That base
    is installed with the versions its own requirements resolve to instead.
    Returns the environment's Python and whether the pins were used.
    """
    try:
        return install(source, environment, constraints), True
    except CommandError as error:
        print(
            "The base does not accept this working tree's versions of other "
            "packages, so it is installed with its own:\n"
            f"{error}",
            file=sys.stderr,
        )
    shutil.rmtree(environment, ignore_errors=True)
    return install(source, environment, None), False


def _install(source: Path, environment: Path, constraints: Path | None = None) -> Path:
    _run_command(
        ["uv", "venv", "--quiet", "--python", sys.executable, str(environment)]
    )
    python = _environment_python(environment)
    command = ["uv", "pip", "install", "--quiet", "--python", str(python), str(source)]
    if constraints is not None:
        command += ["--constraint", str(constraints)]
    _run_command(command)
    return python


def _write_with(
    python: Path, script: Path, output: Path, working_directory: Path
) -> None:
    # -I keeps the script's folder off the import path, so that the
    # environment's own installed core is the one imported.
    _run_command(
        [str(python), "-I", str(script), "write", str(output)],
        cwd=working_directory,
    )


def prepare_output_directory(output_directory: Path) -> None:
    """Make the output folder, so that a bad path fails before anything is installed."""
    try:
        output_directory.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        msg = f"Could not make the output folder {output_directory}: {error}"
        raise CommandError(msg) from error


def working_tree_label(repository: Path) -> str:
    """Return the checkout's commit, and whether files differ from it.

    The label is the ``HEAD`` commit, followed by "with uncommitted changes"
    when ``git status --porcelain`` lists any file.
    """
    head = _git(repository, "rev-parse", "HEAD")
    if _git(repository, "status", "--porcelain"):
        return f"{head} with uncommitted changes"
    return head
