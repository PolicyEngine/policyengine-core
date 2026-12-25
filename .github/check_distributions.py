"""Check the source archive and the wheel make build wrote, before they are used.

make build runs this script last, after python -m build and twine check
--strict: in pr.yaml's build-packages job on every pull request, and in
push.yaml's Publish job right before the upload to PyPI (rule
core.distributions.package-builds). It fails unless:

- the folder holds exactly one source archive and one wheel, both at
  pyproject.toml's version, and nothing else that the upload would send;
- the source archive holds only ARCHIVE_CONTENTS, the package and the files
  it is built with (rule core.distributions.archive-holds-only-the-package);
- the wheel holds WHEEL_FILES, the data files core reads from an installed
  copy: the record of deprecated names (rule
  core.compatibility.deprecated-names-recorded), the snapshot of its public
  names (rule core.quality.public-names-snapshot) and the rules it declares
  for other repositories;
- the wheel installs into a new virtual environment in a temporary folder
  outside the checkout, where ``import policyengine_core``,
  ``policyengine-core --help`` and ``policyengine-core rules --help`` run
  (rule core.distributions.install-check-outside-the-checkout).

The install check resolves core's dependencies from PyPI, as a user's install
does, not from uv.lock. The commands it runs get only PATH, HOME and the
caller's UV_ variables, so no credential the caller holds, such as a CI job's
OpenID Connect token request variables, reaches them.

Usage: python .github/check_distributions.py <folder>, normally dist.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from pathlib import Path, PurePosixPath

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"
# The project name as distribution file names write it.
DISTRIBUTION = "policyengine_core"
# What the source archive may hold below its policyengine_core-<version>/
# folder: what [tool.hatch.build.targets.sdist] only-include in pyproject.toml
# lists, the root .gitignore hatchling always adds, and the PKG-INFO metadata
# file it writes. An entry ending in / is a folder and everything in it.
ARCHIVE_CONTENTS = (
    "policyengine_core/",
    "pyproject.toml",
    "README.md",
    "LICENSE",
    "CHANGELOG.md",
    ".gitignore",
    "PKG-INFO",
)
# Data files the wheel must hold, because core reads them from an installed
# copy: warn_deprecated takes each warning's message from the record of
# deprecated names, policyengine_core._public_names.read_public_names() reads
# the snapshot of public names, and policyengine-core rules reads the shared
# rules. hatchling includes every file under policyengine_core/ that git
# doesn't ignore, so a missing one means an ignore pattern or a build setting
# left it out.
WHEEL_FILES = (
    "policyengine_core/_public_names/deprecated_names.toml",
    "policyengine_core/_public_names/public_names.json",
    "policyengine_core/tools/_rules/shared_rules.toml",
)
# The only variables the install check's commands get from the caller.
PASSED_VARIABLES = ("PATH", "HOME")
PASSED_PREFIX = "UV_"


class DistributionError(Exception):
    """The folder doesn't hold what make build should write, or the wheel fails."""


def project_version(pyproject: Path = PYPROJECT) -> str:
    """Return the version pyproject.toml gives the project."""
    settings = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    return settings["project"]["version"]


def find_distributions(dist_dir: Path, version: str) -> tuple[Path, Path]:
    """Return the source archive and the wheel at ``version`` in ``dist_dir``.

    Raise DistributionError unless they are its only files. Hidden files, such
    as the .gitignore that uv build writes into its output folder, are left
    out, as the dist/* that twine check and the PyPI upload read leaves them
    out.
    """
    archive = dist_dir / f"{DISTRIBUTION}-{version}.tar.gz"
    wheel = dist_dir / f"{DISTRIBUTION}-{version}-py3-none-any.whl"
    expected = [archive.name, wheel.name]
    found = (
        sorted(
            path.name for path in dist_dir.iterdir() if not path.name.startswith(".")
        )
        if dist_dir.is_dir()
        else []
    )
    problems = [
        f"{dist_dir / name} is missing: make build writes it from version "
        f"{version} in pyproject.toml."
        for name in expected
        if name not in found
    ]
    problems += [
        f"{dist_dir / name} is not the source archive or the wheel of version "
        f"{version}: the upload would send it too. make build empties "
        f"{dist_dir} first."
        for name in found
        if name not in expected
    ]
    if problems:
        raise DistributionError("\n".join(problems))
    return archive, wheel


def _allowed(inside: PurePosixPath) -> bool:
    """Say whether a path below the archive's top folder is in ARCHIVE_CONTENTS."""
    text = inside.as_posix()
    for entry in ARCHIVE_CONTENTS:
        if entry.endswith("/"):
            if text == entry.rstrip("/") or text.startswith(entry):
                return True
        elif text == entry:
            return True
    return False


def unexpected_archive_entries(archive_path: Path) -> list[str]:
    """Return the entries of the source archive outside ARCHIVE_CONTENTS, sorted.

    Every entry must be below the folder the archive's file name gives,
    policyengine_core-<version>/; any other, or one with a .. part, is
    unexpected.
    """
    folder = archive_path.name.removesuffix(".tar.gz")
    with tarfile.open(archive_path, "r:gz") as archive:
        names = archive.getnames()
    unexpected = []
    for name in names:
        parts = PurePosixPath(name).parts
        outside = not parts or parts[0] != folder or ".." in parts
        if outside or (len(parts) > 1 and not _allowed(PurePosixPath(*parts[1:]))):
            unexpected.append(name)
    return sorted(unexpected)


def missing_wheel_files(wheel_path: Path) -> list[str]:
    """Return the files of WHEEL_FILES that the wheel doesn't hold, sorted.

    Raise DistributionError when the wheel isn't a zip file.
    """
    try:
        with zipfile.ZipFile(wheel_path) as wheel:
            names = set(wheel.namelist())
    except zipfile.BadZipFile as error:
        message = f"{wheel_path.name} is not a zip file: {error}"
        raise DistributionError(message) from error
    return sorted(set(WHEEL_FILES) - names)


def install_check_environment() -> dict[str, str]:
    """Return the variables the install check's commands get: PATH, HOME and UV_*."""
    return {
        name: value
        for name, value in os.environ.items()
        if name in PASSED_VARIABLES or name.startswith(PASSED_PREFIX)
    }


def _run(command: list[str], working_directory: Path, environment: dict) -> None:
    """Run ``command``; raise DistributionError if it fails."""
    print(f"$ {' '.join(command)}", flush=True)
    result = subprocess.run(
        command, cwd=working_directory, env=environment, check=False
    )
    if result.returncode != 0:
        message = f"{' '.join(command)} exited with status {result.returncode}"
        raise DistributionError(message)


def check_clean_install(wheel_path: Path) -> None:
    """Install the wheel into a new environment outside the checkout, and run it.

    Each command runs from a temporary folder: ``python -c`` puts its working
    directory first on sys.path, so a run from the checkout would import the
    source tree. The environment's own python and policyengine-core are
    called by their full paths, since under uv run PATH starts with the
    checkout's .venv/bin, whose policyengine-core is the checkout's install.
    """
    environment = install_check_environment()
    wheel = str(wheel_path.resolve())
    with tempfile.TemporaryDirectory(prefix="policyengine-core-install-") as folder:
        working_directory = Path(folder)
        virtual_environment = working_directory / "venv"
        scripts = virtual_environment / ("Scripts" if os.name == "nt" else "bin")
        suffix = ".exe" if os.name == "nt" else ""
        python = str(scripts / f"python{suffix}")
        command = str(scripts / f"policyengine-core{suffix}")
        _run(
            ["uv", "venv", "--python", sys.executable, str(virtual_environment)],
            working_directory,
            environment,
        )
        # Resolved from PyPI, not uv.lock, as a user's install is: a listed
        # exception of rule core.dependencies.install-from-lock.
        _run(
            ["uv", "pip", "install", "--python", python, wheel],
            working_directory,
            environment,
        )
        _run([python, "-c", "import policyengine_core"], working_directory, environment)
        _run([command, "--help"], working_directory, environment)
        # Loads the rules tool, which importing policyengine_core doesn't.
        _run([command, "rules", "--help"], working_directory, environment)


def main(dist_dir: Path) -> int:
    """Check the distributions in ``dist_dir``; return the exit status."""
    version = project_version()
    try:
        archive, wheel = find_distributions(dist_dir, version)
    except DistributionError as error:
        for problem in str(error).splitlines():
            print(f"::error::{problem}")
        return 1
    unexpected = unexpected_archive_entries(archive)
    if unexpected:
        print(
            f"::error::{archive} holds {len(unexpected)} entries outside the "
            "package and its build files; [tool.hatch.build.targets.sdist] "
            "only-include in pyproject.toml lists what it may hold."
        )
        for name in unexpected:
            print(f"  {name}")
        return 1
    try:
        missing = missing_wheel_files(wheel)
    except DistributionError as error:
        print(f"::error::{error}")
        return 1
    if missing:
        print(
            f"::error::{wheel.name} lacks these data files, which core reads "
            "from an installed copy; check that no ignore pattern or build "
            "setting leaves them out:"
        )
        for name in missing:
            print(f"  {name}")
        return 1
    try:
        check_clean_install(wheel)
    except DistributionError as error:
        print(f"::error::{wheel.name} failed the install check: {error}")
        return 1
    print(
        f"{archive.name} holds only the package and its build files, and "
        f"{wheel.name} holds the files core reads and installs and runs "
        "outside the checkout."
    )
    return 0


if __name__ == "__main__":
    arguments = sys.argv[1:]
    if len(arguments) != 1:
        print(f"Usage: python {sys.argv[0]} <folder>", file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(main(Path(arguments[0])))
