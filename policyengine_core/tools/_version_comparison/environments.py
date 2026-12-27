"""Find or build the Python environment each side of a comparison runs in."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Callable


class SideError(Exception):
    """One side of the comparison could not be set up or failed to run."""


def default_python_version() -> str:
    """Return the version of the Python running this command, for new environments."""
    return f"{sys.version_info.major}.{sys.version_info.minor}"


def _environment_python(environment: Path) -> Path:
    if os.name == "nt":
        return environment / "Scripts" / "python.exe"
    return environment / "bin" / "python"


def _tail(text: str, lines: int = 20) -> str:
    return "\n".join((text or "").strip().splitlines()[-lines:])


@dataclass(frozen=True)
class SideEnvironment:
    """What one side was given to run in.

    ``python`` names an existing interpreter; ``install`` lists the
    requirement specifiers a new environment is built with instead.
    """

    side: str
    python: str | None
    install: list | None


def resolve_python(
    environment: SideEnvironment,
    workdir: str | Path,
    python_version: str,
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    which: Callable[[str], str | None] = shutil.which,
) -> str:
    """Return the Python interpreter for one side.

    With ``python``, that interpreter is used as it is. With ``install``, a
    new environment is made with ``uv`` in ``<workdir>/environments/<side>``
    and the given requirement specifiers are installed into it. Raises
    ``SideError`` if the interpreter cannot be found or the environment cannot
    be built.
    """
    side, python, install = environment.side, environment.python, environment.install
    if python:
        if Path(python).is_file():
            if not os.access(python, os.X_OK):
                msg = f"{side}: {python} is not executable"
                raise SideError(msg)
            # A bare name would be looked up on PATH when the side is run.
            return os.path.abspath(python)  # noqa: PTH100  # Path.resolve() would turn a virtual environment's interpreter into its base one
        if Path(python).is_dir():
            msg = (
                f"{side}: {python} is a folder; pass the Python interpreter "
                "inside it, such as <environment>/bin/python"
            )
            raise SideError(msg)
        found = which(python)
        if found:
            return found
        msg = f"{side}: no Python interpreter at {python}"
        raise SideError(msg)
    uv = which("uv")
    if not uv:
        msg = (
            f"{side}: --{side}-install needs uv to build the environment; "
            "install uv (https://docs.astral.sh/uv/) or pass "
            f"--{side}-python with an existing environment"
        )
        raise SideError(msg)
    folder = Path(workdir) / "environments" / side
    folder.parent.mkdir(parents=True, exist_ok=True)
    interpreter = str(_environment_python(folder))
    for arguments in (
        [uv, "venv", "--clear", "--python", python_version, str(folder)],
        # Without ``python``, the side was given ``install``.
        [uv, "pip", "install", "--python", interpreter, *cast("list", install)],
    ):
        result = run(arguments, capture_output=True, text=True)
        if result.returncode != 0:
            msg = (
                f"{side}: `{' '.join(arguments[1:3])}` failed:\n"
                f"{_tail(result.stderr or result.stdout)}"
            )
            raise SideError(msg)
    return interpreter
