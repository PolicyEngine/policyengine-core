"""Read which files the ``unittest discover`` commands of a CI job collect."""

from __future__ import annotations

import argparse
import re
import shlex
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import PurePosixPath

from policyengine_core.tools._rules.model import normalized_package

DISCOVER = "unittest discover"
# A backslash continues a command on the next row, and so does a row that starts
# with an option: YAML folds such rows into one command.
_CONTINUED = re.compile(r"\\\n\s*|\n\s*(?=-)")
# What ends a command within its row, or sends its output elsewhere.
_COMMAND_END = re.compile(r"&&|\|\||[;|]|\s\d*&?>")


@dataclass(frozen=True)
class Discovery:
    """What one command collects: the files under ``folder`` named like ``pattern``."""

    folder: str
    pattern: str

    def __str__(self) -> str:
        """Return the pattern and the folder, as a message gives them."""
        return f"{self.pattern} in {self.folder}"

    def collects(self, path: str) -> bool:
        """Whether the command collects the file at ``path``."""
        file = PurePosixPath(path)
        return file.is_relative_to(self.folder) and fnmatchcase(file.name, self.pattern)


def discoveries(run_text: str, invocation: str) -> list[Discovery] | None:
    """Return what each command that starts with ``invocation`` collects.

    ``invocation`` may be only the start of a command, so its options are read
    from ``run_text``, the job's own commands. Return None if one of them can't
    be read there, such as a folder that a variable holds.
    """
    commands = [
        row[found.start() :]
        for row in _CONTINUED.sub(" ", run_text).splitlines()
        for found in re.finditer(re.escape(invocation), row)
    ]
    collected = []
    for command in commands or [invocation]:
        _, _, arguments = command.partition(DISCOVER)
        discovery = _read(_COMMAND_END.split(arguments, maxsplit=1)[0])
        if discovery is None:
            return None
        collected.append(discovery)
    return collected


def _read(arguments: str) -> Discovery | None:
    """Read a command's arguments as ``python -m unittest discover`` does."""
    parser = argparse.ArgumentParser(
        add_help=False, allow_abbrev=False, exit_on_error=False
    )
    parser.add_argument("-s", "--start-directory")
    parser.add_argument("-p", "--pattern")
    parser.add_argument("-t", "--top-level-directory")
    parser.add_argument("-k")
    parser.add_argument("positional", nargs="*")
    try:
        options, _ = parser.parse_known_args(shlex.split(arguments, comments=True))
    except (ValueError, argparse.ArgumentError):
        return None
    folder, pattern, *_ = [*options.positional, None, None]
    folder = options.start_directory or folder or "."
    pattern = options.pattern or pattern or "test*.py"
    if "$" in folder + pattern:
        return None
    return Discovery(normalized_package(folder), pattern)
