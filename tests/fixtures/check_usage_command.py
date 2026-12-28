"""Run ``policyengine-core check-usage`` on small packages and read what it prints."""

import io
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import NamedTuple
from unittest import mock

import pytest

from policyengine_core._public_names import deprecated_names
from policyengine_core.scripts import policyengine_command

EXAMPLES = Path(__file__).parent / "usage_check"
NO_FINDING = 0
FINDINGS = 1
USAGE_ERROR = 2
SIMULATION_IMPORT = "from policyengine_core.simulations import Simulation\n"


class Result(NamedTuple):
    """What one run of the command gives."""

    exit_code: str | int | None
    out: str
    err: str

    @property
    def entries(self):
        """The rows under each heading, after a check of the number that it gives."""
        found = {}
        for section in self.out.strip().split("\n\n"):
            heading, *rows = section.splitlines()
            kind, count = heading.split(": ")
            assert count == f"{len(rows)} finding{'' if len(rows) == 1 else 's'}"
            assert rows == sorted(rows)
            found[kind] = rows
        assert self.exit_code == (FINDINGS if any(found.values()) else NO_FINDING)
        return found


def check_usage(folder, *options):
    """Run the command as a shell does."""
    arguments = ["policyengine-core", "check-usage", str(folder), *options]
    out, err = io.StringIO(), io.StringIO()
    with (
        mock.patch.object(sys, "argv", arguments),
        redirect_stdout(out),
        redirect_stderr(err),
        pytest.raises(SystemExit) as stopped,
    ):
        policyengine_command.main()
    return Result(stopped.value.code, out.getvalue(), err.getvalue())


def write_package(folder, files):
    """Write a package's files, given by path."""
    for name, text in {"__init__.py": "", **files}.items():
        file = folder / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8")
    return folder


def entries(tmp_path, kind, files):
    """Write a package of the files given, and return what is reported for a kind."""
    result = check_usage(write_package(tmp_path / "country", files))
    assert result.err == ""
    return result.entries[kind]


def deprecated(tmp_path, files):
    """Return the ``deprecated`` rows of a package, without the package's folder."""
    rows = entries(tmp_path, "deprecated", files)
    return [row.removeprefix("country/") for row in rows]


def write_record(tmp_path, monkeypatch, name, kind, **keys):
    """Give core a record with one entry."""
    settings = {"name": name, "kind": kind, "replacement": "the new form", **keys}
    file = tmp_path / "deprecated_names.toml"
    rows = [f'{key} = "{value}"' for key, value in settings.items()]
    file.write_text("\n".join(["[[deprecated_name]]", *rows]), encoding="utf-8")
    monkeypatch.setattr(deprecated_names, "RECORD_FILE", file)
