"""Loading variables from a directory passes the same files in the same order.

``TaxBenefitSystem.add_variables_from_directory`` reads a folder with
``glob.glob`` and ``Path.iterdir``, which list a folder in the order
``os.scandir`` gives. That order differs between file systems, so the
expected calls are computed from ``os.scandir`` of the folder the test builds.
The expected paths are spelled as ``os.path.join`` and ``glob.glob`` spell
them: the folder, the separator, then the name, and a subfolder with a
separator at its end.
"""

import os
from pathlib import Path
from typing import cast

from policyengine_core.taxbenefitsystems import TaxBenefitSystem


class RecordingSystem:
    """Records what the directory loader passes to the two methods it calls."""

    add_variables_from_directory = TaxBenefitSystem.add_variables_from_directory

    def __init__(self) -> None:
        """Start with no calls."""
        self.calls: list[tuple[str, type, str]] = []

    def add_variables_from_file(self, file_path: str) -> None:
        """Record a variable file."""
        self.calls.append(("add_variables_from_file", type(file_path), file_path))

    def add_variable_metadata_from_folder(self, file_path: str) -> None:
        """Record a metadata file."""
        self.calls.append(
            ("add_variable_metadata_from_folder", type(file_path), file_path),
        )


def expected_calls(folder: str) -> list[tuple[str, type, str]]:
    """List the calls for a folder whose path ends with a separator.

    The calls follow the order os.scandir lists the folder in.
    """
    entries = list(os.scandir(folder))
    names = [entry.name for entry in entries]
    variable_files = [
        entry.name
        for entry in entries
        if entry.is_file()
        and entry.name.endswith(".py")
        and not entry.name.startswith(".")
    ]
    calls = []
    if "__init__.py" in variable_files:
        variable_files.remove("__init__.py")
        calls.append(
            ("add_variable_metadata_from_folder", str, folder + "__init__.py"),
        )
    if "README.md" in names:
        calls.append(("add_variable_metadata_from_folder", str, folder + "README.md"))
    calls.extend(
        ("add_variables_from_file", str, folder + name) for name in variable_files
    )
    for entry in entries:
        if entry.is_dir() and not entry.name.startswith("."):
            calls.extend(expected_calls(folder + entry.name + os.sep))
    return calls


def test_directory_loading_passes_the_same_files_in_the_same_order(
    tmp_path: Path,
) -> None:
    """The loader passes each file once, as a string, in the folder's order."""
    variables = tmp_path / "variables"
    variables.mkdir()
    for name in ("__init__.py", "income.py", "benefits.py", ".hidden.py"):
        (variables / name).write_text("")
    (variables / "README.md").write_text("# Variables\n")
    subfolder = variables / "taxes"
    subfolder.mkdir()
    for name in ("__init__.py", "income_tax.py"):
        (subfolder / name).write_text("")
    (subfolder / "README.md").write_text("# Taxes\n")
    system = RecordingSystem()

    cast("TaxBenefitSystem", system).add_variables_from_directory(str(variables))

    assert system.calls == expected_calls(str(variables) + os.sep)
    assert len(system.calls) == 7
