"""Core loads h5py, huggingface_hub, psutil, pyvis and requests only when used.

Each of the five loads inside the function that needs it, and Ruff's
``banned-module-level-imports`` setting in ``pyproject.toml`` refuses a new
module-level import of one. These tests run each check in a new Python
process, because the test process has loaded some of them already.

h5py now loads after PyTables in a process that writes a pandas HDF5 file
before it reads a dataset, as policyengine-uk does, so the second test checks
that h5py reads a file PyTables has just written. PyTables isn't one of core's
dependencies: the smoke job installs it with the country packages, and the
test is skipped where it is missing.
"""

from __future__ import annotations

import json
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

LIBRARIES_THAT_LOAD_WHEN_USED = (
    "h5py",
    "huggingface_hub",
    "psutil",
    "pyvis",
    "requests",
)


def run_python(program: str, *arguments: str) -> str:
    """Run ``program`` in a new Python process and return what it printed."""
    completed = subprocess.run(
        [sys.executable, "-c", program, *arguments],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    return completed.stdout


@pytest.mark.smoke
@pytest.mark.parametrize(
    "module_name",
    [
        "policyengine_core",
        "policyengine_core.model_api",
        "policyengine_core.country_template",
    ],
)
def test_import_loads_none_of_them(module_name: str) -> None:
    program = (
        "import json, sys\n"
        f"import {module_name}\n"
        f"names = {list(LIBRARIES_THAT_LOAD_WHEN_USED)!r}\n"
        "print(json.dumps([name for name in names if name in sys.modules]))\n"
    )
    loaded_libraries = json.loads(run_python(program))
    assert loaded_libraries == []


@pytest.mark.smoke
def test_reading_a_csv_dataset_loads_no_h5py(tmp_path: Path) -> None:
    program = (
        "import json, sys\n"
        "import pandas\n"
        "from policyengine_core.data import Dataset\n"
        "file_path = sys.argv[1]\n"
        "pandas.DataFrame({'value': [1, 2]}).to_csv(file_path, index=False)\n"
        "dataset = Dataset.from_file(file_path)\n"
        "result = {\n"
        "    'values': dataset.load()['value'].tolist(),\n"
        "    'variables': dataset.variables,\n"
        "    'h5py_loaded': 'h5py' in sys.modules,\n"
        "}\n"
        "print(json.dumps(result))\n"
    )
    result = json.loads(run_python(program, str(tmp_path / "values.csv")))
    assert result == {"values": [1, 2], "variables": ["value"], "h5py_loaded": False}


@pytest.mark.smoke
def test_h5py_reads_after_pytables_writes(tmp_path: Path) -> None:
    pytest.importorskip("tables")
    written_values = [1.5, 2.5, 3.5]
    program = (
        "import json, sys\n"
        "import pandas\n"
        "import policyengine_core\n"
        "file_path, written_values = sys.argv[1], json.loads(sys.argv[2])\n"
        "with pandas.HDFStore(file_path, mode='w') as store:\n"
        "    store.put('table', pandas.DataFrame({'value': written_values}))\n"
        "if 'h5py' in sys.modules:\n"
        "    sys.exit('h5py loaded before PyTables wrote the file')\n"
        "import h5py\n"
        "with h5py.File(file_path, 'r') as file:\n"
        "    column = file['table/block0_values'][:, 0]\n"
        "print(json.dumps(column.tolist()))\n"
    )
    read_values = json.loads(
        run_python(program, str(tmp_path / "table.h5"), json.dumps(written_values))
    )
    assert read_values == written_values
