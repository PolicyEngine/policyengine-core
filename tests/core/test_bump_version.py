"""The release job's version number: .github/bump_version.py.

It reads the changelog fragments' types to choose the part of the version to
raise, and writes the new version into pyproject.toml.
"""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / ".github" / "bump_version.py"


def load_script():
    """Load .github/bump_version.py, which is a script, not a module of a package."""
    spec = importlib.util.spec_from_file_location("bump_version", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


version_script = load_script()


@pytest.mark.parametrize(
    ("fragments", "expected_bump"),
    [
        (["typo.changed.md", "enum-bytes.fixed.md"], "patch"),
        (["enum-bytes.fixed.md", "new-helper.added.md"], "minor"),
        (["enum-bytes.fixed.md", "old-helper.removed.md"], "minor"),
        (["new-helper.added.md", "drop-python-3-10.breaking.md"], "major"),
    ],
)
def test_infer_bump_takes_the_largest_change_among_the_fragments(
    tmp_path, fragments, expected_bump
):
    for name in [*fragments, ".gitkeep"]:
        (tmp_path / name).write_text("Description.\n")
    assert version_script.infer_bump(tmp_path) == expected_bump


@pytest.mark.parametrize(
    ("bump", "expected_version"),
    [("major", "4.0.0"), ("minor", "3.50.0"), ("patch", "3.49.13")],
)
def test_bump_version_resets_the_lower_numbers(bump, expected_version):
    assert version_script.bump_version("3.49.12", bump) == expected_version


def test_update_file_replaces_the_old_version_and_keeps_other_values(tmp_path):
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        "[project]\n"
        'name = "example"\n'
        'version = "3.49.12"\n'
        'dependencies = ["example-data==3.49.12"]\n'
        "\n"
        "[tool.example]\n"
        'version = "1.0.0"\n'
    )
    version_script.update_file(pyproject, "3.49.12", "3.50.0")
    assert pyproject.read_text() == (
        "[project]\n"
        'name = "example"\n'
        'version = "3.50.0"\n'
        'dependencies = ["example-data==3.49.12"]\n'
        "\n"
        "[tool.example]\n"
        'version = "1.0.0"\n'
    )
