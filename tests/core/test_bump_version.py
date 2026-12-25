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


RECORD = (
    "# The record of deprecated names.\n"
    "\n"
    "[[deprecated_name]]\n"
    'name = "policyengine_core.example.released"\n'
    'kind = "function"\n'
    'first_release = "3.49.0"\n'
    'replacement = "policyengine_core.example.new"\n'
    "\n"
    "[[deprecated_name]]\n"
    'name = "policyengine_core.example.unreleased"\n'
    'kind = "function"\n'
    'first_release   =  "next"\n'
    'replacement = "policyengine_core.example.new"\n'
    "\n"
    "[[deprecated_name]]\n"
    'name = "policyengine_core.example.Old.attribute"\n'
    'kind = "attribute"\n'
    'first_release = "next"\n'
    'replacement = "policyengine_core.example.new"\n'
)


def test_fill_first_release_leaves_no_next(tmp_path):
    """The release writes its version into every entry that still says next."""
    record = tmp_path / "deprecated_names.toml"
    record.write_text(RECORD, encoding="utf-8")

    version_script.fill_first_release(record, "3.50.0")

    filled = record.read_text(encoding="utf-8")
    assert '"next"' not in filled
    assert filled == (
        RECORD.replace(
            'first_release   =  "next"', 'first_release   =  "3.50.0"'
        ).replace('first_release = "next"', 'first_release = "3.50.0"')
    )


def test_fill_first_release_fills_a_single_quoted_next(tmp_path):
    """TOML reads 'next' in single quotes as next too, so the release fills it."""
    record = tmp_path / "deprecated_names.toml"
    record.write_text(RECORD.replace('"next"', "'next'"), encoding="utf-8")

    version_script.fill_first_release(record, "3.50.0")

    assert record.read_text(encoding="utf-8") == RECORD.replace('"next"', '"3.50.0"')


def test_main_bumps_the_version_and_fills_the_record(tmp_path):
    """One release run raises the version and fills in the record's next."""
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "example"\nversion = "3.49.12"\n', encoding="utf-8"
    )
    changelog = tmp_path / "changelog.d"
    changelog.mkdir()
    (changelog / "new-helper.added.md").write_text("Added.\n", encoding="utf-8")
    record = tmp_path / "policyengine_core" / "_public_names" / "deprecated_names.toml"
    record.parent.mkdir(parents=True)
    record.write_text(RECORD, encoding="utf-8")

    version_script.main(tmp_path)

    assert 'version = "3.50.0"' in (tmp_path / "pyproject.toml").read_text()
    filled = record.read_text(encoding="utf-8")
    assert '"next"' not in filled
    assert filled.count('"3.50.0"') == 2
