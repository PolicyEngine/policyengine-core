"""Infer semver bump from towncrier fragment types and update version.

The fragments are read through .github/changelog_fragments.py, as the
pull-request check reads them: the script stops, naming each file, when
changelog.d holds anything that isn't a fragment. With no fragment there is
nothing to release: the script says so and changes no file.

A release also writes its version into each entry of the record of deprecated
names whose first_release is "next" (fill_first_release): a deprecation's pull
request can't know the release that first warns, and the removal rule counts
90 days from it (rule core.compatibility.removed-names-waited). The version
commit adds every file the release changes.
"""

import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType


def load_by_path(name: str, location: Path) -> ModuleType:
    """Load the module at ``location`` by its path.

    This works when the release runs the script and when a test loads it by
    path; a plain import would find changelog_fragments.py only in the first
    case, and the release doesn't install core.
    """
    spec = importlib.util.spec_from_file_location(name, location)
    if spec is None or spec.loader is None:
        message = f"Could not load {location}"
        raise ImportError(message)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


changelog_fragments = load_by_path(
    "changelog_fragments", Path(__file__).with_name("changelog_fragments.py")
)
# The record of deprecated names and its reader, from the repository root.
PUBLIC_NAMES = Path("policyengine_core") / "_public_names"
RECORD = PUBLIC_NAMES / "deprecated_names.toml"
deprecated_names = load_by_path(
    "deprecated_names",
    Path(__file__).resolve().parent.parent / PUBLIC_NAMES / "deprecated_names.py",
)


def get_current_version(pyproject_path: Path) -> str:
    """Return the ``X.Y.Z`` version that ``pyproject_path`` sets as ``version``.

    Reads the first ``version = "X.Y.Z"`` entry at the start of a text line.
    Prints an error to stderr and exits with status 1 when the file has none.
    """
    text = pyproject_path.read_text()
    match = re.search(r'^version\s*=\s*"(\d+\.\d+\.\d+)"', text, re.MULTILINE)
    if not match:
        print(
            "Could not find version in pyproject.toml",
            file=sys.stderr,
        )
        sys.exit(1)
    return match.group(1)


def infer_bump(changelog_dir: Path) -> str | None:
    """Return "major", "minor" or "patch" from the fragments, or None without any.

    Exits with status 1, naming each file, when ``changelog_dir`` holds
    anything that isn't a fragment.
    """
    return changelog_fragments.release_bump(changelog_dir)


def bump_version(version: str, bump: str) -> str:
    """Return the ``X.Y.Z`` ``version`` raised by a "major", "minor" or patch ``bump``.

    Any ``bump`` other than "major" or "minor" raises the patch number. A major
    or minor bump resets the numbers after it to 0.
    """
    major, minor, patch = (int(x) for x in version.split("."))
    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def update_file(path: Path, old_version: str, new_version: str) -> None:
    """Replace ``old_version`` with ``new_version`` in the file at ``path``.

    Replaces every ``version = "<old_version>"`` in the file's text. Writes the
    file and prints its path only when the text changed.
    """
    text = path.read_text()
    updated = text.replace(
        f'version = "{old_version}"',
        f'version = "{new_version}"',
    )
    if updated != text:
        path.write_text(updated)
        print(f"  Updated {path}")


def fill_first_release(record: Path, version: str) -> None:
    """Write ``version`` into each entry of ``record`` whose first_release is "next".

    The record's reader rewrites the text (deprecated_names.with_first_release),
    and raises ValueError, stopping the release, if an entry still says next.
    """
    text = record.read_text(encoding="utf-8")
    filled = deprecated_names.with_first_release(text, version)
    if filled != text:
        record.write_text(filled, encoding="utf-8")
        print(f"  Updated {record}")


def main(root: Path | None = None) -> None:
    """Bump the version in the repository's pyproject.toml from its changelog fragments.

    Reads the current version and the bump the fragments in changelog.d ask for,
    prints the old and new versions and writes the new one to pyproject.toml, then
    writes it into each entry of the record of deprecated names whose
    first_release is "next" (fill_first_release). ``root`` is the repository's
    folder, by default the one above .github. With no fragment it prints that
    there is nothing to release and changes no file.
    """
    root = root or Path(__file__).resolve().parent.parent
    pyproject = root / "pyproject.toml"
    changelog_dir = root / "changelog.d"

    current = get_current_version(pyproject)
    bump = infer_bump(changelog_dir)
    if bump is None:
        print("No changelog fragments: nothing to release")
        return
    new = bump_version(current, bump)

    print(f"Version: {current} -> {new} ({bump})")

    update_file(pyproject, current, new)
    fill_first_release(root / RECORD, new)


if __name__ == "__main__":
    main()
