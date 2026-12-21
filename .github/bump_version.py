"""Infer semver bump from towncrier fragment types and update version.

The fragments are read through .github/changelog_fragments.py, as the
pull-request check reads them: the script stops, naming each file, when
changelog.d holds anything that isn't a fragment. With no fragment there is
nothing to release: the script says so and changes no file.
"""

import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType


def load_changelog_fragments() -> ModuleType:
    """Load .github/changelog_fragments.py from this script's folder, by its path.

    This works when the release runs the script and when a test loads it by
    path; a plain import would find the module only in the first case.
    """
    location = Path(__file__).with_name("changelog_fragments.py")
    spec = importlib.util.spec_from_file_location("changelog_fragments", location)
    if spec is None or spec.loader is None:
        message = f"Could not load {location}"
        raise ImportError(message)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


changelog_fragments = load_changelog_fragments()


def get_current_version(pyproject_path: Path) -> str:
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
    major, minor, patch = (int(x) for x in version.split("."))
    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def update_file(path: Path, old_version: str, new_version: str):
    text = path.read_text()
    updated = text.replace(
        f'version = "{old_version}"',
        f'version = "{new_version}"',
    )
    if updated != text:
        path.write_text(updated)
        print(f"  Updated {path}")


def fill_first_release(record: Path, version: str) -> None:
    """Write ``version`` into each entry of ``record`` whose first_release is next.

    The interface only: the next commit writes it.
    """
    del record, version


def main(root: Path | None = None):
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


if __name__ == "__main__":
    main()
