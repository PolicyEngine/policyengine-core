"""The removal rule: .github/check_removed_names.py.

A pull request may remove a public name only once the release that first
warned about it is at least 90 days old, and only with a breaking changelog
fragment (rule core.compatibility.removed-names-waited). The check compares
the snapshot of public names at the merge base with the pull request's, and
reads the record of deprecated names at the merge base and the release dates
in CHANGELOG.md. A module that other packages can import counts as a name too, so the
check also compares the package's files.
"""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / ".github" / "check_removed_names.py"
PUBLIC_NAMES = Path("policyengine_core") / "_public_names"
RELEASED_ON = date(2026, 9, 1)
CHANGELOG = (
    "## [3.50.0] - 2026-09-01\n\n### Added\n\n- A change.\n\n\n"
    "## [3.49.0] - 2026-08-01 16:35:17\n\n### Added\n\n- A change.\n"
)
BASE_SNAPSHOT = {
    "modules": {
        "policyengine_core": ["Simulation", "old_function", "kept_function"],
        "policyengine_core.model_api": ["where"],
    },
    "classes": {"Simulation": ["calculate", "derivative"]},
    "deprecated": [],
}


def load_script():
    """Load .github/check_removed_names.py, a script rather than a package module."""
    spec = importlib.util.spec_from_file_location("check_removed_names", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


removal_check = load_script()


def record_text(*entries: tuple[str, str | None], kind: str = "function") -> str:
    """Return a record holding an entry of ``kind`` per (name, first_release)."""
    tables = []
    for name, first_release in entries:
        released = (
            "" if first_release is None else f'first_release = "{first_release}"\n'
        )
        tables.append(
            "[[deprecated_name]]\n"
            f'name = "{name}"\n'
            f'kind = "{kind}"\n'
            f"{released}"
            'replacement = "policyengine_core.kept_function"\n'
        )
    return "\n".join(tables)


def without(snapshot: dict, module: str, name: str) -> dict:
    """Return a copy of ``snapshot`` without ``name`` in ``module``."""
    copied = json.loads(json.dumps(snapshot))
    copied["modules"][module].remove(name)
    return copied


def check(record: str, removed: list[str], today: date, *, breaking: bool) -> list[str]:
    """Return the problems the rule finds with ``removed`` on ``today``."""
    names = removal_check.deprecated_names
    return removal_check.problems(
        removed,
        names.public_entries(names.read_record(record), BASE_SNAPSHOT),
        removal_check.release_dates(CHANGELOG),
        today,
        breaking=breaking,
    )


@pytest.mark.parametrize(
    ("days", "allowed"), [pytest.param(89, False, id="day-89"), (90, True)]
)
def test_a_name_may_go_90_days_after_the_release_that_first_warned(days, allowed):
    found = check(
        record_text(("policyengine_core.old_function", "3.50.0")),
        ["policyengine_core.old_function"],
        RELEASED_ON + timedelta(days=days),
        breaking=True,
    )
    if allowed:
        assert found == []
    else:
        assert len(found) == 1
        assert "2026-11-30" in found[0]
        assert "3.50.0" in found[0]


@pytest.mark.parametrize(
    "first_release",
    [pytest.param("next", id="unreleased"), pytest.param(None, id="never-warned")],
)
def test_an_entry_whose_warning_was_never_released_refuses_the_removal(first_release):
    found = check(
        record_text(("policyengine_core.old_function", first_release)),
        ["policyengine_core.old_function"],
        RELEASED_ON + timedelta(days=400),
        breaking=True,
    )
    assert len(found) == 1
    assert "policyengine_core.old_function" in found[0]
    assert "nothing has warned" in found[0]


def test_a_removal_without_a_record_entry_is_refused():
    found = check(
        record_text(("policyengine_core.other_function", "3.49.0")),
        ["policyengine_core.old_function"],
        RELEASED_ON + timedelta(days=400),
        breaking=True,
    )
    assert len(found) == 1
    assert "no entry" in found[0]


def test_a_first_release_missing_from_the_changelog_refuses_the_removal():
    found = check(
        record_text(("policyengine_core.old_function", "3.48.0")),
        ["policyengine_core.old_function"],
        RELEASED_ON + timedelta(days=400),
        breaking=True,
    )
    assert len(found) == 1
    assert "3.48.0" in found[0]
    assert "CHANGELOG.md" in found[0]


def test_a_removal_needs_a_breaking_fragment():
    found = check(
        record_text(("policyengine_core.old_function", "3.49.0")),
        ["policyengine_core.old_function"],
        RELEASED_ON + timedelta(days=400),
        breaking=False,
    )
    assert len(found) == 1
    assert "breaking" in found[0]


def test_a_class_member_matches_its_entry_through_the_public_class_path():
    found = check(
        record_text(("policyengine_core.Simulation.derivative", "3.49.0")),
        ["Simulation.derivative"],
        RELEASED_ON + timedelta(days=400),
        breaking=True,
    )
    assert found == []


def test_a_rename_counts_as_a_removal_and_an_addition():
    renamed = without(BASE_SNAPSHOT, "policyengine_core", "old_function")
    renamed["modules"]["policyengine_core"].append("new_function")
    renamed["classes"]["Simulation"] = ["calculate", "derivative_of"]
    assert removal_check.removed_names(BASE_SNAPSHOT, renamed) == [
        "Simulation.derivative",
        "policyengine_core.old_function",
    ]
    assert removal_check.removed_names(renamed, BASE_SNAPSHOT) == [
        "Simulation.derivative_of",
        "policyengine_core.new_function",
    ]


def test_a_name_marked_for_cores_own_use_needs_no_waiting_period():
    """Marking a public method ``@internal`` moves it, and the method still works."""
    marked = json.loads(json.dumps(BASE_SNAPSHOT))
    marked["classes"]["Simulation"].remove("derivative")
    marked["core_internal"] = {"Simulation": ["derivative"]}
    gone = json.loads(json.dumps(marked))
    del gone["core_internal"]
    renamed = {**marked, "core_internal": {"Simulation": ["derivative_of"]}}

    assert removal_check.removed_names(BASE_SNAPSHOT, marked) == []
    # A core-internal name isn't public, so it may go at any time.
    assert removal_check.removed_names(marked, gone) == []
    # The mark covers the name that has it, and no other.
    assert removal_check.removed_names(BASE_SNAPSHOT, renamed) == [
        "Simulation.derivative"
    ]


def test_a_removed_class_counts_once_not_once_per_member():
    removed_class = without(BASE_SNAPSHOT, "policyengine_core", "Simulation")
    del removed_class["classes"]["Simulation"]
    assert removal_check.removed_names(BASE_SNAPSHOT, removed_class) == [
        "policyengine_core.Simulation"
    ]


@pytest.mark.parametrize(
    ("base", "head", "removed"),
    [
        pytest.param(
            ["tools/old.py", "tools/__init__.py"],
            ["tools/__init__.py"],
            ["policyengine_core.tools.old"],
            id="module",
        ),
        pytest.param(
            ["charts/__init__.py", "charts/bar.py", "charts/styles/lines.py"],
            [],
            ["policyengine_core.charts"],
            id="package-counts-once",
        ),
        pytest.param(
            ["charts/__init__.py", "charts/bar.py", "charts/styles.py"],
            ["charts/styles.py"],
            ["policyengine_core.charts", "policyengine_core.charts.bar"],
            id="package-that-keeps-a-module",
        ),
        pytest.param(
            ["tools/old.py"],
            ["tools/new.py"],
            ["policyengine_core.tools.old"],
            id="rename",
        ),
        pytest.param(
            ["old.py"], ["old/__init__.py"], [], id="module-becomes-a-package"
        ),
        pytest.param(
            ["_old.py", "tools/_usage/scan.py", "tools/_usage/__init__.py"],
            [],
            [],
            id="private",
        ),
        pytest.param(
            ["country_template/tests/test_old.py", "charts/colours.json"],
            [],
            [],
            id="tests-and-other-files",
        ),
    ],
)
def test_a_module_that_is_gone_counts_as_removed(base, head, removed):
    files = [[f"policyengine_core/{name}" for name in names] for names in (base, head)]

    assert removal_check.removed_modules(*files) == removed


def test_release_dates_read_each_heading_with_or_without_a_time():
    assert removal_check.release_dates(CHANGELOG) == {
        "3.50.0": date(2026, 9, 1),
        "3.49.0": date(2026, 8, 1),
    }


OLD_FUNCTION = "policyengine_core.old_function"


def entries(*pairs: tuple[str, str | None]) -> dict:
    """Return the entries of record_text(*pairs), by name."""
    return removal_check.deprecated_names.read_record(record_text(*pairs))


@pytest.mark.parametrize(
    ("base", "head", "refused"),
    [
        pytest.param([], [(OLD_FUNCTION, "3.50.0")], True, id="added-released"),
        pytest.param([], [(OLD_FUNCTION, "next")], False, id="added-next"),
        pytest.param([], [(OLD_FUNCTION, None)], False, id="added-never-warned"),
        pytest.param(
            [(OLD_FUNCTION, "3.49.0")], [(OLD_FUNCTION, "3.49.0")], False, id="kept"
        ),
        pytest.param(
            [(OLD_FUNCTION, "next")],
            [(OLD_FUNCTION, "3.49.0")],
            True,
            id="next-to-released",
        ),
        pytest.param(
            [(OLD_FUNCTION, "3.50.0")],
            [(OLD_FUNCTION, "3.49.0")],
            True,
            id="released-to-earlier",
        ),
        pytest.param(
            [(OLD_FUNCTION, "3.49.0")],
            [(OLD_FUNCTION, "next")],
            False,
            id="released-to-next",
        ),
        pytest.param(
            [("policyengine_core.old_name", "3.49.0")],
            [(OLD_FUNCTION, "3.49.0")],
            True,
            id="renamed-with-its-release",
        ),
    ],
)
def test_a_new_or_changed_entry_must_say_next(base, head, refused):
    """Only the release writes a version into first_release.

    A pull request that wrote a released version could remove the name in
    the next pull request, without 90 days of warnings.
    """
    found = removal_check.first_release_problems(entries(*base), entries(*head))
    if refused:
        assert len(found) == 1
        assert OLD_FUNCTION in found[0]
        assert '"next"' in found[0]
    else:
        assert found == []


# Git settings for the temporary repositories: none of the user's or the
# system's, so a signing or hook setting can't change the commits.
GIT_ENVIRONMENT = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "Test",
    "GIT_AUTHOR_EMAIL": "test@example.com",
    "GIT_COMMITTER_NAME": "Test",
    "GIT_COMMITTER_EMAIL": "test@example.com",
}


def git(repository: Path, *arguments: str) -> None:
    """Run git in ``repository``, failing the test if git fails."""
    subprocess.run(
        ["git", *arguments],
        cwd=repository,
        env={**os.environ, **GIT_ENVIRONMENT},
        capture_output=True,
        check=True,
    )


def write_files(repository: Path, files: dict[Path, str]) -> None:
    """Write each file's text under ``repository``."""
    for relative, text in files.items():
        (repository / relative).parent.mkdir(parents=True, exist_ok=True)
        (repository / relative).write_text(text, encoding="utf-8")


def repository_with_base(tmp_path: Path, base_files: dict[Path, str]) -> Path:
    """Return a repository like core's checkout, with ``base_files`` on origin/master.

    It holds copies of the check, the scripts and module it loads, and core's
    pyproject.toml; HEAD is a branch from that commit.
    """
    repository = tmp_path / "repository"
    for relative in (
        Path(".github") / "check_removed_names.py",
        Path(".github") / "changelog_fragments.py",
        PUBLIC_NAMES / "deprecated_names.py",
        Path("pyproject.toml"),
    ):
        (repository / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / relative, repository / relative)
    write_files(repository, {Path("CHANGELOG.md"): CHANGELOG, **base_files})
    git(repository, "init", "--quiet", "--initial-branch=master")
    git(repository, "add", ".")
    git(repository, "commit", "--quiet", "-m", "Base")
    git(repository, "update-ref", "refs/remotes/origin/master", "HEAD")
    git(repository, "switch", "--quiet", "-c", "pull-request")
    return repository


def run_check(repository: Path) -> subprocess.CompletedProcess:
    """Run the check from the repository folder, as CI's check-changelog job does."""
    return subprocess.run(
        [sys.executable, ".github/check_removed_names.py"],
        cwd=repository,
        env={**os.environ, **GIT_ENVIRONMENT, "BASE_REF": "master"},
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("first_release", "fragment", "expected_status"),
    [
        pytest.param("3.49.0", "drop-old.breaking.md", 0, id="waited"),
        pytest.param("next", "drop-old.breaking.md", 1, id="not-released"),
        pytest.param("3.49.0", "drop-old.removed.md", 1, id="not-breaking"),
    ],
)
def test_the_check_compares_the_merge_base_with_the_pull_request(
    tmp_path, first_release, fragment, expected_status
):
    """The check reads the base's snapshot and record with git, as in CI."""
    repository = repository_with_base(
        tmp_path,
        {
            PUBLIC_NAMES / "public_names.json": json.dumps(BASE_SNAPSHOT),
            PUBLIC_NAMES / "deprecated_names.toml": record_text(
                ("policyengine_core.old_function", first_release)
            ),
        },
    )
    head = without(BASE_SNAPSHOT, "policyengine_core", "old_function")
    write_files(
        repository,
        {
            PUBLIC_NAMES / "public_names.json": json.dumps(head),
            Path("changelog.d") / fragment: "Removed old_function.\n",
        },
    )
    git(repository, "add", ".")
    git(repository, "commit", "--quiet", "-m", "Remove old_function")

    result = run_check(repository)

    assert result.returncode == expected_status, result.stdout + result.stderr
    assert "policyengine_core.old_function" in result.stdout


def test_the_check_passes_before_the_base_has_a_snapshot(tmp_path):
    repository = repository_with_base(tmp_path, {Path("README.md"): "Core.\n"})
    write_files(
        repository,
        {PUBLIC_NAMES / "public_names.json": json.dumps(BASE_SNAPSHOT)},
    )

    result = run_check(repository)

    assert result.returncode == 0, result.stdout + result.stderr


def test_the_check_refuses_a_pull_request_that_deletes_the_snapshot(tmp_path):
    repository = repository_with_base(
        tmp_path, {PUBLIC_NAMES / "public_names.json": json.dumps(BASE_SNAPSHOT)}
    )
    (repository / PUBLIC_NAMES / "public_names.json").unlink()

    result = run_check(repository)

    assert result.returncode == 1
    assert "public_names.json" in result.stdout


@pytest.mark.parametrize(
    ("base_has_record", "first_release", "expected_status"),
    [
        pytest.param(True, "3.50.0", 1, id="released"),
        pytest.param(True, "next", 0, id="next"),
        pytest.param(False, "3.50.0", 0, id="record-added-by-the-pull-request"),
    ],
)
def test_the_check_refuses_an_entry_added_with_a_released_first_release(
    tmp_path, base_has_record, first_release, expected_status
):
    """A pull request's new entry says next, unless the merge base has no record.

    The pull request that adds the record lists warnings that earlier
    releases shipped, so it gives their releases.
    """
    base_files = {PUBLIC_NAMES / "public_names.json": json.dumps(BASE_SNAPSHOT)}
    if base_has_record:
        base_files[PUBLIC_NAMES / "deprecated_names.toml"] = record_text(
            (OLD_FUNCTION, "3.49.0")
        )
    repository = repository_with_base(tmp_path, base_files)
    write_files(
        repository,
        {
            PUBLIC_NAMES / "deprecated_names.toml": record_text(
                (OLD_FUNCTION, "3.49.0"),
                ("policyengine_core.kept_function", first_release),
            )
        },
    )
    git(repository, "add", ".")
    git(repository, "commit", "--quiet", "-m", "Deprecate kept_function")

    result = run_check(repository)

    assert result.returncode == expected_status, result.stdout + result.stderr
    if expected_status:
        assert "policyengine_core.kept_function" in result.stdout


def merge_into_moved_base(repository: Path, base_files: dict[Path, str]) -> None:
    """Check out the pull request merged into a base branch that moved on, as CI does.

    ``base_files`` are committed to master after the pull request's branch
    left it, origin/master points there, and HEAD is the merge commit.
    """
    git(repository, "switch", "--quiet", "master")
    write_files(repository, base_files)
    git(repository, "add", ".")
    git(repository, "commit", "--quiet", "-m", "Base moves on")
    git(repository, "update-ref", "refs/remotes/origin/master", "HEAD")
    git(repository, "switch", "--quiet", "--detach")
    git(repository, "merge", "--quiet", "--no-ff", "-m", "Merge", "pull-request")


@pytest.mark.parametrize(
    ("fragment", "expected_status"),
    [
        pytest.param("drop-old.breaking.md", 0, id="added-by-the-pull-request"),
        pytest.param("drop-old.removed.md", 1, id="only-on-the-base-branch"),
    ],
)
def test_on_a_merge_commit_only_the_pull_requests_fragments_count(
    tmp_path, fragment, expected_status
):
    """CI checks out the pull request merged into the base branch's tip.

    The merge base is then that tip. A breaking fragment that the base branch
    already holds, waiting for its release, doesn't count for the pull
    request.
    """
    repository = repository_with_base(
        tmp_path,
        {
            PUBLIC_NAMES / "public_names.json": json.dumps(BASE_SNAPSHOT),
            PUBLIC_NAMES / "deprecated_names.toml": record_text(
                (OLD_FUNCTION, "3.49.0")
            ),
        },
    )
    head = without(BASE_SNAPSHOT, "policyengine_core", "old_function")
    write_files(
        repository,
        {
            PUBLIC_NAMES / "public_names.json": json.dumps(head),
            Path("changelog.d") / fragment: "Removed old_function.\n",
        },
    )
    git(repository, "add", ".")
    git(repository, "commit", "--quiet", "-m", "Remove old_function")
    merge_into_moved_base(
        repository,
        {Path("changelog.d") / "other-change.breaking.md": "Removed another name.\n"},
    )

    result = run_check(repository)

    assert result.returncode == expected_status, result.stdout + result.stderr
    assert OLD_FUNCTION in result.stdout


RECORD_FILE = PUBLIC_NAMES / "deprecated_names.toml"
SNAPSHOT_FILE = PUBLIC_NAMES / "public_names.json"


def test_the_check_refuses_a_pull_request_that_deletes_the_record(tmp_path):
    repository = repository_with_base(
        tmp_path,
        {
            SNAPSHOT_FILE: json.dumps(BASE_SNAPSHOT),
            RECORD_FILE: record_text((OLD_FUNCTION, "3.49.0")),
        },
    )
    (repository / RECORD_FILE).unlink()

    result = run_check(repository)

    assert result.returncode == 1
    assert "deprecated_names.toml" in result.stdout


def test_the_check_reads_a_base_record_that_this_reader_refuses(tmp_path):
    """The merge base's record passed its own tests when it merged.

    A pull request that makes the reader stricter, and corrects the record,
    is still compared with the base's record, which its reader refuses: here
    two entries whose covered_by name each other.
    """
    kept = "policyengine_core.kept_function"
    base_record = (
        f'{record_text((OLD_FUNCTION, "3.49.0"))}covered_by = "{kept}"\n\n'
        f'{record_text((kept, "3.49.0"))}covered_by = "{OLD_FUNCTION}"\n'
    )
    repository = repository_with_base(
        tmp_path,
        {SNAPSHOT_FILE: json.dumps(BASE_SNAPSHOT), RECORD_FILE: base_record},
    )
    head = without(BASE_SNAPSHOT, "policyengine_core", "old_function")
    write_files(
        repository,
        {
            SNAPSHOT_FILE: json.dumps(head),
            RECORD_FILE: record_text((kept, "3.49.0")),
            Path("changelog.d") / "drop-old.breaking.md": "Removed old_function.\n",
        },
    )
    git(repository, "add", ".")
    git(repository, "commit", "--quiet", "-m", "Remove old_function")

    result = run_check(repository)

    assert result.returncode == 0, result.stdout + result.stderr
    assert OLD_FUNCTION in result.stdout


@pytest.mark.parametrize("checkout", ["merge-commit", "branch-that-merged-the-base"])
def test_a_release_on_the_base_branch_isnt_the_pull_requests_change(tmp_path, checkout):
    """The release fills next on the base branch after the pull request left it.

    The pull request adds an entry with next. Whether CI checks out the merge
    commit, or the branch merges the base branch in, the filled entry is the
    same at the merge base and in the pull request.
    """
    repository = repository_with_base(
        tmp_path,
        {
            SNAPSHOT_FILE: json.dumps(BASE_SNAPSHOT),
            RECORD_FILE: record_text((OLD_FUNCTION, "next")),
        },
    )
    kept = "policyengine_core.kept_function"
    write_files(
        repository, {RECORD_FILE: record_text((kept, "next"), (OLD_FUNCTION, "next"))}
    )
    git(repository, "add", ".")
    git(repository, "commit", "--quiet", "-m", "Deprecate kept_function")
    released = {RECORD_FILE: record_text((OLD_FUNCTION, "3.50.0"))}
    if checkout == "merge-commit":
        merge_into_moved_base(repository, released)
    else:
        git(repository, "switch", "--quiet", "master")
        write_files(repository, released)
        git(repository, "add", ".")
        git(repository, "commit", "--quiet", "-m", "Release 3.50.0")
        git(repository, "update-ref", "refs/remotes/origin/master", "HEAD")
        git(repository, "switch", "--quiet", "pull-request")
        git(repository, "merge", "--quiet", "--no-edit", "master")

    result = run_check(repository)

    assert result.returncode == 0, result.stdout + result.stderr
    merged = (repository / RECORD_FILE).read_text(encoding="utf-8")
    assert merged == record_text((kept, "next"), (OLD_FUNCTION, "3.50.0"))


def test_the_check_reports_a_record_the_pull_request_makes_unreadable(tmp_path):
    repository = repository_with_base(
        tmp_path,
        {
            SNAPSHOT_FILE: json.dumps(BASE_SNAPSHOT),
            RECORD_FILE: record_text((OLD_FUNCTION, "3.49.0")),
        },
    )
    unreadable = record_text((OLD_FUNCTION, "3.49.0")).replace(
        '"function"', '"variable"'
    )
    write_files(repository, {RECORD_FILE: unreadable})
    git(repository, "add", ".")
    git(repository, "commit", "--quiet", "-m", "Break the record")

    result = run_check(repository)

    assert result.returncode == 1, result.stdout + result.stderr
    assert "can't be read" in result.stdout
    assert "variable" in result.stdout


IMPORT_PATHS = (
    "[import_paths]\n"
    'kept = ["policyengine_core.country_template"]\n'
    "[import_paths.no_public_path]\n"
    '"policyengine_core.old_module" = "Write your own."\n'
)
OLD_MODULE = Path("policyengine_core") / "old_module.py"


@pytest.mark.parametrize(
    ("record", "expected"),
    [
        pytest.param(IMPORT_PATHS, "no entry for it", id="no-entry-of-its-own"),
        pytest.param(
            record_text(("policyengine_core.old_module", "next"), kind="module"),
            "nothing has warned yet",
            id="not-released",
        ),
        pytest.param(
            record_text(("policyengine_core.old_module", "3.49.0"), kind="module"),
            None,
            id="waited",
        ),
        pytest.param(
            record_text(("policyengine_core.old_module", "3.49.0")),
            "no entry for it",
            id="entry-of-a-function",
        ),
    ],
)
@pytest.mark.parametrize("has_snapshot", [True, False])
def test_the_check_reads_the_modules_that_a_pull_request_removes(
    tmp_path, record, expected, has_snapshot
):
    """[import_paths] deprecates every internal module, but none of them warns yet."""
    base_files = {OLD_MODULE: "", RECORD_FILE: record}
    if has_snapshot:
        base_files[SNAPSHOT_FILE] = json.dumps(BASE_SNAPSHOT)
    repository = repository_with_base(tmp_path, base_files)
    write_files(repository, {Path("changelog.d") / "drop.breaking.md": "Removed.\n"})
    git(repository, "rm", "--quiet", OLD_MODULE.as_posix())
    git(repository, "add", ".")
    git(repository, "commit", "--quiet", "-m", "Remove old_module")

    result = run_check(repository)

    assert result.returncode == (0 if expected is None else 1), result.stdout
    assert "policyengine_core.old_module" in result.stdout
    if expected is not None:
        assert expected in result.stdout
