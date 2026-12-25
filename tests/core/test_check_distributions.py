"""What make build publishes: .github/check_distributions.py.

make build builds the source archive and the wheel into dist/, runs twine check
--strict on them, then this script, which refuses a dist/ folder that doesn't
hold exactly one archive and one wheel at pyproject.toml's version, an archive
holding anything but the package and its build files, a wheel without the
files core reads once installed, the record of deprecated names and the
snapshot of its public names, and a wheel that doesn't install and run
outside the checkout.
"""

import importlib.util
import io
import os
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / ".github" / "check_distributions.py"
VERSION = "1.2.3"
ARCHIVE_NAME = f"policyengine_core-{VERSION}.tar.gz"
WHEEL_NAME = f"policyengine_core-{VERSION}-py3-none-any.whl"
FOLDER = f"policyengine_core-{VERSION}"
# What hatchling writes into core's source archive with the only-include list.
PACKAGE_ONLY = [
    f"{FOLDER}/.gitignore",
    f"{FOLDER}/CHANGELOG.md",
    f"{FOLDER}/LICENSE",
    f"{FOLDER}/PKG-INFO",
    f"{FOLDER}/README.md",
    f"{FOLDER}/policyengine_core/__init__.py",
    f"{FOLDER}/policyengine_core/scripts/policyengine_command.py",
    f"{FOLDER}/pyproject.toml",
]
DEPRECATED_NAMES_FILE = "policyengine_core/_public_names/deprecated_names.toml"
PUBLIC_NAMES_FILE = "policyengine_core/_public_names/public_names.json"
SHARED_RULES_FILE = "policyengine_core/tools/_rules/shared_rules.toml"
# The files core reads once installed, which the wheel must hold.
DATA_FILES = [DEPRECATED_NAMES_FILE, PUBLIC_NAMES_FILE, SHARED_RULES_FILE]
# What the wheel holds in these tests: a module, and the files core reads once
# installed.
WHEEL_ENTRIES = ["policyengine_core/__init__.py", *DATA_FILES]


def load_script():
    """Load .github/check_distributions.py, a script rather than a package module."""
    spec = importlib.util.spec_from_file_location("check_distributions", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_archive(path: Path, names: list[str]) -> Path:
    """Write a gzipped tar archive at ``path`` holding a small file at each name."""
    with tarfile.open(path, "w:gz") as archive:
        for name in names:
            content = f"{name}\n".encode()
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    return path


def write_wheel(path: Path, names: list[str]) -> Path:
    """Write a wheel, a zip file, at ``path`` holding a small file at each name."""
    with zipfile.ZipFile(path, "w") as wheel:
        for name in names:
            wheel.writestr(name, f"{name}\n")
    return path


def test_an_archive_holding_files_outside_the_package_is_refused(tmp_path):
    distributions = load_script()
    outside = [
        f"{FOLDER}/.github/workflows/pr.yaml",
        f"{FOLDER}/AGENTS.md",
        f"{FOLDER}/policyengine_core/../tests/test_holder.py",
        f"{FOLDER}/policyengine_core_extra/module.py",
        f"{FOLDER}/scripts/rules/guard.py",
        f"{FOLDER}/tests/core/test_holder.py",
        f"{FOLDER}/uv.lock",
        "other-folder/README.md",
    ]
    archive = write_archive(tmp_path / ARCHIVE_NAME, PACKAGE_ONLY + outside)

    assert distributions.unexpected_archive_entries(archive) == sorted(outside)


def test_an_archive_holding_only_the_package_passes(tmp_path):
    distributions = load_script()
    # tar archives may list folders as entries of their own.
    archive = write_archive(
        tmp_path / ARCHIVE_NAME,
        [FOLDER, f"{FOLDER}/policyengine_core", *PACKAGE_ONLY],
    )

    assert distributions.unexpected_archive_entries(archive) == []


@pytest.mark.parametrize(
    ("files", "named"),
    [
        pytest.param([WHEEL_NAME], [ARCHIVE_NAME], id="no-archive"),
        pytest.param([ARCHIVE_NAME], [WHEEL_NAME], id="no-wheel"),
        pytest.param(
            [ARCHIVE_NAME, WHEEL_NAME, "policyengine_core-1.2.2-py3-none-any.whl"],
            ["policyengine_core-1.2.2-py3-none-any.whl"],
            id="older-wheel",
        ),
        pytest.param(
            [ARCHIVE_NAME, WHEEL_NAME, "policyengine_core-1.2.3.zip"],
            ["policyengine_core-1.2.3.zip"],
            id="second-archive",
        ),
        pytest.param(
            [
                "policyengine_core-1.2.4.tar.gz",
                "policyengine_core-1.2.4-py3-none-any.whl",
            ],
            [ARCHIVE_NAME, WHEEL_NAME, "policyengine_core-1.2.4.tar.gz"],
            id="another-version",
        ),
    ],
)
def test_a_missing_or_second_distribution_is_refused(tmp_path, files, named):
    distributions = load_script()
    dist = tmp_path / "dist"
    dist.mkdir()
    for name in files:
        (dist / name).write_bytes(b"distribution")
    # uv build writes a .gitignore into its output folder. twine check dist/*
    # and the PyPI upload leave hidden files out, so the check does.
    (dist / ".gitignore").write_text("*\n")

    with pytest.raises(distributions.DistributionError) as refusal:
        distributions.find_distributions(dist, VERSION)
    for name in named:
        assert name in str(refusal.value)

    (dist / ARCHIVE_NAME).write_bytes(b"distribution")
    (dist / WHEEL_NAME).write_bytes(b"distribution")
    for path in dist.iterdir():
        if path.name not in {ARCHIVE_NAME, WHEEL_NAME, ".gitignore"}:
            path.unlink()
    assert distributions.find_distributions(dist, VERSION) == (
        dist / ARCHIVE_NAME,
        dist / WHEEL_NAME,
    )


def test_the_check_allows_what_the_build_includes():
    distributions = load_script()
    settings = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    only_include = settings["tool"]["hatch"]["build"]["targets"]["sdist"][
        "only-include"
    ]

    # hatchling adds the root .gitignore to every source archive, and writes
    # the PKG-INFO metadata file.
    assert {*only_include, ".gitignore", "PKG-INFO"} == {
        entry.rstrip("/") for entry in distributions.ARCHIVE_CONTENTS
    }


def test_the_install_check_runs_the_wheel_outside_the_checkout(tmp_path, monkeypatch):
    distributions = load_script()
    wheel = tmp_path / WHEEL_NAME
    wheel.write_bytes(b"wheel")
    # CI and uv run set UV_ variables of their own; the test sets its own one.
    for name in [name for name in os.environ if name.startswith("UV_")]:
        monkeypatch.delenv(name)
    for name, value in {
        "PATH": "/usr/bin",
        "HOME": "/home/builder",
        "UV_CACHE_DIR": "/home/builder/.cache/uv",
        "ACTIONS_ID_TOKEN_REQUEST_TOKEN": "request-token",
        "ACTIONS_ID_TOKEN_REQUEST_URL": "https://token.example",
        "VIRTUAL_ENV": str(ROOT / ".venv"),
        "PYTHONPATH": str(ROOT),
    }.items():
        monkeypatch.setenv(name, value)
    calls = []

    def record(command, **options):
        calls.append((command, options))
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(distributions.subprocess, "run", record)

    distributions.check_clean_install(wheel)

    commands = [command for command, _ in calls]
    working_directory = Path(calls[0][1]["cwd"])
    environment = working_directory / "venv"
    scripts = environment / ("Scripts" if os.name == "nt" else "bin")
    suffix = ".exe" if os.name == "nt" else ""
    assert commands == [
        ["uv", "venv", "--python", sys.executable, str(environment)],
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(scripts / f"python{suffix}"),
            str(wheel.resolve()),
        ],
        # Full paths: the checkout's own Python and policyengine-core come
        # first on PATH under uv run.
        [str(scripts / f"python{suffix}"), "-c", "import policyengine_core"],
        [str(scripts / f"policyengine-core{suffix}"), "--help"],
        [str(scripts / f"policyengine-core{suffix}"), "rules", "--help"],
    ]
    # python -c puts its working directory first on sys.path, so each command
    # runs from a temporary directory outside the checkout.
    assert not working_directory.resolve().is_relative_to(ROOT)
    for _, options in calls:
        assert Path(options["cwd"]) == working_directory
        assert options["env"] == {
            "PATH": "/usr/bin",
            "HOME": "/home/builder",
            "UV_CACHE_DIR": "/home/builder/.cache/uv",
        }


@pytest.mark.parametrize(
    ("outside_entries", "install_error"),
    [
        pytest.param([], None, id="passes"),
        pytest.param(
            [f"{FOLDER}/tests/core/test_example.py"],
            None,
            id="file-outside-the-package",
        ),
        pytest.param([], "uv pip install failed", id="failed-install"),
    ],
)
def test_the_check_installs_only_a_package_only_archive_and_fails_on_errors(
    tmp_path, monkeypatch, capsys, outside_entries, install_error
):
    """The check stops before the install when the archive holds another file."""
    distributions = load_script()
    dist = tmp_path / "dist"
    dist.mkdir()
    write_archive(dist / ARCHIVE_NAME, [*PACKAGE_ONLY, *outside_entries])
    write_wheel(dist / WHEEL_NAME, WHEEL_ENTRIES)
    installs = []

    def record_install(wheel_path):
        installs.append(wheel_path.name)
        if install_error:
            raise distributions.DistributionError(install_error)

    monkeypatch.setattr(distributions, "project_version", lambda: VERSION)
    monkeypatch.setattr(distributions, "check_clean_install", record_install)

    exit_status = distributions.main(dist)

    assert installs == ([] if outside_entries else [WHEEL_NAME])
    assert exit_status == (1 if outside_entries or install_error else 0)
    errors = [
        text_line
        for text_line in capsys.readouterr().out.splitlines()
        if text_line.startswith("::error::")
    ]
    assert len(errors) == exit_status


@pytest.mark.parametrize(
    "missing_file", DATA_FILES, ids=["deprecated-names", "public-names", "shared-rules"]
)
def test_a_wheel_without_a_file_core_reads_once_installed_is_refused(
    missing_file, tmp_path, monkeypatch, capsys
):
    """The wheel holds each file core reads once installed.

    warn_deprecated takes each warning's message from the record of deprecated
    names, read_public_names() reads the snapshot of public names, and
    policyengine-core rules reads the shared rules. The check refuses a wheel
    without one of them, naming only that file, before the install, and refuses
    a wheel that isn't a zip file.
    """
    distributions = load_script()
    dist = tmp_path / "dist"
    dist.mkdir()
    write_archive(dist / ARCHIVE_NAME, PACKAGE_ONLY)
    write_wheel(
        dist / WHEEL_NAME, [name for name in WHEEL_ENTRIES if name != missing_file]
    )
    installs = []
    monkeypatch.setattr(distributions, "project_version", lambda: VERSION)
    monkeypatch.setattr(distributions, "check_clean_install", installs.append)

    exit_status = distributions.main(dist)

    assert exit_status == 1
    assert installs == []
    output = capsys.readouterr().out
    assert missing_file in output
    assert [name for name in DATA_FILES if name in output] == [missing_file]

    write_wheel(dist / WHEEL_NAME, WHEEL_ENTRIES)
    assert distributions.main(dist) == 0
    assert installs == [dist / WHEEL_NAME]

    capsys.readouterr()
    (dist / WHEEL_NAME).write_bytes(b"not a zip file")
    assert distributions.main(dist) == 1
    assert installs == [dist / WHEEL_NAME]
    assert "is not a zip file" in capsys.readouterr().out
