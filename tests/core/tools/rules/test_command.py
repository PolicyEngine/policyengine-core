"""Tests for ``policyengine-core rules``: what each command prints and returns."""

from __future__ import annotations

import contextlib
import shutil
import subprocess
from typing import TYPE_CHECKING

import pytest

from policyengine_core.scripts import policyengine_command
from tests.core.tools.rules.support import Repo

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    RunCommand = Callable[..., tuple[int, list[str], list[str]]]


@pytest.fixture
def run_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> RunCommand:
    """Run ``policyengine-core`` with arguments, with no base branch in the environment.

    The result is the exit code, the lines printed and the lines written to
    standard error.
    """
    monkeypatch.delenv("GITHUB_BASE_REF", raising=False)

    def run(*arguments: str) -> tuple[int, list[str], list[str]]:
        monkeypatch.setattr("sys.argv", ["policyengine-core", *arguments])
        with pytest.raises(SystemExit) as stopped:
            policyengine_command.main()
        assert isinstance(stopped.value.code, int)
        printed = capsys.readouterr()
        return stopped.value.code, printed.out.splitlines(), printed.err.splitlines()

    return run


NO_BASE_NOTE = (
    "note: no base ref (set --base-ref or GITHUB_BASE_REF); baseline comparison skipped"
)
DUPLICATE_CATEGORY = (
    "  - [registry] schema: duplicate category 'layers'. "
    "Fix: give each category a unique id."
)
COMMANDS = ["validate", "render", "guard"]


def with_duplicate_category(repo: Repo) -> None:
    """Append a second category with an existing id, which validation rejects."""
    repo.write(
        "rules/registry.toml",
        repo.read("rules/registry.toml")
        + '\n[[category]]\nid = "layers"\ntitle = "Layers again"\n',
    )


def test_guard_runs_on_another_repository(run_command: RunCommand) -> None:
    with Repo() as repo:
        with contextlib.chdir(repo.root / "pkg"):
            valid = run_command("rules", "guard")
        repo.edit("tests/unit/test_boundaries.py", "test_no_http", "test_renamed")
        invalid = run_command("rules", "guard", "--root", str(repo.root))
    assert valid == (0, [NO_BASE_NOTE, "rules: passed"], [])
    assert invalid == (
        1,
        [
            NO_BASE_NOTE,
            (
                "  - [ex.layers.services-no-http] enforcer: "
                "tests/unit/test_boundaries.py has no test "
                "'TestServices::test_no_http'. Fix: point enforcer.nodes at an "
                "existing test, or restore the test."
            ),
            (
                "  - [registry] hidden-rule: guard test "
                "tests/unit/test_boundaries.py::TestServices::test_renamed is not "
                "referenced by any rule. Fix: add it to a pytest rule's nodes, or to "
                "discovery.ignore_tests with a reason."
            ),
            "rules: failed",
        ],
        [],
    )


@pytest.mark.parametrize("command", COMMANDS)
def test_a_repository_without_a_registry_is_a_usage_error(
    run_command: RunCommand, tmp_path: Path, command: str
) -> None:
    named = run_command("rules", command, "--root", str(tmp_path))
    with contextlib.chdir(tmp_path):
        looked_for = run_command("rules", command)
    prefix = "policyengine-core rules: "
    assert named == (2, [], [f"{prefix}{tmp_path} has no rules/registry.toml"])
    assert looked_for == (
        2,
        [],
        [
            (
                f"{prefix}no rules/registry.toml in {tmp_path} or a "
                "folder above it; name the repository's folder with --root"
            )
        ],
    )
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "arguments",
    [(), ("other",), ("validate", "--base-ref", "main"), ("guard", "--unknown")],
)
def test_a_wrong_argument_is_a_usage_error(
    run_command: RunCommand, arguments: tuple[str, ...]
) -> None:
    code, printed, errors = run_command("rules", *arguments)
    assert (code, printed) == (2, [])
    assert errors[0].startswith("usage: ")


def test_validate_passes_a_valid_registry(run_command: RunCommand) -> None:
    with Repo() as repo:
        result = run_command("rules", "validate", "--root", str(repo.root))
    assert result == (0, ["rules: passed"], [])


def test_validate_lists_the_violations(run_command: RunCommand) -> None:
    with Repo(render=False) as repo:
        with_duplicate_category(repo)
        result = run_command("rules", "validate", "--root", str(repo.root))
    assert result == (1, [DUPLICATE_CATEGORY, "rules: failed"], [])


def test_render_writes_both_views(run_command: RunCommand) -> None:
    with Repo(render=False) as repo:
        result = run_command("rules", "render", "--root", str(repo.root))
        assert result == (0, ["wrote docs/generated/rules.md", "wrote AGENTS.md"], [])
        assert (repo.root / "docs/generated/rules.md").is_file()
        assert "BEGIN GENERATED: rules (policyengine-core rules render)" in repo.read(
            "AGENTS.md"
        )


def test_render_refuses_an_invalid_registry(run_command: RunCommand) -> None:
    with Repo(render=False) as repo:
        with_duplicate_category(repo)
        result = run_command("rules", "render", "--root", str(repo.root))
        assert not (repo.root / "docs/generated/rules.md").exists()
    assert result == (
        1,
        ["render refused: fix the registry first", DUPLICATE_CATEGORY, "rules: failed"],
        [],
    )


def test_render_says_when_the_registry_has_no_views(run_command: RunCommand) -> None:
    with Repo(render=False) as repo:
        repo.edit(
            "rules/registry.toml",
            'packages = ["."]',
            'packages = ["."]\ngenerated_docs = false',
        )
        instructions = repo.read("AGENTS.md")
        result = run_command("rules", "render", "--root", str(repo.root))
        assert repo.read("AGENTS.md") == instructions
        assert not (repo.root / "docs/generated/rules.md").exists()
    assert result == (0, ["nothing to write: generated_docs is false"], [])


def test_guard_compares_with_the_base_ref(run_command: RunCommand) -> None:
    with Repo() as repo:
        git = ["git", "-c", "user.email=t@example.com", "-c", "user.name=t"]
        for arguments in (["init"], ["add", "."], ["commit", "-m", "Base"]):
            subprocess.run(
                [*git, *arguments], cwd=repo.root, check=True, capture_output=True
            )
        repo.edit("rules/registry.toml", 'id = "ex.quality.types"', 'id = "ex.new"')
        repo.render()
        result = run_command(
            "rules", "guard", "--root", str(repo.root), "--base-ref", "HEAD"
        )
    assert result == (
        0,
        [
            "note: rule ex.quality.types was removed",
            "note: rule ex.new is new",
            "rules: passed",
        ],
        [],
    )


def test_guard_compares_a_registry_in_a_subfolder_with_its_own_base(
    run_command: RunCommand, tmp_path: Path
) -> None:
    service = tmp_path / "service"
    with Repo() as repo:
        shutil.copytree(repo.root, service)
    git = ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com"]
    for arguments in (["init"], ["add", "--all"], ["commit", "--message", "Base"]):
        subprocess.run(
            [*git, *arguments], cwd=tmp_path, check=True, capture_output=True
        )
    registry = service / "rules" / "registry.toml"
    text = registry.read_text(encoding="utf-8")
    weaker = text.replace('status = "enforced"', 'status = "advisory"', 1)
    registry.write_text(weaker, encoding="utf-8")

    code, printed, _ = run_command(
        "rules", "guard", "--root", str(service), "--base-ref", "HEAD"
    )

    assert code == 1
    assert "status weakened from enforced to advisory" in "\n".join(printed)
