"""Tests for registry validation: every problem is reported, in a stable order."""

from __future__ import annotations

import unittest
from pathlib import Path

from policyengine_core.tools._rules.load import load_text
from policyengine_core.tools._rules.validate import validate
from tests.core.tools.rules.support import REGISTRY, TODAY, Repo

FIXTURES = Path(__file__).parent / "fixtures" / "validate"


class BrokenRegistryTest(unittest.TestCase):
    """One registry that breaks every validation check at least once."""

    def test_every_violation_is_reported_in_order(self) -> None:
        files = {
            "rules/registry.toml": REGISTRY
            + "\n"
            + (FIXTURES / "broken_rules.toml").read_text(encoding="utf-8"),
            "CLAUDE.md": "Read AGENTS.md.\n",
            "rules/baselines/ci-multiline-run.txt": "",
            "rules/baselines/ruff.txt": (
                "# header\n\nentry one\n  # indented comment\nentry two\n"
            ),
        }
        with Repo(files, render=False) as repo:
            registry, load_violations = load_text(repo.read("rules/registry.toml"))
            self.assertEqual(load_violations, [])
            assert registry is not None
            self.assertEqual(
                [str(violation) for violation in validate(registry, repo.root, TODAY)],
                (FIXTURES / "broken_rules_violations.txt")
                .read_text(encoding="utf-8")
                .splitlines(),
            )


if __name__ == "__main__":
    unittest.main()
