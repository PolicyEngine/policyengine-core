"""Run repository quality guards."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.rules import (  # noqa: E402  # the sys.path setup above must run first
    noqa_comments,
    suppressions,
)
from scripts.rules import guard as rules_guard  # noqa: E402  # the sys.path setup above must run first

Guard = tuple[str, Callable[[], list[str]]]

# Each guard needs a quality-guard rule in rules/registry.toml. Each later
# guard (file length, locked installs, uv version, CI scripts, Pyright
# coverage) is added here together with the rule that registers it.
GUARDS: tuple[Guard, ...] = (
    ("rules-registry", rules_guard.check),
    ("noqa-comments", noqa_comments.check),
    ("suppressions", suppressions.check),
)


def main() -> int:
    """Run every guard, print its violations, and return 1 if any guard failed.

    All guards run even after one fails, so a single run reports every problem.
    """
    failed = False
    for name, check in GUARDS:
        violations = check()
        if not violations:
            print(f"{name}: passed")
            continue

        failed = True
        print(f"{name}: failed")
        for violation in violations:
            print(f"  - {violation}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
