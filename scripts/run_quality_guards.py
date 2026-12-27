"""Run repository quality guards."""

from __future__ import annotations

import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path

from policyengine_core.tools._rules import guard

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import ruff_baselines  # noqa: E402  # needs the sys.path entry above
from scripts.rules import (  # noqa: E402  # needs the sys.path entry above
    asserting_tests,
    ci_scripts,
    core_code,
    declared_dependencies,
    file_length,
    locked_installs,
    noqa_comments,
    pyright,
    suppressions,
    uv_version,
)

Guard = tuple[str, Callable[[], list[str]]]

# Each guard needs a quality-guard rule in rules/registry.toml.
GUARDS: tuple[Guard, ...] = (
    ("rules-registry", partial(guard.check, REPO_ROOT)),
    ("ruff-baselines", ruff_baselines.check),
    ("noqa-comments", noqa_comments.check),
    ("suppressions", suppressions.check),
    ("pyright-coverage", pyright.check_coverage),
    ("file-length", file_length.check),
    ("locked-installs", locked_installs.check),
    ("uv-version", uv_version.check),
    ("ci-scripts", ci_scripts.check),
    ("declared-dependencies", declared_dependencies.check),
    ("asserting-tests", asserting_tests.check),
    ("core-code", core_code.check),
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
