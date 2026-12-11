"""Run the Ruff baseline check, or rewrite the baselines with --write."""

from __future__ import annotations

import argparse
import sys

from scripts import ruff_baselines


def main(arguments: list[str] | None = None) -> int:
    """Run the check and return 1 if it found problems, or rewrite the baselines."""
    parser = argparse.ArgumentParser(
        prog="python -m scripts.ruff_baselines",
        description=(
            "Check the findings of Ruff's baselined rule families against "
            "rules/baselines/ruff/."
        ),
    )
    parser.add_argument(
        "--write",
        action="store_true",
        help=(
            "rewrite each existing family's baseline file and registry count "
            "from Ruff's current findings"
        ),
    )
    options = parser.parse_args(arguments)
    ruff = ruff_baselines.find_ruff()
    if ruff is None:
        print("Ruff is not on PATH; install the version pyproject.toml pins")
        return 1
    if options.write:
        problems, notes = ruff_baselines.write_baselines(ruff_baselines.REPO_ROOT, ruff)
        for line in problems + notes:
            print(line)
        return 1 if problems else 0
    problems = ruff_baselines.run_check(ruff_baselines.REPO_ROOT, ruff)
    for problem in problems:
        print(problem)
    print(f"{ruff_baselines.GUARD_NAME}: {'failed' if problems else 'passed'}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
