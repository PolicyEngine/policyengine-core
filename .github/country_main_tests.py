#!/usr/bin/env python
"""Run policyengine-us main's Core-facing tests against the Core under test.

The country smoke job installs a pinned policyengine-us release and checks
that its system loads, so it cannot see a policyengine-us test that a Core
change breaks. On 2026-10-27, 3.33.13 broke policyengine-us main's
test_social_security_input_state_machine.py within minutes of its release.

The PolicyEngineUSMain job checks out policyengine-us main and runs the files
in .github/requirements/policyengine-us-main-tests.txt twice, each with a
JUnit report: first with the Core release on PyPI, then with this checkout.

- `select LIST REPO` prints the pytest arguments for the listed files that
  exist in REPO, one per line, and warns about the rest, which
  policyengine-us renamed or removed.
- `run SELECTED REPORT` runs them with a JUnit report. It fails unless pytest
  ran them to the end, passing or failing.
- `compare RELEASED CANDIDATE` fails on each test that fails with this Core
  but did not fail with the release, and on each test that passed with the
  release but did not run with this Core. A test that fails with both Cores
  is only a warning: policyengine-us main or an earlier Core release broke
  it, not this checkout.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

# Hypothesis draws the same examples in both runs, so a difference between
# them comes from Core. A file that fails to import must not stop the others.
PYTEST = [
    "uv",
    "run",
    "--no-sync",
    "python",
    "-m",
    "pytest",
    "-p",
    "no:cacheprovider",
    "--hypothesis-seed=0",
    "--continue-on-collection-errors",
]
# pytest's exit statuses other than 0 (all passed) and 1 (some failed).
STOPPED = {
    2: "interrupted",
    3: "internal error",
    4: "usage error",
    5: "no tests collected",
}
DESELECT = "deselect "


def listed_entries(list_path):
    """The list's test files, and the tests to deselect from them."""
    files, deselected = [], []
    for line in Path(list_path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line.startswith(DESELECT):
            deselected.append(line.removeprefix(DESELECT).strip())
        elif line:
            files.append(line)
    return files, deselected


def select(list_path, repo):
    """pytest arguments for the files the checkout has, and the files it lacks."""
    files, deselected = listed_entries(list_path)
    present = [path for path in files if (Path(repo) / path).is_file()]
    missing = [path for path in files if path not in present]
    deselect = [
        f"--deselect={test}" for test in deselected if test.split("::")[0] in present
    ]
    return present + deselect, missing


def run_tests(selected_path, report, pytest=PYTEST):
    """Run the selected tests with a JUnit report; fail unless they all ran.

    pytest exits 1 when a test fails or a file cannot be collected, and
    compare sorts those out. Any other failing status means the run stopped
    early or ran nothing, so its report cannot be compared.
    """
    arguments = Path(selected_path).read_text().split()
    status = subprocess.run([*pytest, f"--junitxml={report}", *arguments]).returncode
    if status in (0, 1):
        return 0
    meaning = STOPPED.get(status, "unexpected status")
    print(f"::error::pytest exited {status} ({meaning}): not every test ran.")
    return status


def outcomes(report):
    """Each test's outcome in a JUnit report: passed, failed or skipped.

    A test can appear twice, as when its teardown errors after it passed;
    a failure in either entry counts.
    """
    results = {}
    for case in ElementTree.parse(report).getroot().iter("testcase"):
        test = f"{case.get('classname', '')}::{case.get('name', '')}"
        tags = {child.tag for child in case}
        if tags & {"failure", "error"}:
            outcome = "failed"
        elif "skipped" in tags:
            outcome = "skipped"
        else:
            outcome = "passed"
        if results.get(test) != "failed":
            results[test] = outcome
    return results


def collection_errors(report):
    """The modules a JUnit report could not collect, as dotted paths.

    pytest records a module's collection error as one entry whose name is
    the module and whose class name is empty.
    """
    modules = set()
    for case in ElementTree.parse(report).getroot().iter("testcase"):
        if any(
            child.tag == "error" and child.get("message") == "collection failure"
            for child in case
        ):
            parts = (case.get("classname", ""), case.get("name", ""))
            modules.add(".".join(part for part in parts if part))
    return modules


def compare(released, candidate, uncollected=()):
    """Sort this Core's failures and absences against the release's results.

    - broken: fails with this Core but did not fail with the release.
    - missing: passed with the release but did not run with this Core.
    - unsure: fails with this Core in a module the release could not
      collect, so the release has no result to compare.
    - both: fails with both Cores.
    """

    def uncollected_module(test):
        classname = test.split("::")[0]
        return any(
            classname == module or classname.startswith(module + ".")
            for module in uncollected
        )

    result = {"broken": [], "missing": [], "unsure": [], "both": []}
    for test, outcome in sorted(candidate.items()):
        if outcome != "failed":
            continue
        if released.get(test) == "failed":
            result["both"].append(test)
        elif test not in released and uncollected_module(test):
            result["unsure"].append(test)
        else:
            result["broken"].append(test)
    result["missing"] = sorted(
        test
        for test, outcome in released.items()
        if outcome == "passed" and test not in candidate
    )
    return result


def tally(results):
    counts = [
        f"{sum(outcome == kind for outcome in results.values())} {kind}"
        for kind in ("passed", "failed", "skipped")
    ]
    return ", ".join(counts)


def summary(released, candidate, result):
    lines = [
        "### policyengine-us main against this Core",
        "",
        f"- With the Core release: {tally(released)}",
        f"- With this Core: {tally(candidate)}",
        "",
    ]
    titles = {
        "broken": "**This Core breaks {}:**",
        "missing": "**Passed with the Core release but did not run with this Core: {}**",
        "unsure": "Failing with this Core in files the Core release could not collect: {}",
        "both": "Failing with both Cores: {}",
    }
    for key, title in titles.items():
        if result[key]:
            lines.append(title.format(len(result[key])))
            lines += [f"- `{test}`" for test in result[key]]
            lines.append("")
    if not any(result.values()):
        lines.append(
            "No test fails with this Core, and every test that ran before ran."
        )
    return "\n".join(lines) + "\n"


def run_compare(released_report, candidate_report, summary_path=None):
    for name, report in (
        ("This Core", candidate_report),
        ("The Core release", released_report),
    ):
        if not Path(report).exists():
            print(f"::error::{name}'s run wrote no JUnit report.")
            return 1
    released = outcomes(released_report)
    candidate = outcomes(candidate_report)
    if not candidate:
        print("::error::This Core's run recorded no tests.")
        return 1
    result = compare(released, candidate, collection_errors(released_report))
    for test in result["both"]:
        print(f"::warning::Fails with both Cores: {test}")
    for test in result["unsure"]:
        print(
            "::warning::Fails with this Core; the Core release could not collect "
            f"its file: {test}"
        )
    for test in result["missing"]:
        print(f"::error::Passed with the Core release but did not run: {test}")
    for test in result["broken"]:
        print(f"::error::This Core breaks {test}")
    text = summary(released, candidate, result)
    print(text)
    if summary_path:
        with open(summary_path, "a") as output:
            output.write(text)
    return 1 if result["broken"] or result["missing"] else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    chooser = commands.add_parser("select", help="list the pytest arguments")
    chooser.add_argument("list")
    chooser.add_argument("repo")
    runner = commands.add_parser("run", help="run the selected tests")
    runner.add_argument("selected")
    runner.add_argument("report")
    checker = commands.add_parser("compare", help="compare the two runs")
    checker.add_argument("released")
    checker.add_argument("candidate")
    checker.add_argument(
        "--summary",
        default=os.environ.get("GITHUB_STEP_SUMMARY"),
        help="file to append a Markdown summary to",
    )
    args = parser.parse_args(argv)
    if args.command == "select":
        arguments, missing = select(args.list, args.repo)
        for path in missing:
            print(
                f"::warning::policyengine-us main has no {path}; update "
                ".github/requirements/policyengine-us-main-tests.txt.",
                file=sys.stderr,
            )
        if not any(not argument.startswith("--") for argument in arguments):
            print("::error::None of the listed files exist.", file=sys.stderr)
            return 1
        print("\n".join(arguments))
        return 0
    if args.command == "run":
        return run_tests(args.selected, args.report)
    return run_compare(args.released, args.candidate, args.summary)


if __name__ == "__main__":
    sys.exit(main())
