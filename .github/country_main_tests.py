"""Compare policyengine-us main's Python tests under this Core with its release run.

The country smoke job installs a pinned policyengine-us release and checks
that its system loads, so it cannot see a policyengine-us test that a Core
change breaks. From 2026-10-01 to 12-03, four Core releases broke
policyengine-us main's Python tests within minutes of release: 3.32.15-16,
3.33.13, 3.39.0 and 3.41.0.

On PRs marked ready, the policyengine-us jobs in pr.yaml check out the commit
of policyengine-us's latest successful release run, install this Core, and run
its Python tests as that run did: the Rest shards, Microsimulation, SPM and
the contrib Python tests. A successful release run passed every test it ran,
and kept a JUnit report of each group except the contrib tests.

- `check-install` runs `uv pip check` on policyengine-us's environment after
  this Core replaces the locked one. A conflict fails the job, except
  policyengine-us's own upper limit on Core, which is a warning: the jobs test
  this Core whether or not policyengine-us accepts it yet.
- `run SELECTED REPORT` runs the test files listed in SELECTED with a JUnit
  report. It fails unless pytest ran them to the end, passing or failing.
- `compare RELEASED CANDIDATE` lists the tests this Core breaks: those that
  fail with it but did not fail in the release run, and those that passed
  in the release run in a file this Core cannot collect. RELEASED and
  CANDIDATE are JUnit reports or directories of them. A break does not fail
  the job, since a Core change can need a policyengine-us fix after its
  release. The job fails only when the comparison cannot be trusted: no
  report from the release run or this Core, a release run with no tests,
  or a test that passed in the release run and did not run with this Core
  for another reason. A test that passed in the release run and is skipped
  with this Core is a warning, since its coverage is lost.
- `report RESULT` puts compare's result on the PR: a neutral check that
  lists the breaks, or a successful one when there are none, and one comment
  that lists them, updated on each run.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

# `check-install`'s command, run from the policyengine-us checkout.
PIP_CHECK = ["uv", "pip", "check", "--python", ".venv/bin/python"]
# uv's line for a Core that policyengine-us does not accept.
CORE_CONFLICT = re.compile(
    r"The package `policyengine-us` requires `policyengine-core(?P<accepts>[^`]*)`, "
    r"but `(?P<version>[^`]+)` is installed"
)
# `run`'s command, for the contrib Python tests. A file that fails to import
# must not stop the others, and a fixed Hypothesis seed makes a rerun draw the
# same examples.
PYTEST = [
    "uv",
    "run",
    "--frozen",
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
MARKER = "<!-- policyengine-us-main-tests -->"
HEADING = "### policyengine-us main against this Core"
# compare's --baseline when the workflow names no run.
RELEASE_RUN = "policyengine-us's latest successful release run"


def numbers(version: str) -> tuple[int, ...]:
    """Return a version's leading numbers, to compare two Core releases."""
    return tuple(int(number) for number in re.findall(r"\d+", version)[:3])


def above_the_limit(conflict: str) -> bool:
    """Return whether policyengine-us only keeps Core below this version."""
    match = CORE_CONFLICT.fullmatch(conflict)
    if match is None:
        return False
    floors = re.findall(r">=?\s*([\d.]+)", match["accepts"])
    return all(numbers(match["version"]) >= numbers(floor) for floor in floors)


def check_install(command: list[str] = PIP_CHECK) -> int:
    """Fail on any dependency conflict but policyengine-us's upper Core limit."""
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    output = result.stdout + result.stderr
    print(output)
    if result.returncode == 0:
        return 0
    found = re.search(r"^Found (\d+) incompatibilit", output, re.MULTILINE)
    conflicts = [
        line for line in output.splitlines() if line.startswith("The package `")
    ]
    if found is None or int(found[1]) != len(conflicts):
        return result.returncode
    if not all(above_the_limit(conflict) for conflict in conflicts):
        return result.returncode
    print("::warning::policyengine-us main does not accept this Core version yet.")
    return 0


def run_tests(
    selected_path: str | Path, report: str | Path, pytest: Sequence[str] = PYTEST
) -> int:
    """Run the listed test files with a JUnit report; fail unless they all ran.

    pytest exits 1 when a test fails or a file cannot be collected, and
    compare sorts those out. Any other failing status means the run stopped
    early or ran nothing, so its report cannot be compared.
    """
    arguments = Path(selected_path).read_text().split()
    status = subprocess.run(
        [*pytest, f"--junitxml={report}", *arguments], check=False
    ).returncode
    if status in (0, 1):
        return 0
    meaning = STOPPED.get(status, "unexpected status")
    print(f"::error::pytest exited {status} ({meaning}): not every test ran.")
    return status


def reports(path: str | Path) -> list[Path]:
    """Return the JUnit reports at a path: the file itself, or a directory's.

    A directory gives every ``.xml`` file under it, sorted. A path that doesn't
    exist gives an empty list.
    """
    path = Path(path)
    if path.is_dir():
        return sorted(path.rglob("*.xml"))
    return [path] if path.exists() else []


def cases(paths: str | Path | Iterable[str | Path]) -> Iterator[ET.Element]:
    """Every testcase entry in one JUnit report or a list of them."""
    for report in [paths] if isinstance(paths, (str, Path)) else paths:
        yield from ET.parse(report).getroot().iter("testcase")  # noqa: S314  # parses JUnit reports pytest wrote in this workflow's policyengine-us jobs and in policyengine-us's latest successful release run


def outcomes(paths: str | Path | Iterable[str | Path]) -> dict[str, str]:
    """Each test's outcome in JUnit reports: passed, failed or skipped.

    A test can appear twice, as when its teardown errors after it passed;
    a failure in either entry counts.
    """
    results = {}
    for case in cases(paths):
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


# pytest's JUnit report records a module it could not collect, or one that
# skipped itself while being collected, as one entry whose name is the module
# and whose class name is empty. Neither entry is a test.
COLLECTION_FAILURE = ("error", "collection failure")
COLLECTION_SKIP = ("skipped", "collection skipped")


def records(case: ET.Element, kind: tuple[str, str]) -> bool:
    """Return whether a JUnit testcase entry has a child element of ``kind``.

    ``kind`` is a (tag, message) pair, such as ``COLLECTION_FAILURE``: a child
    element matches when it has that tag and that ``message`` attribute.
    """
    tag, message = kind
    return any(child.tag == tag and child.get("message") == message for child in case)


def collected_any(paths: str | Path | Iterable[str | Path]) -> bool:
    """Whether JUnit reports record a test, not only collection entries."""
    return any(
        not records(case, COLLECTION_FAILURE) and not records(case, COLLECTION_SKIP)
        for case in cases(paths)
    )


def collection_entries(
    paths: str | Path | Iterable[str | Path], kind: tuple[str, str]
) -> set[str]:
    """Return the modules JUnit reports record as a collection failure or skip.

    ``kind`` is ``COLLECTION_FAILURE`` or ``COLLECTION_SKIP``. Each module's name
    is its entry's class name and name, joined with a dot.
    """
    modules = set()
    for case in cases(paths):
        if records(case, kind):
            parts = (case.get("classname", ""), case.get("name", ""))
            modules.add(".".join(part for part in parts if part))
    return modules


def in_modules(test: str, modules: Iterable[str]) -> bool:
    """Return whether a test's class name is one of ``modules`` or inside one.

    ``test`` is a ``classname::name`` key, as ``outcomes`` builds it. A class
    name is inside a module when it starts with the module's name and a dot.
    """
    classname = test.split("::", maxsplit=1)[0]
    return any(
        classname == module or classname.startswith(module + ".") for module in modules
    )


def compare(
    released: Mapping[str, str],
    candidate: Mapping[str, str],
    uncollected: Collection[str] = (),
    lost: Collection[str] = (),
    skipped_modules: Collection[str] = (),
) -> dict[str, list[str]]:
    """Sort this Core's failures and absences against the release run's results.

    `uncollected` and `lost` are the modules the release run and this Core
    could not collect; `skipped_modules`, those this Core skipped while
    collecting.

    - broken: fails with this Core but did not fail in the release run,
      including a test the release run has no result for.
    - uncollected: passed in the release run; this Core cannot collect its
      file.
    - missing: passed in the release run but did not run with this Core, for
      no reason the reports show.
    - skipped: passed in the release run and is skipped with this Core.
    - unsure: fails with this Core in a module the release run could not
      collect, so it has no result to compare.
    - both: fails in both runs.
    """
    result = {
        "broken": [],
        "uncollected": [],
        "missing": [],
        "skipped": [],
        "unsure": [],
        "both": [],
    }
    _sort_failures(released, candidate, uncollected, result)
    _sort_release_passes(released, candidate, lost, skipped_modules, result)
    return result


def _sort_failures(
    released: dict, candidate: dict, uncollected: Iterable[str], result: dict
) -> None:
    """Add each test that fails with this Core to both, unsure or broken."""
    for test, outcome in sorted(candidate.items()):
        if outcome != "failed":
            continue
        if released.get(test) == "failed":
            result["both"].append(test)
        elif test not in released and in_modules(test, uncollected):
            result["unsure"].append(test)
        else:
            result["broken"].append(test)


def _sort_release_passes(
    released: dict,
    candidate: dict,
    lost: Iterable[str],
    skipped_modules: Iterable[str],
    result: dict,
) -> None:
    """Add each test that passed in the release run and not with this Core.

    It goes to skipped, uncollected or missing.
    """
    for test, outcome in sorted(released.items()):
        if outcome != "passed":
            continue
        if test in candidate:
            if candidate[test] == "skipped":
                result["skipped"].append(test)
        elif in_modules(test, lost):
            result["uncollected"].append(test)
        elif in_modules(test, skipped_modules):
            result["skipped"].append(test)
        else:
            result["missing"].append(test)


# Tests listed per kind in the summary, which GitHub caps at 1 MiB a step: a
# lost shard can leave thousands missing. The log lists them all.
SUMMARY_LISTED = 200


def tally(results: Mapping[str, str]) -> str:
    """Return how many tests passed, failed and were skipped, as text.

    ``results`` maps each test to its outcome, as ``outcomes`` returns. The
    text reads like "3 passed, 1 failed, 0 skipped".
    """
    counts = [
        f"{sum(outcome == kind for outcome in results.values())} {kind}"
        for kind in ("passed", "failed", "skipped")
    ]
    return ", ".join(counts)


def summary(
    released: Mapping[str, str],
    candidate: Mapping[str, str],
    result: Mapping[str, Sequence[str]],
    baseline: str = RELEASE_RUN,
) -> str:
    """Return the Markdown summary of a comparison, for the job summary.

    Names ``baseline``, counts each run's outcomes, and lists the tests of each
    kind in ``result`` that has any, at most ``SUMMARY_LISTED`` a kind. When
    ``result`` lists no test, says that no test fails with this Core and every
    test from the release run ran.
    """
    lines = [
        HEADING,
        "",
        f"Compared with {baseline}.",
        "",
        f"- In the release run: {tally(released)}",
        f"- With this Core: {tally(candidate)}",
        "",
    ]
    titles = {
        "broken": "**This Core breaks {}:**",
        "uncollected": "**Passed in the release run; this Core cannot collect their "
        "file: {}**",
        "missing": "**Passed in the release run but did not run with this Core: {}**",
        "skipped": "Passed in the release run; skipped with this Core: {}",
        "unsure": "Failing with this Core in files the release run could not "
        "collect: {}",
        "both": "Failing in both runs: {}",
    }
    for key, title in titles.items():
        if result[key]:
            lines.append(title.format(len(result[key])))
            lines += [f"- `{test}`" for test in result[key][:SUMMARY_LISTED]]
            if len(result[key]) > SUMMARY_LISTED:
                more = len(result[key]) - SUMMARY_LISTED
                lines.append(f"- ...and {more} more in the compare step's log.")
            lines.append("")
    if not any(result.values()):
        lines.append(
            "No test fails with this Core, and every test from the release run ran."
        )
    return "\n".join(lines) + "\n"


def run_compare(
    released_path: str | Path,
    candidate_path: str | Path,
    summary_path: str | Path | None = None,
    json_path: str | Path | None = None,
    baseline: str = RELEASE_RUN,
) -> int:
    """Run the ``compare`` subcommand on the release run's and this Core's reports.

    Prints an error and returns 1 when either path holds no report, when the
    release run's reports record no test other than collection-failure and
    collection-skip entries, or when this Core's reports record no entry at
    all. For this Core's run those entries count, so a run whose reports hold
    only collection failures goes on to the comparison and can return 0.
    Otherwise sorts the results with ``compare``, prints a GitHub Actions
    warning or error for each test it lists and prints the Markdown summary.
    Appends the summary to ``summary_path`` and writes the result, the summary
    and ``baseline`` as JSON to ``json_path``, when they are given. Returns 1
    when a test that passed in the release run is missing with this Core
    (``compare``'s ``missing``), and 0 otherwise.
    """
    released_reports = reports(released_path)
    candidate_reports = reports(candidate_path)
    problem = _reports_problem(released_reports, candidate_reports)
    if problem:
        print(f"::error::{problem}")
        return 1
    released = outcomes(released_reports)
    candidate = outcomes(candidate_reports)
    if not candidate:
        print("::error::This Core's runs recorded no tests.")
        return 1
    result = compare(
        released,
        candidate,
        collection_entries(released_reports, COLLECTION_FAILURE),
        collection_entries(candidate_reports, COLLECTION_FAILURE),
        collection_entries(candidate_reports, COLLECTION_SKIP),
    )
    _print_annotations(result)
    text = summary(released, candidate, result, baseline)
    print(text)
    if summary_path:
        with Path(summary_path).open("a") as output:
            output.write(text)
    if json_path:
        Path(json_path).write_text(
            json.dumps({**result, "summary": text, "baseline": baseline}, indent=2)
        )
    return 1 if result["missing"] else 0


def _reports_problem(released_reports: list, candidate_reports: list) -> str | None:
    """Return why the reports cannot be compared, or None when they can."""
    if not released_reports:
        return "There is no JUnit report from the release run."
    if not candidate_reports:
        return "This Core's runs wrote no JUnit report."
    if not collected_any(released_reports):
        return (
            "The release run's reports record no tests, so there is "
            "nothing to compare this Core with."
        )
    return None


def _print_annotations(result: dict) -> None:
    """Print a GitHub annotation for each test compare sorted, kind by kind."""
    for test in result["both"]:
        print(f"::warning::Fails in both runs: {test}")
    for test in result["unsure"]:
        print(
            "::warning::Fails with this Core; the release run could not collect "
            f"its file: {test}"
        )
    for test in result["broken"] + result["uncollected"]:
        print(f"::warning::This Core breaks {test}")
    for test in result["skipped"]:
        print(f"::warning::Passed in the release run; skipped with this Core: {test}")
    for test in result["missing"]:
        print(f"::error::Passed in the release run but did not run: {test}")


CHECK = "policyengine-us compatibility"
BOT = "github-actions[bot]"
LISTED = 50
# Comments asked for per page of the PR's comments: a shorter page is the last.
_COMMENTS_PER_PAGE = 100


def github(
    method: str,
    path: str,
    payload: dict | None = None,
    env: Mapping[str, str] = os.environ,
) -> dict | list | None:
    """Call the GitHub REST API with the job's token."""
    request = urllib.request.Request(
        env.get("GITHUB_API_URL", "https://api.github.com") + path,
        data=None if payload is None else json.dumps(payload).encode(),
        method=method,
        headers={
            "Authorization": f"Bearer {env['GITHUB_TOKEN']}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        body = response.read()
    return json.loads(body) if body else None


def find_comment(api: Callable[..., Any], repo: str, number: str) -> dict | None:
    """Return the comment an earlier run of this job left on the PR, if any.

    Reads PR ``number``'s comments in ``repo`` through ``api``, 100 a page, and
    returns the first that ``BOT`` wrote with ``MARKER`` in its body, or
    ``None`` when there is none.
    """
    page = 1
    while True:
        comments = api(
            "GET",
            f"/repos/{repo}/issues/{number}/comments"
            f"?per_page={_COMMENTS_PER_PAGE}&page={page}",
        )
        for comment in comments:
            if comment["user"]["login"] == BOT and MARKER in comment["body"]:
                return comment
        if len(comments) < _COMMENTS_PER_PAGE:
            return None
        page = page + 1


def break_comment(
    breaks: Sequence[str], where: str, baseline: str = RELEASE_RUN
) -> str:
    """Return the Markdown of the PR comment that lists the tests this Core breaks.

    Lists at most ``LISTED`` of ``breaks``, says how many more the job summary
    has, and ends with ``where``, the commit and run that were checked.
    """
    noun = "test" if len(breaks) == 1 else "tests"
    lines = [
        MARKER,
        HEADING,
        "",
        (
            f"This Core breaks {len(breaks)} policyengine-us {noun} that passed in "
            f"{baseline}:"
        ),
        "",
        *(f"- `{test}`" for test in breaks[:LISTED]),
    ]
    if len(breaks) > LISTED:
        lines.append(f"- ...and {len(breaks) - LISTED} more in the job summary.")
    lines += [
        "",
        (
            "If the change is intended, merge it and fix these tests in "
            "policyengine-us right after the release: policyengine-us CI installs "
            "each new Core release."
        ),
        "",
        f"Checked at {where}.",
    ]
    return "\n".join(lines) + "\n"


def report(
    result_path: str | Path,
    env: Mapping[str, str] = os.environ,
    api: Callable[..., Any] | None = None,
) -> int:
    """Put compare's result on the PR as a check and one comment.

    The comment is posted with or without breaks, and edited on each push, so
    whoever waits for it learns whether the PR affects policyengine-us. A
    break is a neutral check, not a failure: the change may be intended.
    Without write access, as on a PR from a fork, it warns and leaves the
    result in the job summary.
    """
    if api is None:

        def api(
            method: str, path: str, payload: dict | None = None
        ) -> dict | list | None:
            return github(method, path, payload, env)

    result = json.loads(Path(result_path).read_text())
    breaks = result["broken"] + result["uncollected"]
    repo, sha, number = env["GITHUB_REPOSITORY"], env["HEAD_SHA"], env["PR_NUMBER"]
    where = f"`{sha[:7]}` ([run]({env['RUN_URL']}))"
    noun = "test" if len(breaks) == 1 else "tests"
    title = (
        f"This Core breaks {len(breaks)} policyengine-us {noun}"
        if breaks
        else "No policyengine-us test breaks"
    )
    try:
        api(
            "POST",
            f"/repos/{repo}/check-runs",
            {
                "name": CHECK,
                "head_sha": sha,
                "status": "completed",
                "conclusion": "neutral" if breaks else "success",
                "output": {"title": title, "summary": result["summary"][:65000]},
            },
        )
        comment = find_comment(api, repo, number)
        baseline = result.get("baseline", RELEASE_RUN)
        if breaks:
            body = break_comment(breaks, where, baseline)
        else:
            body = (
                f"{MARKER}\n{HEADING}\n\nNo policyengine-us test breaks: every "
                f"policyengine-us Python test that passed in {baseline} still "
                f"passes with this Core.\n\nChecked at {where}.\n"
            )
        if comment:
            api(
                "PATCH",
                f"/repos/{repo}/issues/comments/{comment['id']}",
                {"body": body},
            )
        else:
            api("POST", f"/repos/{repo}/issues/{number}/comments", {"body": body})
    except urllib.error.URLError as error:
        print(
            f"::warning::Could not report on the PR ({error}); the job summary "
            "has the result."
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the subcommand that ``argv`` names and return its exit status.

    Parses ``argv``, or the command-line arguments when it is ``None``, with the
    module docstring's first paragraph as the help text, and runs
    ``check-install``, ``run``, ``compare`` or ``report``.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check-install", help="check the installed packages agree")
    runner = commands.add_parser("run", help="run the listed test files")
    runner.add_argument("selected")
    runner.add_argument("report")
    checker = commands.add_parser(
        "compare", help="compare this Core's runs with the release run"
    )
    checker.add_argument("released", help="a JUnit report or a directory of them")
    checker.add_argument("candidate", help="a JUnit report or a directory of them")
    checker.add_argument(
        "--baseline",
        default=RELEASE_RUN,
        help="the release run, in Markdown, for the summary and the comment",
    )
    checker.add_argument(
        "--summary",
        default=os.environ.get("GITHUB_STEP_SUMMARY"),
        help="file to append a Markdown summary to",
    )
    checker.add_argument("--json", help="file to write the result to for report")
    reporter = commands.add_parser("report", help="put the result on the PR")
    reporter.add_argument("result")
    args = parser.parse_args(argv)
    if args.command == "check-install":
        return check_install()
    if args.command == "run":
        return run_tests(args.selected, args.report)
    if args.command == "report":
        return report(args.result)
    return run_compare(
        args.released, args.candidate, args.summary, args.json, args.baseline
    )


if __name__ == "__main__":
    sys.exit(main())
