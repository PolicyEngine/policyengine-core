"""Compare a country package's main-branch tests under this Core with its release run.

The country smoke job installs a pinned policyengine-us release and checks
that its system loads, so it cannot see a country package test that a Core
change breaks. From 2026-10-01 to 12-03, four Core releases broke
policyengine-us main's Python tests within minutes of release: 3.32.15-16,
3.33.13, 3.39.0 and 3.41.0.

On PRs that aren't drafts, the policyengine-us and policyengine-uk jobs in
pr.yaml check out the commit each package's latest successful release run
tested, install this Core, and run that package's tests with the commands
the run used, plus options of core's own, which the jobs' steps and the
scripts they run name. A successful release run passed every test it ran.

- policyengine-us: the Rest shards, Microsimulation, SPM and the contrib
  Python tests. Its release run kept a JUnit report of each group except the
  contrib tests.
- policyengine-uk: the Python tests of shards 1 to 9 (shard 10 needs a
  licensed dataset) and the YAML policy tests. Its release run kept an
  outcome log of each Python shard, written by policyengine-uk's
  pytest_outcome_log plugin, and none of the YAML tests. The YAML job writes
  one too, with core's yaml_case_node_ids plugin naming each case. The
  Python shards add core's no_hypothesis_shrinking plugin, keep going past a
  module that fails to collect, and leave out UK.left_out.

Each command but `run` takes `--package us` or `--package uk`.

- `check-install` runs `uv pip check` on the package's environment after
  this Core replaces the locked one. A conflict fails the job, except the
  package's own upper limit on Core, which is a warning: the jobs test this
  Core whether or not the package accepts it yet.
- `run SELECTED REPORT` runs the test files listed in SELECTED with a JUnit
  report. It fails unless pytest ran them to the end, passing or failing.
  Only policyengine-us's contrib job uses it.
- `compare RELEASED CANDIDATE` lists the tests this Core breaks: those that
  fail with it but did not fail in the release run, and those that passed
  in the release run in a file this Core cannot collect. RELEASED and
  CANDIDATE are JUnit reports or outcome logs, or directories of them. A
  break does not fail the job, since a Core change can need a country
  package fix after its release. The job fails only when the comparison
  cannot be trusted: no report from the release run or this Core, a release
  run with no tests, a test that passed in the release run and did not run
  with this Core for another reason, or a test that started with this Core
  and did not finish. A test that passed in the release run and is skipped
  with this Core is a warning, since its coverage is lost.
- `report RESULT` puts compare's result on the PR: a neutral check that
  lists the breaks, or a successful one when there are none, and one comment
  that lists them, updated on each run. Each package has its own check and
  comment.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from xml.etree import ElementTree as ET


@dataclass(frozen=True)
class CountryPackage:
    """What compare and report need to know about one country package."""

    # The package's distribution name, as uv and the comment write it.
    name: str
    # The tests the release run and these jobs run, for the comment.
    tests: str
    # The file name pattern of the release run's reports.
    report_glob: str
    # What a report is called in compare's errors.
    report_kind: str
    # The check's name on the PR's head commit.
    check: str
    # How a new Core release reaches the package, for the comment.
    release_reaches_it: str
    # Tests these jobs leave out, with the reason; compare drops them from
    # both runs' results.
    left_out: dict[str, str] = field(default_factory=dict)
    # A note for the summary on what the release run kept.
    note: str = ""
    # Reports compare needs from this Core's runs, by file name, with the
    # tests each holds: tests the release run kept no record of, so compare
    # can't find them missing.
    required_reports: dict[str, str] = field(default_factory=dict)
    # Tests the jobs don't run, beside left_out, with the reason.
    not_run: tuple[str, ...] = ()

    @property
    def core_conflict(self) -> re.Pattern[str]:
        """Return uv's line for a Core that the package does not accept."""
        return re.compile(
            f"The package `{re.escape(self.name)}` requires "
            r"`policyengine-core(?P<accepts>[^`]*)`, "
            r"but `(?P<version>[^`]+)` is installed"
        )

    @property
    def marker(self) -> str:
        """Return the hidden text that finds the package's comment on the PR."""
        return f"<!-- {self.name}-main-tests -->"

    @property
    def heading(self) -> str:
        """Return the heading of the package's summary and comment."""
        return f"### {self.name} main against this Core"

    @property
    def not_compared(self) -> str:
        """Return the comment's sentence naming the tests not compared, or ""."""
        tests = [
            *self.not_run,
            *(f"`{test}`, since {reason}" for test, reason in self.left_out.items()),
        ]
        return f"Not compared: {'; '.join(tests)}." if tests else ""

    @property
    def release_run(self) -> str:
        """Return compare's --baseline when the workflow names no run."""
        return f"{self.name}'s latest successful release run"


US = CountryPackage(
    name="policyengine-us",
    tests="Python test",
    report_glob="*.xml",
    report_kind="JUnit report",
    check="policyengine-us compatibility",
    release_reaches_it="policyengine-us CI installs each new Core release",
)
UK = CountryPackage(
    name="policyengine-uk",
    tests="Python and YAML test",
    report_glob="*.jsonl",
    report_kind="test outcome log",
    check="policyengine-uk main against this Core",
    release_reaches_it="a new install of policyengine-uk takes each new Core release",
    left_out={
        "policyengine_uk/tests/code_health/test_core_version_gate.py"
        "::test_the_installed_core_is_qualified": (
            "it passes only with the Core versions policyengine-uk has qualified"
        ),
    },
    note=(
        "The release run kept no record of its YAML policy tests, and passed "
        "them all, so each YAML test that fails with this Core is listed as a "
        "break."
    ),
    required_reports={"outcomes-yaml.jsonl": "the YAML policy tests"},
    not_run=("shard 10's tests, which need a licensed dataset",),
)
PACKAGES = {"us": US, "uk": UK}

# `check-install`'s command, run from the package's checkout.
PIP_CHECK = ["uv", "pip", "check", "--python", ".venv/bin/python"]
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


def numbers(version: str) -> tuple[int, ...]:
    """Return a version's leading numbers, to compare two Core releases."""
    return tuple(int(number) for number in re.findall(r"\d+", version)[:3])


def above_the_limit(package: CountryPackage, conflict: str) -> bool:
    """Return whether the package only keeps Core below this version."""
    match = package.core_conflict.fullmatch(conflict)
    if match is None:
        return False
    floors = re.findall(r">=?\s*([\d.]+)", match["accepts"])
    return all(numbers(match["version"]) >= numbers(floor) for floor in floors)


def check_install(package: CountryPackage, command: list[str] = PIP_CHECK) -> int:
    """Fail on any dependency conflict but the package's upper Core limit."""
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
    if not all(above_the_limit(package, conflict) for conflict in conflicts):
        return result.returncode
    print(f"::warning::{package.name} main does not accept this Core version yet.")
    return 0


def run_tests(selected_path, report, pytest=PYTEST):
    """Run the listed test files with a JUnit report; fail unless they all ran.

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


def reports(path: str | Path, pattern: str) -> list[Path]:
    """Return the reports at a path: the file itself, or a directory's.

    A directory gives every file under it whose name matches ``pattern``,
    sorted. A path that doesn't exist gives an empty list.
    """
    path = Path(path)
    if path.is_dir():
        return sorted(path.rglob(pattern))
    return [path] if path.exists() else []


@dataclass(frozen=True)
class Collection:
    """How each kind of report records a collector pytest failed or skipped.

    pytest's JUnit report records a module it could not collect, or one that
    skipped itself while being collected, as one entry whose name is the
    module and whose class name is empty, with this tag and message.
    policyengine-uk's outcome log records the collector under its node id,
    with this outcome. Neither entry is a test.
    """

    junit_tag: str
    junit_message: str
    logged_outcome: str


COLLECTION_FAILURE = Collection("error", "collection failure", "collect-failed")
COLLECTION_SKIP = Collection("skipped", "collection skipped", "collect-skipped")

# The outcomes policyengine-uk's outcome log records, as compare counts them.
# Like a JUnit report, an expected failure counts as a skip, and an XPASS
# that xfail_strict doesn't fail as a pass; a strict XPASS is "failed".
# "incomplete" is a test that started and reported no end, as when its run
# was stopped.
LOGGED_OUTCOMES = {
    "passed": "passed",
    "failed": "failed",
    "skipped": "skipped",
    "xfailed": "skipped",
    "xpassed": "passed",
    "incomplete": "unfinished",
    COLLECTION_FAILURE.logged_outcome: "failed",
    COLLECTION_SKIP.logged_outcome: "skipped",
}


# One entry of a report: (test, outcome, collection, module). ``collection``
# is the kind of collection entry it is, or None for a test, and ``module``
# the collector such an entry names.
Entry = tuple[str, str, Collection | None, str]
Reports = str | Path | Iterable[Path]


def report_paths(paths: Reports) -> list[Path]:
    """Return one report path, or a list of them, as a list."""
    return [Path(paths)] if isinstance(paths, (str, Path)) else list(paths)


def cases(report: Path) -> Iterator[ET.Element]:
    """Every testcase entry in one JUnit report."""
    yield from ET.parse(report).getroot().iter("testcase")  # noqa: S314  # parses JUnit reports pytest wrote in this workflow's policyengine-us jobs and in policyengine-us's latest successful release run


def junit_collection(case: ET.Element) -> Collection | None:
    """Return what kind of collection entry a JUnit testcase is, if any."""
    for kind in (COLLECTION_FAILURE, COLLECTION_SKIP):
        if any(
            child.tag == kind.junit_tag and child.get("message") == kind.junit_message
            for child in case
        ):
            return kind
    return None


def junit_entries(report: Path) -> Iterator[Entry]:
    """Yield each entry of a JUnit report as entries() describes.

    A collection entry's test is "::module", and its module the class name
    and name joined with a dot.
    """
    for case in cases(report):
        classname, name = case.get("classname", ""), case.get("name", "")
        tags = {child.tag for child in case}
        if tags & {"failure", "error"}:
            outcome = "failed"
        elif "skipped" in tags:
            outcome = "skipped"
        else:
            outcome = "passed"
        kind = junit_collection(case)
        module = ".".join(part for part in (classname, name) if part)
        yield f"{classname}::{name}", outcome, kind, module


def logged_entries(report: Path) -> Iterator[Entry]:
    """Yield each record of an outcome log as entries() describes.

    A collection entry's test and module are both the collector's node id.
    """
    collections = {
        kind.logged_outcome: kind for kind in (COLLECTION_FAILURE, COLLECTION_SKIP)
    }
    for line in Path(report).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        logged = record["outcome"]
        if logged not in LOGGED_OUTCOMES:
            message = f"{report}: unknown outcome {logged!r} for {record['nodeid']}"
            raise ValueError(message)
        nodeid = record["nodeid"]
        yield nodeid, LOGGED_OUTCOMES[logged], collections.get(logged), nodeid


def entries(paths: Reports) -> Iterator[Entry]:
    """Yield every entry of JUnit reports and outcome logs, as Entry describes."""
    for report in report_paths(paths):
        if report.suffix == ".jsonl":
            yield from logged_entries(report)
        else:
            yield from junit_entries(report)


def outcomes(paths):
    """Each test's outcome in reports: passed, failed, skipped or unfinished.

    A test can appear twice, as when its teardown errors after it passed;
    a failure in either entry counts.
    """
    results = {}
    for test, outcome, _, _ in entries(paths):
        if results.get(test) != "failed":
            results[test] = outcome
    return results


def collected_any(paths):
    """Return whether reports record a test, not only collection entries."""
    return any(kind is None for _, _, kind, _ in entries(paths))


def collection_entries(paths, kind):
    """Return the collectors reports record as a collection failure or skip.

    ``kind`` is ``COLLECTION_FAILURE`` or ``COLLECTION_SKIP``. A JUnit report
    names the collector as a module with dots; an outcome log by its node id.
    """
    return {module for _, _, entry_kind, module in entries(paths) if entry_kind == kind}


def in_modules(test, modules):
    """Return whether a test is in one of the collectors.

    A JUnit report names a module with dots; an outcome log names a module,
    a directory or a class by its node id.
    """
    classname = test.split("::")[0]
    return any(
        classname == module
        or classname.startswith(module + ".")
        or test.startswith((module + "::", module + "/"))
        for module in modules
    )


def failure_kind(
    test: str, released: dict[str, str], uncollected: Iterable[str]
) -> str:
    """Return which of compare's lists a test that fails with this Core goes in."""
    if released.get(test) == "failed":
        return "both"
    # In an outcome log, the release run's own record of a module it did not
    # collect has the module's node ID, like a failure to collect it with this
    # Core. A JUnit report names the module's record "::<module>", so
    # policyengine-us lists that failure as a break, as it did before.
    if test in uncollected or (test not in released and in_modules(test, uncollected)):
        return "unsure"
    return "broken"


def compare(released, candidate, uncollected=(), lost=(), skipped_modules=()):
    """Sort this Core's failures and absences against the release run's results.

    `uncollected` are the modules the release run could not collect or
    skipped while collecting, so it has no result for their tests; `lost`,
    those this Core could not collect; `skipped_modules`, those this Core
    skipped while collecting.

    - broken: fails with this Core but did not fail in the release run,
      including a test the release run has no result for.
    - uncollected: passed in the release run; this Core cannot collect its
      file.
    - missing: passed in the release run but did not run with this Core, for
      no reason the reports show.
    - skipped: passed in the release run and is skipped with this Core.
    - unsure: fails with this Core in a module the release run did not
      collect, so it has no result to compare.
    - both: fails in both runs.
    - unfinished: started with this Core and did not finish, as when its run
      was stopped.
    """
    result = {
        "broken": [],
        "uncollected": [],
        "missing": [],
        "skipped": [],
        "unsure": [],
        "both": [],
        "unfinished": [],
    }
    for test, outcome in sorted(candidate.items()):
        if outcome == "unfinished":
            result["unfinished"].append(test)
        elif outcome == "failed":
            result[failure_kind(test, released, uncollected)].append(test)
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
    return result


# Tests listed per kind in the summary, which GitHub caps at 1 MiB a step: a
# lost shard can leave thousands missing. The log lists them all.
SUMMARY_LISTED = 200


def tally(results):
    """Return how many tests passed, failed and were skipped, as text.

    ``results`` maps each test to its outcome, as ``outcomes`` returns. The
    text reads like "3 passed, 1 failed, 0 skipped", and adds how many did not
    finish when any test's outcome is "unfinished".
    """
    kinds = ["passed", "failed", "skipped"]
    if "unfinished" in results.values():
        kinds.append("unfinished")
    counts = [
        f"{sum(outcome == kind for outcome in results.values())} {kind}"
        for kind in kinds
    ]
    return ", ".join(counts)


def summary(
    package: CountryPackage,
    released: dict[str, str],
    candidate: dict[str, str],
    result: dict[str, list[str]],
    baseline: str | None = None,
) -> str:
    """Return compare's Markdown summary of the two runs and the result."""
    lines = [
        package.heading,
        "",
        f"Compared with {baseline or package.release_run}.",
        "",
        f"- In the release run: {tally(released)}",
        f"- With this Core: {tally(candidate)}",
        "",
    ]
    if package.note:
        lines += [package.note, ""]
    for test, reason in package.left_out.items():
        lines += [f"Left out: `{test}`, since {reason}.", ""]
    titles = {
        "broken": "**This Core breaks {}:**",
        "uncollected": "**Passed in the release run; this Core cannot collect their "
        "file: {}**",
        "missing": "**Passed in the release run but did not run with this Core: {}**",
        "skipped": "Passed in the release run; skipped with this Core: {}",
        "unsure": "Failing with this Core in files the release run did not collect: {}",
        "both": "Failing in both runs: {}",
        "unfinished": "**Did not finish with this Core: {}**",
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


def annotate(result: dict[str, list[str]]) -> None:
    """Print a GitHub warning or error for each test compare listed."""
    for test in result["both"]:
        print(f"::warning::Fails in both runs: {test}")
    for test in result["unsure"]:
        print(
            "::warning::Fails with this Core; the release run did not collect "
            f"its file: {test}"
        )
    for test in result["broken"] + result["uncollected"]:
        print(f"::warning::This Core breaks {test}")
    for test in result["skipped"]:
        print(f"::warning::Passed in the release run; skipped with this Core: {test}")
    for test in result["missing"]:
        print(f"::error::Passed in the release run but did not run: {test}")
    for test in result["unfinished"]:
        print(f"::error::Did not finish with this Core: {test}")


def run_compare(package: CountryPackage, args: argparse.Namespace) -> int:
    """Run compare with main's arguments: the reports, --baseline, --summary, --json."""
    baseline = args.baseline or package.release_run
    released_reports = reports(args.released, package.report_glob)
    candidate_reports = reports(args.candidate, package.report_glob)
    if not released_reports:
        print(f"::error::There is no {package.report_kind} from the release run.")
        return 1
    if not candidate_reports:
        print(f"::error::This Core's runs wrote no {package.report_kind}.")
        return 1
    written = {report.name for report in candidate_reports}
    for name, tests in package.required_reports.items():
        if name not in written:
            print(
                f"::error::This Core's runs wrote no {name}, so {tests}' results "
                "are missing."
            )
            return 1
    if not collected_any(released_reports):
        print(
            "::error::The release run's reports record no tests, so there is "
            "nothing to compare this Core with."
        )
        return 1
    released = outcomes(released_reports)
    candidate = outcomes(candidate_reports)
    for test in package.left_out:
        released.pop(test, None)
        candidate.pop(test, None)
    if not candidate:
        print("::error::This Core's runs recorded no tests.")
        return 1
    result = compare(
        released,
        candidate,
        collection_entries(released_reports, COLLECTION_FAILURE)
        | collection_entries(released_reports, COLLECTION_SKIP),
        collection_entries(candidate_reports, COLLECTION_FAILURE),
        collection_entries(candidate_reports, COLLECTION_SKIP),
    )
    annotate(result)
    text = summary(package, released, candidate, result, baseline)
    print(text)
    if args.summary:
        with Path(args.summary).open("a") as output:
            output.write(text)
    if args.json:
        Path(args.json).write_text(
            json.dumps({**result, "summary": text, "baseline": baseline}, indent=2)
        )
    return 1 if result["missing"] or result["unfinished"] else 0


BOT = "github-actions[bot]"
LISTED = 50


def github(method, path, payload=None, env=os.environ):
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


def find_comment(api, repo, number, marker):
    """Return the comment an earlier run of this job left on the PR, if any.

    Reads PR ``number``'s comments in ``repo`` through ``api``, 100 a page, and
    returns the first that ``BOT`` wrote with ``marker`` in its body, or
    ``None`` when there is none.
    """
    page = 1
    while True:
        comments = api(
            "GET", f"/repos/{repo}/issues/{number}/comments?per_page=100&page={page}"
        )
        for comment in comments:
            if comment["user"]["login"] == BOT and marker in comment["body"]:
                return comment
        if len(comments) < 100:
            return None
        page = page + 1


def break_comment(
    package: CountryPackage, breaks: list[str], where: str, baseline: str
) -> str:
    """Return the PR comment that lists the tests this Core breaks."""
    noun = "test" if len(breaks) == 1 else "tests"
    lines = [
        package.marker,
        package.heading,
        "",
        (
            f"This Core breaks {len(breaks)} {package.name} {noun} that passed in "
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
            f"If the change is intended, merge it and fix these tests in "
            f"{package.name} right after the release: {package.release_reaches_it}."
        ),
        "",
        *([package.not_compared, ""] if package.not_compared else []),
        f"Checked at {where}.",
    ]
    return "\n".join(lines) + "\n"


def report(package: CountryPackage, result_path, env=os.environ, api=None):
    """Put compare's result on the PR as a check and one comment.

    The comment is posted with or without breaks, and edited on each push, so
    whoever waits for it learns whether the PR affects the package. A
    break is a neutral check, not a failure: the change may be intended.
    Without write access, as on a PR from a fork, it warns and leaves the
    result in the job summary.
    """
    if api is None:

        def api(method, path, payload=None):
            return github(method, path, payload, env)

    result = json.loads(Path(result_path).read_text())
    breaks = result["broken"] + result["uncollected"]
    repo, sha, number = env["GITHUB_REPOSITORY"], env["HEAD_SHA"], env["PR_NUMBER"]
    where = f"`{sha[:7]}` ([run]({env['RUN_URL']}))"
    noun = "test" if len(breaks) == 1 else "tests"
    title = (
        f"This Core breaks {len(breaks)} {package.name} {noun}"
        if breaks
        else f"No {package.name} test breaks"
    )
    try:
        api(
            "POST",
            f"/repos/{repo}/check-runs",
            {
                "name": package.check,
                "head_sha": sha,
                "status": "completed",
                "conclusion": "neutral" if breaks else "success",
                "output": {"title": title, "summary": result["summary"][:65000]},
            },
        )
        comment = find_comment(api, repo, number, package.marker)
        baseline = result.get("baseline") or package.release_run
        if breaks:
            body = break_comment(package, breaks, where, baseline)
        else:
            not_compared = f"{package.not_compared}\n\n" if package.not_compared else ""
            body = (
                f"{package.marker}\n{package.heading}\n\nNo {package.name} test "
                f"breaks: every {package.name} {package.tests} that passed in "
                f"{baseline} still passes with this Core.\n\n{not_compared}"
                f"Checked at {where}.\n"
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


def main(argv=None):
    """Run the subcommand that ``argv`` names and return its exit status.

    Parses ``argv``, or the command-line arguments when it is ``None``, with the
    module docstring's first paragraph as the help text, and runs
    ``check-install``, ``run``, ``compare`` or ``report``.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    installer = commands.add_parser(
        "check-install", help="check the installed packages agree"
    )
    runner = commands.add_parser("run", help="run the listed test files")
    runner.add_argument("selected")
    runner.add_argument("report")
    checker = commands.add_parser(
        "compare", help="compare this Core's runs with the release run"
    )
    checker.add_argument(
        "released", help="a JUnit report or outcome log, or a directory of them"
    )
    checker.add_argument(
        "candidate", help="a JUnit report or outcome log, or a directory of them"
    )
    checker.add_argument(
        "--baseline",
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
    for command in (installer, checker, reporter):
        command.add_argument(
            "--package",
            required=True,
            choices=sorted(PACKAGES),
            help="the country package: us for policyengine-us, uk for policyengine-uk",
        )
    args = parser.parse_args(argv)
    if args.command == "run":
        return run_tests(args.selected, args.report)
    package = PACKAGES[args.package]
    if args.command == "check-install":
        return check_install(package)
    if args.command == "report":
        return report(package, args.result)
    return run_compare(package, args)


if __name__ == "__main__":
    sys.exit(main())
