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
- `compare RELEASED CANDIDATE` lists the tests this Core breaks: those that
  fail with it but did not fail with the release, and those that passed with
  the release in a file this Core cannot collect. A break does not fail the
  job, since a Core change can need a policyengine-us fix after its release.
  The job fails only when the comparison cannot be trusted: a run wrote no
  report, the release's run collected no tests, this Core's run recorded
  none, or a test that passed with the release did not run for another
  reason. A test that fails with both Cores is a warning: policyengine-us
  main or an earlier Core release broke it. So is a test that passed with
  the release and is skipped with this Core, since its coverage is lost.
- `report RESULT` puts compare's result on the PR: a neutral check that
  lists the breaks, or a successful one when there are none, and one comment
  that lists them, updated on each run.
"""

import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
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


# pytest's JUnit report records a module it could not collect, or one that
# skipped itself while being collected, as one entry whose name is the module
# and whose class name is empty. Neither entry is a test.
COLLECTION_FAILURE = ("error", "collection failure")
COLLECTION_SKIP = ("skipped", "collection skipped")


def records(case, kind):
    tag, message = kind
    return any(child.tag == tag and child.get("message") == message for child in case)


def collected_any(report):
    """Whether a JUnit report records a test, not only collection entries."""
    return any(
        not records(case, COLLECTION_FAILURE) and not records(case, COLLECTION_SKIP)
        for case in ElementTree.parse(report).getroot().iter("testcase")
    )


def collection_entries(report, kind):
    """The modules a JUnit report records as a collection failure or skip."""
    modules = set()
    for case in ElementTree.parse(report).getroot().iter("testcase"):
        if records(case, kind):
            parts = (case.get("classname", ""), case.get("name", ""))
            modules.add(".".join(part for part in parts if part))
    return modules


def in_modules(test, modules):
    classname = test.split("::")[0]
    return any(
        classname == module or classname.startswith(module + ".") for module in modules
    )


def compare(released, candidate, uncollected=(), lost=(), skipped_modules=()):
    """Sort this Core's failures and absences against the release's results.

    `uncollected` and `lost` are the modules the release and this Core could
    not collect; `skipped_modules`, those this Core skipped while collecting.

    - broken: fails with this Core but did not fail with the release.
    - uncollected: passed with the release; this Core cannot collect its file.
    - missing: passed with the release but did not run with this Core, for
      no reason the reports show.
    - skipped: passed with the release and is skipped with this Core.
    - unsure: fails with this Core in a module the release could not
      collect, so the release has no result to compare.
    - both: fails with both Cores.
    """
    result = {
        "broken": [],
        "uncollected": [],
        "missing": [],
        "skipped": [],
        "unsure": [],
        "both": [],
    }
    for test, outcome in sorted(candidate.items()):
        if outcome != "failed":
            continue
        if released.get(test) == "failed":
            result["both"].append(test)
        elif test not in released and in_modules(test, uncollected):
            result["unsure"].append(test)
        else:
            result["broken"].append(test)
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
        "uncollected": "**Passed with the Core release; this Core cannot collect their file: {}**",
        "missing": "**Passed with the Core release but did not run with this Core: {}**",
        "skipped": "Passed with the Core release; skipped with this Core: {}",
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


def run_compare(released_report, candidate_report, summary_path=None, json_path=None):
    for name, report in (
        ("This Core", candidate_report),
        ("The Core release", released_report),
    ):
        if not Path(report).exists():
            print(f"::error::{name}'s run wrote no JUnit report.")
            return 1
    if not collected_any(released_report):
        print(
            "::error::The Core release's run collected no tests, so there is "
            "nothing to compare this Core with."
        )
        return 1
    released = outcomes(released_report)
    candidate = outcomes(candidate_report)
    if not candidate:
        print("::error::This Core's run recorded no tests.")
        return 1
    result = compare(
        released,
        candidate,
        collection_entries(released_report, COLLECTION_FAILURE),
        collection_entries(candidate_report, COLLECTION_FAILURE),
        collection_entries(candidate_report, COLLECTION_SKIP),
    )
    for test in result["both"]:
        print(f"::warning::Fails with both Cores: {test}")
    for test in result["unsure"]:
        print(
            "::warning::Fails with this Core; the Core release could not collect "
            f"its file: {test}"
        )
    for test in result["broken"] + result["uncollected"]:
        print(f"::warning::This Core breaks {test}")
    for test in result["skipped"]:
        print(
            f"::warning::Passed with the Core release; skipped with this Core: {test}"
        )
    for test in result["missing"]:
        print(f"::error::Passed with the Core release but did not run: {test}")
    text = summary(released, candidate, result)
    print(text)
    if summary_path:
        with open(summary_path, "a") as output:
            output.write(text)
    if json_path:
        Path(json_path).write_text(json.dumps({**result, "summary": text}, indent=2))
    return 1 if result["missing"] else 0


MARKER = "<!-- policyengine-us-main-tests -->"
HEADING = "### policyengine-us main against this Core"
CHECK = "policyengine-us compatibility"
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


def find_comment(api, repo, number):
    """The comment an earlier run of this job left on the PR, if any."""
    page = 1
    while True:
        comments = api(
            "GET", f"/repos/{repo}/issues/{number}/comments?per_page=100&page={page}"
        )
        for comment in comments:
            if comment["user"]["login"] == BOT and MARKER in comment["body"]:
                return comment
        if len(comments) < 100:
            return None
        page = page + 1


def break_comment(breaks, where):
    noun, verb = ("test", "passes") if len(breaks) == 1 else ("tests", "pass")
    lines = [
        MARKER,
        HEADING,
        "",
        f"This Core breaks {len(breaks)} policyengine-us {noun} that {verb} with "
        "the Core release:",
        "",
        *(f"- `{test}`" for test in breaks[:LISTED]),
    ]
    if len(breaks) > LISTED:
        lines.append(f"- ...and {len(breaks) - LISTED} more in the job summary.")
    lines += [
        "",
        "If the change is intended, merge it and fix these tests in "
        "policyengine-us right after the release: policyengine-us CI installs "
        "each new Core release.",
        "",
        f"Checked at {where}.",
    ]
    return "\n".join(lines) + "\n"


def report(result_path, env=os.environ, api=None):
    """Put compare's result on the PR as a check and, for breaks, a comment.

    A break is a neutral check, not a failure: the change may be intended.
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
        if breaks:
            body = break_comment(breaks, where)
        elif comment:
            body = (
                f"{MARKER}\n{HEADING}\n\nNo policyengine-us test breaks with this "
                f"Core any more, as of {where}.\n"
            )
        else:
            return 0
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
    checker.add_argument("--json", help="file to write the result to for report")
    reporter = commands.add_parser("report", help="put the result on the PR")
    reporter.add_argument("result")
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
    if args.command == "report":
        return report(args.result)
    return run_compare(args.released, args.candidate, args.summary, args.json)


if __name__ == "__main__":
    sys.exit(main())
