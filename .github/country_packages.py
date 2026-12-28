"""The country packages whose main-branch tests core's pull requests run.

country_main_tests.py's commands take ``--package us`` or ``--package uk`` and
read here what they need to know about that package: its name and the Core
limit uv reports for it, the names of its release run's reports, its check and
comment, and the tests the jobs leave out.
"""

import re
from dataclasses import dataclass, field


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
    not_run=("the tests of shards 21 to 23, which need a licensed dataset",),
)
PACKAGES = {"us": US, "uk": UK}
