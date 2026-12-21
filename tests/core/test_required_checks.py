"""Required checks and PR description are the checks master's ruleset requires.

Rule core.ci.required-checks: pr.yaml's Required checks job waits for every
other pr.yaml job except the six policyengine-us jobs and the four
policyengine-uk jobs, whose rules are advisory, and passes only when each of
them succeeded. A skipped job fails it, as a failed or cancelled one does.
Rule core.process.pr-tracking-issue's PR description workflow runs whenever a
pull request's description or commits change.

GitHub evaluates the job's expression; these tests evaluate it with
``evaluate``, which reads the subset of GitHub's expression syntax the job
uses.
"""

from __future__ import annotations

import re
from itertools import product
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
PR_WORKFLOW = WORKFLOWS / "pr.yaml"
PR_DESCRIPTION_WORKFLOW = WORKFLOWS / "pr-description.yaml"
REQUIRED_JOB = "required"
# Rule core.compatibility.policyengine-us-main-python-tests is advisory, so
# these jobs report on a pull request without stopping its merge.
POLICYENGINE_US_JOBS = frozenset(
    {
        "PolicyEngineUSPlan",
        "PolicyEngineUSRest",
        "PolicyEngineUSMicrosimulation",
        "PolicyEngineUSSPM",
        "PolicyEngineUSContrib",
        "PolicyEngineUSCompare",
    }
)
# Rule core.compatibility.policyengine-uk-main-python-tests is advisory too.
POLICYENGINE_UK_JOBS = frozenset(
    {
        "PolicyEngineUKPlan",
        "PolicyEngineUKPython",
        "PolicyEngineUKYAML",
        "PolicyEngineUKCompare",
    }
)
# The results GitHub gives a job its needs list.
JOB_RESULTS = ("success", "failure", "cancelled", "skipped")
PR_DESCRIPTION_EVENTS = ["opened", "edited", "reopened", "synchronize"]
EXPRESSION = re.compile(r"\$\{\{(.*)\}\}", re.DOTALL)
TOKEN = re.compile(r"\s*(&&|\|\||!|\(|\)|,|'(?:[^']|'')*'|[A-Za-z_][\w.*-]*)")


def load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _truthy(value: object) -> bool:
    """GitHub's truthiness: false, 0, the empty string and null are false."""
    return value not in (False, 0, "", None)


class _Evaluator:
    """Evaluate the subset of GitHub's expression syntax the job uses.

    That is ``!``, ``&&``, ``||``, parentheses, string literals and
    ``contains(needs.*.result, '<result>')``, as GitHub Actions evaluates them.
    """

    def __init__(self, text: str, results: list[str]) -> None:
        self.tokens = []
        position = 0
        while text[position:].strip():
            match = TOKEN.match(text, position)
            assert match, f"can't read the expression at {text[position:]!r}"
            self.tokens.append(match.group(1))
            position = match.end()
        self.results = results
        self.position = 0

    def evaluate(self) -> object:
        value = self._either()
        assert self.position == len(self.tokens), "unread tokens"
        return value

    def _take(self, expected: str | None = None) -> str:
        token = self.tokens[self.position]
        assert expected is None or token == expected, (token, expected)
        self.position += 1
        return token

    def _next_is(self, token: str) -> bool:
        return self.position < len(self.tokens) and self.tokens[self.position] == token

    def _either(self) -> object:
        value = self._both()
        while self._next_is("||"):
            self._take()
            right = self._both()
            value = value if _truthy(value) else right
        return value

    def _both(self) -> object:
        value = self._negation()
        while self._next_is("&&"):
            self._take()
            right = self._negation()
            value = right if _truthy(value) else value
        return value

    def _negation(self) -> object:
        if self._next_is("!"):
            self._take()
            return not _truthy(self._negation())
        return self._operand()

    def _operand(self) -> object:
        token = self._take()
        if token == "(":
            value = self._either()
            self._take(")")
            return value
        if token.startswith("'"):
            return token[1:-1].replace("''", "'")
        if token == "needs.*.result":
            return self.results
        assert token == "contains", f"the expression uses {token}"
        self._take("(")
        haystack = self._either()
        self._take(",")
        needle = self._either()
        self._take(")")
        assert isinstance(haystack, list), "contains() is given a list here"
        return any(str(item).lower() == str(needle).lower() for item in haystack)


def evaluate(expression: str, results: list[str]) -> object:
    """Return the value GitHub gives ``expression`` for jobs with ``results``."""
    match = EXPRESSION.fullmatch(expression.strip())
    assert match, f"{expression!r} isn't a ${{{{ }}}} expression"
    return _Evaluator(match.group(1), results).evaluate()


def test_required_checks_waits_for_every_job_but_the_country_package_jobs():
    jobs = load(PR_WORKFLOW)["jobs"]

    assert set(jobs) >= POLICYENGINE_US_JOBS
    assert set(jobs) >= POLICYENGINE_UK_JOBS
    assert sorted(jobs[REQUIRED_JOB]["needs"]) == sorted(
        set(jobs) - POLICYENGINE_US_JOBS - POLICYENGINE_UK_JOBS - {REQUIRED_JOB}
    )


def test_required_checks_fails_unless_every_job_succeeded():
    job = load(PR_WORKFLOW)["jobs"][REQUIRED_JOB]
    (step,) = job["steps"]
    expression = step["env"]["RESULTS"]
    passing = [
        list(results)
        for results in product(JOB_RESULTS, repeat=3)
        if _truthy(evaluate(expression, list(results)))
    ]

    # Without always(), GitHub would skip the job when a job it needs failed,
    # and a skipped required check counts as passed.
    assert job["if"] == "always()"
    assert step["run"] == 'test -n "$RESULTS"'
    assert evaluate(expression, ["success"] * len(job["needs"])) == "passed"
    assert passing == [["success", "success", "success"]]


def test_pr_descriptions_are_checked_on_every_event_that_changes_them():
    workflow = load(PR_DESCRIPTION_WORKFLOW)
    # YAML 1.1, which PyYAML reads, takes the key on for true.
    triggers = workflow[True] if True in workflow else workflow["on"]
    pull_request = triggers["pull_request"]

    assert pull_request["types"] == PR_DESCRIPTION_EVENTS
    assert pull_request["branches"] == ["master"]
