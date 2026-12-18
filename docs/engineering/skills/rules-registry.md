# Rules Registry

Read this before adding, changing, relaxing or removing a rule, a guard test, a
checker configuration (Ruff, mypy, Pyright, Import Linter), or a CI job that
enforces one.

Every rule that governs this repository lives in `rules/registry.toml`. The
registry says what each rule requires, how mechanically it is enforced, which
CI job runs it, and whether its checker has been proven to reject a bad example.
`python -m scripts.rules render` turns it into `docs/generated/rules.md` and the
Rules block in `AGENTS.md`; the `rules-registry` quality guard fails CI when the
registry, the checkers and the rendered views disagree.

## Commands

```bash
uv run --no-project python -m scripts.rules validate     # schema and file checks only
uv run --no-project python -m scripts.rules render       # rewrite rules.md and the AGENTS.md block
uv run --no-project python -m scripts.rules guard --base-ref origin/master   # everything CI checks
GITHUB_BASE_REF=master uv run --frozen --all-extras python -S scripts/run_quality_guards.py   # every quality guard, as make quality-check runs them
uv run --no-project python -m unittest discover -s scripts/rules/tests -t .   # the tool's own tests
uv run --no-project python -m scripts.ruff_baselines           # the Ruff baselines alone; needs the pinned Ruff on PATH
uv run --no-project python -m scripts.ruff_baselines --write   # rewrite them after fixing findings
```

All commands use only the standard library (Python 3.11 or later), so they run
without installing the project; any `python3` works in place of
`uv run --no-project python`. The quality guards run in the locked
environment, because the Ruff baseline guard needs its pinned Ruff. Without
`GITHUB_BASE_REF` or `--base-ref`, the registry check skips the comparison with
the base branch, which refuses a weakened rule. When a rule has a `[rule.downgrade]` section,
`guard` also runs `gh api` to look up its tracking issue; see
[Baselines](#baselines). CI runs the tool's tests, and
`scripts/run_quality_guards.py` through `make quality-check`, in the Quality
checks job (`quality`) of `.github/workflows/pr.yaml`; see
[make quality](#make-quality).

`scripts/run_quality_guards.py` runs each guard in its `GUARDS` list. Today
those are `rules-registry`, the registry check itself; `ruff-baselines`
([Ruff baselines](#ruff-baselines)); `noqa-comments` and `suppressions`
([Inline suppressions](#inline-suppressions)); `pyright-coverage`, which
requires a Pyright rule for every package; and `file-length`
([File length](#file-length)). The tool also holds the checks for locked
installs, the uv version and workflow scripts; each is added to `GUARDS`
together with the rule that registers it.

## Adding or changing a rule

A PR that adds, tightens or relaxes a rule contains all of these:

1. **The check**: the checker, config or test change.
2. **A registry entry** (fields below).
3. **Proof, appropriate to the tier**: see "Proof".
4. **Zero violations, or a baseline** where the baseline policy allows one.
5. **CI wiring**: a `[[rule.ci]]` reference to the job that runs the check.
6. **Doc update**: explanatory skills docs cite the rule id instead of
   restating the rule as unchecked prose.
7. **Regenerated outputs**: run `python -m scripts.rules render` and commit
   `docs/generated/rules.md` and `AGENTS.md`.

If a rule exists only in prose, register it with `status = "doc-only"` so the
gap is visible, rather than leaving it out.

## Repository settings

The `[repository]` table says where this repository keeps what the checks
read, so the tool assumes no repository's layout. Every key is required.

| Key | Meaning |
| --- | --- |
| `rule_prefix` | One lowercase word that starts every rule id, followed by a dot (`core` here). The locked-installs check names its rules `<rule_prefix>.dependencies.<name>`. |
| `pr_workflow` | The workflow that runs on every pull request. `[discovery].workflows` defaults to it, and the locked-installs check looks for `uv lock --check` in it and in the reusable workflows it calls. |
| `script_directories` | Directories whose scripts workflows call (`.github` here). The locked-installs check follows workflow commands into them, and the ci-scripts check tests and shellchecks them. |
| `test_directories` | Directories that hold tests and their support code. The locked-installs and uv-version checks read each as a directory name and skip Python modules under any directory of that name; files under a `fixtures` directory count as test support there too. The file-length check reads each as a path from the repository root and gives files under it, and under the rules tool's own `scripts/rules/tests`, the test-code limit; nothing else gets it. |
| `packages` | Globs of the package directories, each holding a `pyproject.toml`; `.` is the repository root. The Pyright coverage check requires a Pyright rule for each. |
| `file_exception_directories` | Directory names under which a Ruff per-file ignore may switch rules off (see [File-level exceptions](#file-level-exceptions)). |

The registry check itself checks that every rule id starts with
`rule_prefix` and a dot, that `pr_workflow` exists, that every
`script_directories` entry is a directory and that every `packages` pattern
matches a package, and reads `file_exception_directories` for each Ruff
`per-file-ignore` rule. The other checks that read these settings run only
once a rule registers them.

## Fields

| Field | Meaning |
| --- | --- |
| `id` | Lowercase dotted id that starts with `rule_prefix`, e.g. `core.process.rules-registry`. Never reuse an id. |
| `category` | One of the `[[category]]` ids; controls grouping in the rendered views. |
| `statement` | One plain-English sentence an agent can follow. |
| `rationale` | Path (optionally `#anchor`) to the doc that explains the rule. |
| `scope` | Globs for the files the rule constrains; each must match a file. |
| `tier` | How mechanically the rule can be checked (see "Tiers"). |
| `status` | `enforced`, `ratcheted`, `advisory` or `doc-only`. |
| `autofix` | Whether the enforcer can fix violations itself (e.g. ruff format). |
| `review_by` | Optional date; the guard fails once it passes. |
| `[rule.enforcer]` | What checks the rule; `kind` plus kind-specific fields. |
| `[[rule.ci]]` | `workflow`, `job`, and an `invocation` string that must appear in that job's `run:` text, its reusable-workflow `uses:`, or a step's `uses:` (as `rhysd/actionlint` does for `lint-workflows`). |
| `[rule.proof]` | Optional; see "Proof". |
| `[rule.baseline]` | Only for `ratcheted` rules: `file` listing tolerated violations, and their `count`. |
| `[[rule.exception]]` | Temporary carve-out: `path`, `reason`, `expires`. |
| `[rule.downgrade]` | `reason`, and `issue`: the number of an open issue in the registry's `issue_repository` that tracks restoring the rule. Not allowed on an enforced rule. Required when a rule moves from enforced/ratcheted to advisory/doc-only, or from enforced to ratcheted; on a new rule that starts ratcheted with a baseline count above 0; and on a rule that now lists a package from a stronger rule on the base branch. |

`blocking` is derived, never declared: a rule is blocking when its status is
`enforced` or `ratcheted` and its tier is not `judgment`, and a blocking rule's
violation fails its CI job. `master` requires no status check yet, so a failed
job doesn't by itself stop a merge. An `advisory` rule
names the CI jobs that run its check, but a finding does not fail the run;
`core.compatibility.policyengine-us-main-python-tests` is one.

### Enforcer kinds

| Kind | Fields | Resolved by the guard |
| --- | --- | --- |
| `pytest` | `nodes` (`path::test` or `path::Class::test`), optional `project` (sub-project directory the paths are relative to) | Each test exists, and the CI job's command collects it |
| `quality-guard` | `name`, optional `runner` | The name is in `GUARDS` in `scripts/run_quality_guards.py` |
| `ruff` | `mode` = `format`, `lint` (with `codes`) or `per-file-ignore` (with `pattern`, `codes`) | Codes are selected / the ignore entry exists and covers only [files allowed file-level exceptions](#file-level-exceptions) |
| `mypy` | `paths` | Each path is in `[tool.mypy].files` |
| `workflow-job` | optional `step` | The CI job exists (the job itself is the check) |
| `pyright` | `projects`: the package directories it checks | Each package exists, is listed by no other Pyright rule, has no `pyrightconfig.json`, lists what Pyright checks in its `pyproject.toml` `[tool.pyright] include`, and is in the CI job's matrix |
| `import-linter` | `config`, `contract` | The config file exists |
| `docs-guard` | `doc`, `marker` | The doc exists |
| `llm-review` | `prompt`, `model` | The prompt exists; judgment tier only |
| `none` | | Nothing; only for `doc-only` and `advisory` rules |

## Tiers

| Tier | Covers | Can block? | Proof |
| --- | --- | --- | --- |
| `mechanical` | A pattern is present or not | Yes | A bad fixture is rejected and a good fixture is accepted |
| `metric` | A number crosses a threshold | Yes | Fixtures just below and just above the threshold |
| `judgment` | Needs reading comprehension (LLM review plus human) | No | A labelled eval set with measured precision |

Judgment rules graduate: when the same judgment finding recurs, turn it into a
mechanical rule.

## Proof

A proof shows the checker actually rejects what the rule forbids. Put fixtures
under `rules/fixtures/<rule-id>/`, or, for a check that is part of the rules
tool, beside its tests in `scripts/rules/tests/fixtures/` (as
`core.agents.adapters-point-to-agents-md` does), and add a test named
`test_rule_proof_<name>` that runs the rule's checker on them.

| Tier | Proof fields |
| --- | --- |
| `mechanical` | `bad_fixture`, `good_fixture`, `test` (+ optional `project`) |
| `metric` | `below_fixture`, `above_fixture`, `threshold`, `test` |
| `judgment` | `eval_set`, `min_precision`, `measured_precision`, `measured_on` |

The proof test asserts that the bad fixture is rejected and the good one
accepted. The guard doesn't run it; it checks that the fixtures exist and that a
CI job collects the proof test:

- For a `pytest`-enforced rule, the proof test must be collected by the rule's
  own `[[rule.ci]]` job (for example, under the paths `make test` runs).
- For any other enforcer, name the job that runs the proof test with
  `proof.workflow`, `proof.job` and `proof.invocation` (all three or none).

Where possible, make the bad fixture a real past mistake from git history.
Blocking rules without proof whose enforcer is one of the tool's own checks
(`pytest`, `quality-guard`, `docs-guard`, `import-linter`, `llm-review`) are
listed as "unproven" in `rules.md`; they don't fail the guard yet. Rules that a
third-party tool or a CI job enforces (`ruff`, `mypy`, `pyright`,
`workflow-job`) need no proof.

## Baselines

- **Ruff:** every rule family `pyproject.toml` selects is described by a Ruff
  lint rule, and every one applies except those listed in `ignore` and the
  registered [file-level exceptions](#file-level-exceptions). A whole family
  in `ignore` has a baseline of its findings; see
  [Ruff baselines](#ruff-baselines).
- **Inline suppressions** may not grow in number, and each new one names its
  codes and gives a reason: see [Inline suppressions](#inline-suppressions).
- Other enforcers (mypy, Pyright, Import Linter, custom guards) may start
  `ratcheted` with a baseline file of tolerated violations. A new rule that
  starts ratcheted with a count above 0 needs a `[rule.downgrade]` section,
  as a downgrade does. Baselines may only shrink: the guard compares counts
  against the base branch.
- Moving a rule from enforced/ratcheted to advisory/doc-only, or from enforced
  to ratcheted, needs a `[rule.downgrade]` section with a `reason` and an
  `issue`.
- A `[rule.downgrade]` section's `issue` is an open issue in
  `issue_repository`, set at the top of the registry, that tracks restoring
  the rule. The guard looks up every section's issue on every run
  (`scripts/rules/issues.py`), with `gh api` and the token in `GH_TOKEN` or
  `GITHUB_TOKEN`. On GitHub Actions, a missing token or a failed lookup fails
  it, and so does an `issue_repository` other than the repository the workflow
  runs in (`GITHUB_REPOSITORY`), so a pull request can't name an issue
  elsewhere. Elsewhere, without a token, it prints a note for each issue it
  didn't check. Closing the issue while the section is still in the registry
  fails the guard on every pull request, and an enforced rule can't have the
  section, so the pull request that restores the rule removes it. The guard
  accepts any non-empty reason and any open issue; whether the issue is about
  this rule, and whether a section was removed from a rule that stays
  weakened, is for the reviewer.
- A package in an enforced or ratcheted rule's `enforcer.projects` on the base
  branch (only `pyright` enforcers list packages) stays, while its
  `pyproject.toml` exists, in a rule of the same kind that is at least as
  strong: enforced for a package from an enforced rule, enforced or
  ratcheted for one from a ratcheted rule. If it moves to a weaker rule, that
  rule needs a `[rule.downgrade]` section. Deleting the package, or moving it
  to a rule at least as strong, passes this check; a new ratcheted rule with a
  count above 0 still needs the section.
- The guard compares rules by id. Removing a rule, or replacing it with a
  weaker rule under a new id, produces only the notes "rule ... was removed"
  and "rule ... is new", except that the checks above still cover Pyright
  packages and new ratcheted rules. Review catches the rest.
- **Weakening a rule is a decision for a person, not an agent.** Agents don't
  downgrade a rule, add a `[rule.downgrade]` section, create a baseline, or
  move a package or path out of a rule's scope. When a rule reports
  violations an agent can't fix in its pull request, the agent stops and
  reports them, with what it tried. Fixing violations and shrinking a
  baseline is fine. Nothing enforces this today: `master` requires no
  approving review and the repository has no code-owners file, so it is a
  review practice.

## Ruff baselines

`pyproject.toml` selects every Ruff rule (`core.quality.ruff-lint`). The rule
families core doesn't meet yet are in its `[tool.ruff.lint] ignore` list, so
`ruff check .` passes, but they aren't unchecked: each has a ratcheted rule,
`core.quality.ruff-baseline-<family>`, whose baseline file
`rules/baselines/ruff/<prefix>.txt` lists the family's findings, one
`<path>: <code>` entry per finding. The `ruff-baselines` guard
(`python -m scripts.ruff_baselines`, run by `scripts/run_quality_guards.py` in
`make quality-check`) runs Ruff with every rule selected, keeps those families'
findings and fails on:

- a finding the family's file doesn't list: fix it;
- a listed finding Ruff no longer reports: remove the entry;
- a family's file with no findings left, or a file in `rules/baselines/ruff/`
  that no rule names;
- a finding with no rule code Ruff knows, such as `invalid-syntax` for a file
  Ruff can't parse;
- an entry in `[tool.ruff.lint]`'s `ignore` or `extend-ignore` that is a whole
  family with no baseline rule, or neither one rule's code nor a whole family
  (such as `PLR` or `D1`), or a baselined family missing from them;
- an ignore setting anywhere else: the deprecated top-level `[tool.ruff]`
  lists, which Ruff applies only when `[tool.ruff.lint]` doesn't set the same
  key, or `extend-per-file-ignores`, whose patterns the registry doesn't check;
- a baseline rule whose id isn't `core.quality.ruff-baseline-<family name>`
  (as the registry spells them): the registry guard compares counts by id, so
  a renamed rule would start again with any count;
- a Ruff release other than the one `pyproject.toml` pins, on PATH or in a
  workflow.

A family is one of Ruff's linters as `ruff linter` lists them (`D`, `ANN`,
`PL` and so on), except pycodestyle, which is split into `E` and `W`. Ignoring
a single rule, such as `COM812`, needs no baseline.

**After fixing findings**, run `python -m scripts.ruff_baselines --write`,
which rewrites each existing family's file and its registry `count` from
Ruff's findings, then `python -m scripts.rules render`. `--write` never adds a
family.

**When a family's file is empty**, remove its prefix from the ignore list, its
rule and its file in one pull request; the check fails on an empty file.

**Before RUF leaves the ignore list**, check its `# noqa` comments: the guard
runs Ruff with every family enabled, so it counts a comment such as
`# noqa: E402` as used, but while E is still ignored `ruff check .` reports it
as RUF100 (a `noqa` naming a rule that isn't enabled), and so does a bare
`# noqa` that suppresses only baselined findings.

**Raising Ruff:** the baselines are counted with the pinned release, and a
count may never grow. A pull request that raises the pin in `pyproject.toml`,
`uv.lock` and the workflows fixes the findings the new release adds, then runs
`--write`.

## Suppression comments are a last resort

`core.process.agents-suppress-as-last-resort`: an inline suppression
(`# noqa: <CODE>  # reason`, or `# type: ignore[<rule>]  # reason` or
`# pyright: ignore[<rule>]  # reason` for Pyright) is the last resort for a
Ruff or Pyright finding, not the usual way to clear one. Before adding one,
try:

1. **A code change** that removes the finding: narrow an `except` to the
   errors the code expects, pass the missing argument, or route repeated code
   through one helper so a boundary is handled once instead of at every call
   site.
2. **A checker setting**, when several findings share a cause: for example,
   list a lazily loaded package in Ruff's `banned-module-level-imports`
   instead of suppressing each deferred import of it.
3. **A file-level exception**, only where
   [File-level exceptions](#file-level-exceptions) allows one.

Keep a suppression only when each of these would change behaviour that
callers rely on, or when the rule doesn't fit the code. Give the reason after
the codes, as every suppression does.

For a deliberate best-effort call whose failure must be ignored, use
`with contextlib.suppress(Exception):` with the reason in a comment above it,
the form Ruff's `SIM105` recommends, instead of `try`/`except Exception: pass`
with suppressions. It still ignores every exception, so it needs the same
justification as a suppression.

A pull request that adds inline suppressions lists each one in its
description, with the reason a code change or setting wasn't used. The next
section's two checks make each addition a swap for a removed suppression, with
its codes and a reason.

## Inline suppressions

Two ratcheted rules keep inline suppressions in check. Both quality guards
read every tracked `.py` and `.pyi` file with `tokenize`, so only real
comments count, never text in a string.

### The number of suppressions may not grow

`core.quality.inline-suppressions-only-shrink`: the `noqa-comments` guard
(`scripts/rules/noqa_comments.py`) lists every suppression directive in
`rules/baselines/noqa-comments.txt`, one entry per directive as
`<path>: <codes>`:

- a `# noqa`, read as Ruff 0.16.10 reads it, with its codes sorted, or
  `(all)` for one that names no code;
- Ruff's `ruff: ignore`, `ruff: disable` and `ruff: file-ignore` forms, and a
  file-level `ruff: noqa` or `flake8: noqa` on its own line, each labelled
  with its form;
- the isort comments that switch off import sorting, as code `I001`;
- a type checker's `type: ignore` or `pyright: ignore` comment, labelled
  `(type: ignore)` or `(pyright: ignore)`, with the rule names in its
  brackets as its codes, or `(all)` without them, read as Pyright 1.1.414
  reads it: at the start of the comment or after another `#` in it, in
  lowercase, with no space before the colon. A `type: ignore` before any
  code (a byte-order mark is not code) applies to the whole file and is
  labelled `(file-level type: ignore)`, so moving one there changes its
  entry.

The guard fails on a directive the baseline doesn't list, and on a listed
entry with fewer directives left than it lists. The rule's baseline count may
not grow against the base branch, so a pull request adds a suppression only
by removing another, and a person approves the new entry in review. The check
counts directives only: a swap at the same total, a renamed file or a code
added to an existing comment passes once the baseline lists the result.

### Each suppression names its codes and gives a reason

`core.quality.suppressions-explained`: the `suppressions` guard
(`scripts/rules/suppressions.py`, copied from API v1) fails on a suppression
comment that lacks either:

- **codes**: `# noqa` and its file-level forms list Ruff codes
  (`# noqa: E402`); `# ruff: disable[T201]`, `# ruff: ignore[E501]` and
  `# ruff: file-ignore[T201]` list them in brackets;
  `# type: ignore[return-value]` and `# pyright: ignore[reportCallIssue]`
  list the type checker's rules in brackets. Brackets that hold no name name
  none.
- **a reason**: another `#` part of the same comment that is neither a
  suppression nor another tool's directive (`fmt: skip`, `pragma: no cover`,
  `nosec`, `mypy: ignore-errors` and the like), as in
  `# noqa: E402  # hypothesis is imported only when it is installed`. Text
  after the codes in the same part (`# noqa: BLE001 - the error is the
  outcome`) doesn't count.

The guard reads `type: ignore` where either type checker reads it: at the
start of a comment, as mypy does, and in any `#` part, as Pyright does, so
`# a reason  # type: ignore` needs codes too. Pyright reads names only from
brackets that follow `ignore` after nothing but spaces or tabs, so a
`type: ignore` or `pyright: ignore` names its codes only when every reading
that finds it finds them. The guard reads each `#` part on its own, so it is
stricter than Pyright for a few unusual comments that Pyright doesn't apply,
such as `# pyright: ignore#note`, and it also checks a second
`pyright: ignore` in one comment, which Pyright skips: give those codes and a
reason too, or rewrite them.

`rules/baselines/suppressions.txt` lists the suppressions that lacked codes
or a reason when the rule was added, one `<path> :: <source line>` per
occurrence. The list may only shrink. An entry is the whole source line, so a
listed line that changes no longer matches its entry: the guard then reports
the changed line as new and the entry as gone.

### Updating the baselines

- **Removing a suppression:** delete its entry from `noqa-comments.txt`, and
  from `suppressions.txt` if it is listed there, and lower each rule's
  `baseline.count` in `rules/registry.toml` by the entries removed.
- **Explaining one:** give it its codes and a reason, delete its entry from
  `suppressions.txt` and lower that rule's count. Its entry in
  `noqa-comments.txt` changes only if its codes change.
- **Adding one** is a swap: remove another suppression in the same pull
  request, list the new one in `noqa-comments.txt`, and say in the pull
  request description why a code change or a setting couldn't remove the
  finding.

Each guard prints every mismatch, naming the entry to add or remove.

## File length

`core.quality.python-file-length`: the `file-length` guard
(`scripts/rules/file_length.py`) counts the lines of every Python file git
tracks, including a last line without a newline, and fails on a file over its
limit:

- **1,500 lines for test code**: a file under one of the registry's
  `[repository].test_directories`, each a path from the repository root (here
  `tests`), or under the rules tool's own tests and their fixtures
  (`scripts/rules/tests`).
- **800 lines for everything else.** A `fixtures` or `tests` directory inside a
  package ships in its wheel, and a `conftest.py` outside the test directories
  is source code too.

Split a long file by moving code, not by changing it: each new module holds
one responsibility and stays within its limit, and every name that could be
imported from the original module still can be, so every old import path
keeps working.

The rule is ratcheted. `rules/baselines/long-files.txt` lists the files that
were over their limit when the check was added, one path per line, and the
list may only shrink: the guard fails on a long file the list doesn't name, and
on a listed file that is within its limit or no longer tracked. After
splitting a listed file, delete its line and lower the rule's `baseline.count`
in `rules/registry.toml` by one. The registry check refuses a count that grows
against the base branch, so a new long file is split, never listed; it
compares counts only, so review catches a swap of one listed file for another.
Issue #793 tracks splitting the listed files. The pull request that splits the
last of them deletes the list, makes the rule `enforced`, removes its
`[rule.baseline]` and `[rule.downgrade]` sections, takes the list out of its
statement, and closes the issue.

## File-level exceptions

A Ruff `per-file-ignores` entry switches rules off for whole files. It is
allowed only where that's the norm rather than an exception to it:

- files under a directory named in `[repository].file_exception_directories`
  (here `tests`, `.github` and `scripts`);
- modules that run as a program through `if __name__ == "__main__":`.

Everywhere else, fix the finding: an inline suppression is the last resort
(see [Suppression comments are a last resort](#suppression-comments-are-a-last-resort)).

Each entry needs a `per-file-ignore` rule. The guard expands the entry's
pattern like Ruff does and fails when the pattern:

- covers any other file;
- is negated;
- matches nothing.

`scripts/rules/file_exceptions.py` holds these definitions.

## Hidden rules

The guard fails when something enforces a rule that the registry doesn't
describe:

- a `GUARDS` entry in `scripts/run_quality_guards.py`;
- a Ruff format check in CI, an explicitly selected Ruff code, or a Ruff
  per-file ignore;
- a `[tool.mypy].files` entry in `pyproject.toml`;
- a test matching `[discovery].guard_test_globs` or listed in
  `extra_guard_tests`;
- a job in a `[discovery].workflows` file (here `.github/workflows/pr.yaml`
  and `.github/workflows/pr-description.yaml`).

Register it, or list it under `discovery.ignore_jobs` / `discovery.ignore_tests`
with a reason.

## make quality

`core.quality.make-quality`: one command runs the quality checks, the same in
the pre-commit hook and in CI.

```bash
make install        # once per clone, and in each new worktree for its .venv
make quality        # Ruff's fixes, then make quality-check: what the hook runs
make quality-check  # every check, changing no file: what CI runs
```

`make quality-check` runs `uv lock --check`, `ruff check .`,
`ruff format --check .`, Pyright (`python -m scripts.rules pyright --sync`;
see `type-checking.md`) and every guard in `scripts/run_quality_guards.py`,
the last four through `uv run --frozen --all-extras`. Pyright's `--sync`
first makes `.venv` match `uv.lock` exactly, as `make pyright` does: it
removes any package the lock doesn't list, such as a country package
installed by hand, whose imports would change which listed errors occur.
Install such a package again after committing. `make quality` first applies
`ruff check --fix .` and `ruff format .`. The Quality checks job (`quality`) of
`.github/workflows/pr.yaml` runs `make quality-check`, and no other job runs
these checks.

A commit the hook passed can still fail the Quality checks job:

- locally there is no `GITHUB_BASE_REF`, so the registry check skips the
  comparison with the base branch, which refuses a weakened rule or a
  baseline count that grew. Run `GITHUB_BASE_REF=master make quality-check`
  to include it;
- without `GITHUB_ACTIONS`, a missing shellcheck is a note, not a failure,
  and `make quality-check` runs the guards with `GH_TOKEN` and
  `GITHUB_TOKEN` empty, so the registry guard only notes each downgraded
  rule's tracking issue, which the job looks up on GitHub, one call per
  rule. To look them up locally, run
  `GH_TOKEN="$(gh auth token)" uv run --frozen --all-extras python -S scripts/run_quality_guards.py`;
- the job also runs the rules tool's tests and the Ruff baseline check's
  tests, which `make quality-check` doesn't. After changing either tool, run
  its tests ([Commands](#commands)).

### The pre-commit hook

`core.quality.pre-commit-hook`: `make install` turns on the git hooks in
`.githooks`, through `git config core.hooksPath .githooks`, which run the
checks before each `git commit` and each merge commit. Agents run them before
committing their own changes.

`.githooks/pre-commit` runs `make quality` from the root of the working tree,
and `.githooks/pre-merge-commit` runs it for a merge that commits without
conflicts. `make quality` checks the working tree, not the commit, so the hook
first requires the two to match. It stops the commit, naming the files and
saying what to do:

- when tracked files have unstaged changes: stage exactly what the commit
  needs and run `git commit` without paths, or set the rest aside with
  `git stash push --keep-index`. This covers fixes `make quality` made in an
  earlier run, `git commit <paths>` while other files are changed, and a
  rename that changes only a name's case;
- when there are untracked files outside the ignore files: add them, remove
  them, or list them in `.git/info/exclude`;
- when Python files, or Ruff's or Pyright's settings (`pyproject.toml`,
  `ruff.toml`, `.ruff.toml`, `pyrightconfig.json`), are hidden only by
  `.git/info/exclude` or a global excludes file: Pyright reads the Python
  files it checks, and both tools read their settings, wherever git ignores
  them, so add them or remove them. A virtual environment (a directory with
  `pyvenv.cfg`) doesn't count;
- when those excludes match tracked Python files or notebooks, which Ruff
  then skips but CI checks: remove the pattern;
- when tracked files are marked skip-worktree or assume-unchanged, which
  `git diff` doesn't compare: clear the marks with
  `git update-index --no-skip-worktree --no-assume-unchanged`;
- when a check fails;
- when Ruff's fixes changed a file: review the fixes, stage them and commit
  again;
- when `make`, `uv` or the worktree's dev environment `.venv` is missing,
  or `UV_PROJECT_ENVIRONMENT` names another environment: the Pyright check
  reads `.venv/bin/python` only.

`core.hooksPath` is a setting of the clone, so every worktree runs the hooks,
each from its own checkout; a worktree on a branch from before the hooks runs
none. `make install` leaves `core.hooksPath` alone, and says why, when it
would change an enclosing repository, replace another `core.hooksPath`, or
stop the clone's own hooks in `.git/hooks`, and when git can't write the
setting; it never stops `make install`, which goes on to install where no
`sh` is on PATH. It leaves the hooks off on Windows (Git for Windows' `sh`,
MSYS2 and Cygwin), where uv puts the interpreter at
`.venv\Scripts\python.exe` and the Pyright check, which reads
`.venv/bin/python`, can't run; there the Quality checks job runs the
checks. `.gitattributes` keeps the hooks' LF line endings in Windows
checkouts, which the Windows Test jobs and WSL read with `sh`.
git's cherry-pick, revert, rebase and am can make commits without hooks.
Don't skip them with `git commit --no-verify`: the Quality checks job runs the
same checks.

## Agents never bypass branch rules

`core.process.agents-never-bypass`: agents never bypass branch rules, even
when their credentials have admin rights: don't merge with
`gh pr merge --admin`, and don't use GitHub's option to bypass rules. If a
required check or review blocks a merge, report it to a person instead.

Two checks sum up what `master`'s branch rules are to require; until a
ruleset requires them, a failing check doesn't by itself stop a merge:

- **Required checks** (`core.ci.required-checks`), the `required` job of
  `.github/workflows/pr.yaml`, needs every other job of that workflow except
  the six policyengine-us jobs, whose rule is advisory, and passes only when
  each of them succeeded. It runs even when one failed (`if: always()`),
  since GitHub counts a skipped required check as passed, and a skipped job
  fails it, as a failed or cancelled one does. When you add a job to
  `pr.yaml`, add it to the `required` job's `needs`:
  `tests/core/test_required_checks.py` fails otherwise.
- **PR description** (`core.process.pr-tracking-issue`), in
  `.github/workflows/pr-description.yaml`, checks that the description's first
  line is `Fixes #ISSUE_NUMBER`, naming an open issue in this repository. It
  doesn't refuse an issue that a `[rule.downgrade]` names, so github-prs.md
  says never to name one: merging would close the issue, and the registry check
  would then fail every pull request. It is a workflow of its own because it
  runs when a description is edited, which `pr.yaml` doesn't listen for.

## The tool in other repositories

`scripts/rules/` is a copy of the tool in PolicyEngine/microcosm-emitter at
`bde3ff03360d7844b1471b3795f9847500c3b9d8`; `scripts/rules/__init__.py` names
that commit and the one place the copy differs. That copy started from the one in
PolicyEngine/policyengine-sim-api, which started from the one in
PolicyEngine/policyengine-api (API v1). Everything the tool assumes
about a repository is read from the registry (`repo`, `issue_repository`,
`[repository]`, `[discovery]`, `[agents]` and, once a rule needs it,
`[ci_scripts]`), so another repository can copy it and change only its
registry. policyengine.py, policyengine-us and policyengine-uk are to copy
core's copy. Change the tool in the emitter first, then
copy the new commit here and record it.
