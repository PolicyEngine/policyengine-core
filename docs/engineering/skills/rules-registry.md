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
uv run --frozen --all-extras python -S -m unittest discover -s scripts/rules/tests -t .   # the tool's own tests
uv run --frozen --all-extras python -S -m unittest discover -s scripts/ruff_baselines/tests -t .   # the Ruff baseline check's tests
uv run --frozen --all-extras python -S -m scripts.ruff_baselines           # the Ruff baselines alone
uv run --frozen --all-extras python -S -m scripts.ruff_baselines --write   # rewrite them after fixing findings
uv run --frozen --all-extras lint-imports --no-cache pyproject.toml       # the imports between core's packages alone
```

The tool uses only the standard library (Python 3.11 or later), so `validate`,
`render` and `guard` run without installing the project; any `python3` works
in place of `uv run --no-project python` there. The quality guards and the
tests run other programs too: the Ruff baseline check runs Ruff, the
`ci-scripts` check and its tests run shellcheck, and the `declared-dependencies`
check and its tests run deptry ([Declared dependencies](#declared-dependencies)).
CI runs them as the commands above do, in the locked environment, so the Ruff,
shellcheck and deptry releases `uv.lock` records are the ones used, and with
`python -S`, which leaves site-packages off the import path, so the checks and
their tests still import only the standard library. Without `GITHUB_BASE_REF` or
`--base-ref`, the registry check skips the comparison with the base branch,
which refuses a weakened rule. When a rule has a `[rule.downgrade]` section,
`guard` also runs `gh api` to look up its tracking issue; see
[Baselines](#baselines). CI runs the two sets of tests, and the quality guards
and `uv lock --check` through `make quality-check`, in the Quality checks job
(`quality`) of `.github/workflows/pr.yaml`; see [make quality](#make-quality).

`scripts/run_quality_guards.py` runs each guard in its `GUARDS` list. Today
those are `rules-registry`, the registry check itself; `ruff-baselines`
([Ruff baselines](#ruff-baselines)); `noqa-comments` and `suppressions`
([Inline suppressions](#inline-suppressions)); `pyright-coverage`, which
requires a Pyright rule for every package; `file-length`
([File length](#file-length)); `locked-installs` and `uv-version`
([Dependencies](#dependencies)); `ci-scripts`
([Workflow scripts](#workflow-scripts)); `declared-dependencies`
([Declared dependencies](#declared-dependencies)); and `asserting-tests`
([Every test checks something](testing.md#every-test-checks-something)).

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
| `[rule.downgrade]` | `reason`, and `issue`: the number of an open issue in the registry's `issue_repository` that tracks restoring the rule. Not allowed on an enforced rule. Required when a rule moves from enforced/ratcheted to advisory/doc-only, or from enforced to ratcheted; on a new rule that starts ratcheted with a baseline count above 0; and on a rule that now lists a package from a stronger rule on the base branch. Optionally `max_count`, a whole number of at least 0 that a person records: the highest count a pull request may raise the rule's baseline count to, read from the base branch (see [Baselines](#baselines)). |

`blocking` is derived, never declared: a rule is blocking when its status is
`enforced` or `ratcheted` and its tier is not `judgment`, and a blocking rule's
violation fails its CI job. `master`'s ruleset requires the Required checks
job, which fails when any job it waits for fails, so a blocking rule's failed
job stops a merge. An `advisory` rule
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
- **Inline suppressions** may not grow in number, except up to a `max_count`
  a person recorded (below), and each new one names its codes and gives a
  reason: see [Inline suppressions](#inline-suppressions).
- Other enforcers (mypy, Pyright, Import Linter, custom guards) may start
  `ratcheted` with a baseline file of tolerated violations. A new rule that
  starts ratcheted with a count above 0 needs a `[rule.downgrade]` section,
  as a downgrade does. Baselines may only shrink: the guard compares counts
  against the base branch. The one exception is a `max_count` that a person
  recorded in the rule's `[rule.downgrade]`: a count that rises to at most
  the `max_count` on the base branch passes, with a note. The guard reads
  it from the base branch, so a pull request can't allow its own rise, and
  the pull request that removes it may still raise the count up to the base
  branch's value. A changed `max_count` is a note.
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
  downgrade a rule, add a `[rule.downgrade]` section, set or raise its
  `max_count`, create a baseline, or move a package or path out of a rule's
  scope. When a rule reports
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
section's two checks make each addition a swap for a removed suppression,
unless the rule records a `max_count` on the base branch that the new total
stays within, and require its codes and a reason.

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
not grow against the base branch, except up to the `max_count` a person
recorded in the rule's `[rule.downgrade]` on the base branch (see
[Baselines](#baselines)); otherwise a pull request adds a suppression only by
removing another. A person approves each new entry in review. The check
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
  finding. While the rule's `[rule.downgrade]` on the base branch records a
  `max_count`, the total may rise up to it without a swap: list the new one,
  raise the rule's `baseline.count` by the entries added, and give the
  reason all the same.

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

The rule is enforced, with no list of exceptions: a change that takes a file
past its limit splits it in the same pull request.

## Coverage of changed lines

`core.quality.diff-coverage`: at least 80% of the lines a pull request changes
in `policyengine_core` must run in the tests. The Changed-line coverage job
(`diff-coverage`) of `.github/workflows/pr.yaml` runs
`make changed-line-coverage` on the `coverage.xml` reports of the Test job's
four Ubuntu runs (Python 3.11 to 3.14), and Required checks waits for it.
diff-cover compares the pull request with `HEAD^1`, the base branch in the
merge commit CI checks out, so the base branch's own changes since the pull
request left it aren't counted.

What counts:

- **Lines coverage.py measures.** `[tool.coverage.run]` in `pyproject.toml`
  sets `source = ["policyengine_core"]`, so coverage.py measures every module
  in a package directory under `policyengine_core` (one with an
  `__init__.py`), whether or not a test imports it, and nothing outside it.
  A changed line in a module no test imports counts as not run. The one
  Python file outside a package directory,
  `policyengine_core/country_template/tests/test_microsimulation.py`, isn't
  measured (`make test-country-template` runs it, outside `coverage run`),
  and changes to it aren't counted.
- **Only files under `policyengine_core`.** coverage.py names each module
  relative to `policyengine_core`, and diff-cover also looks a changed file
  up by that name, so the target passes `--include 'policyengine_core/**/*.py'`:
  a changed `scripts/run_test.py` at the root isn't counted with
  `policyengine_core/scripts/run_test.py`'s figures.
- **Not the lines `[tool.coverage.report]` leaves out:** imports under
  `if TYPE_CHECKING:`, `...` alone on a line (the body of a Protocol method
  or another stub), and lines marked `# pragma: no cover`, with the other
  patterns coverage.py leaves out by default.
- **A line counts as run if any of the four runs ran it.**
- **Lines that run only on Windows count as not run,** because the job reads
  only the Ubuntu runs' reports: `atomic_write`'s `win32` branch in
  `policyengine_core/data/dataset.py`; the methods of
  `WindowsAtomicFileManager` in `policyengine_core/tools/win_file_manager.py`,
  which only that branch and `test_atomic_write_windows` (whose body runs only
  on Windows) call; and `_environment_python`'s `nt` branch in
  `policyengine_core/tools/_version_comparison/environments.py`.
- **Code that runs only in a subprocess counts as not run,** because
  coverage.py measures only the test process: for example `main` in
  `policyengine_core/tools/_version_comparison/recorder.py`, which
  `policyengine-core compare-versions` runs as a script in a Python process of
  its own for each side, and which the tests run only that way (they call the
  recorder's other functions directly), or package code that only a script the
  tests start with `python -I` imports.
- **Lines that only the country template's YAML tests run count as not run,**
  because `make test-country-template` runs them with `policyengine-core test`
  outside `coverage run`.

To run it locally, as the job does but with your own report and your branch's
base:

```bash
uv run --frozen --all-extras coverage erase   # make test adds to an earlier .coverage file
make test
git fetch origin master
make changed-line-coverage                    # compares coverage.xml with origin/master
```

`COVERAGE_REPORTS` and `COMPARE_WITH` change the reports and the commit to
compare with, for example
`make changed-line-coverage COMPARE_WITH=upstream/master`. diff-cover lists
each changed file's lines that didn't run.

## Public names

`core.quality.public-names-snapshot`:
`policyengine_core/_public_names/public_names.json` lists core's public names,
as the keys below define them, so a pull request that adds, removes or
renames one shows it in its diff. `make public-names`
(`python -m scripts.public_names`) writes it from the code, and
`tests/core/test_public_names.py::test_public_names_file_matches_the_code`
fails when the two differ, naming each name that was added or removed. After
changing a public name on purpose, or adding or removing the record entry of
a deprecated public name, run `make public-names` and commit the file. The
file has three keys:

- `modules`: the names of each public module that `PUBLIC_MODULES` in
  `policyengine_core/_public_names/__init__.py` lists, today
  `policyengine_core`, `policyengine_core.country_api` and
  `policyengine_core.model_api`. A module's names are its `__all__`, which
  every public module must declare: the collector stops at one without it.
- `classes`: for each class among those names that core defines, keyed by
  its name, its public members: methods, properties, class attributes,
  annotated attributes and the attributes its methods set on `self` (or a
  class method on `cls`), inherited ones included. They come from every base
  class core defines, private ones included, so moving members into a private
  base class changes nothing, and from no other, so members Python or another
  library defines, such as `Enum.name`, are left out and the file is the same
  on every Python version.
- `deprecated`: the names in the record of deprecated names,
  `policyengine_core/_public_names/deprecated_names.toml`, that the two other
  keys still list, as the record writes them (see
  `docs/engineering/skills/deprecations.md`).

A name that starts with an underscore, `__call__` and the other special methods
included, is never listed. Nor is an attribute that the class's methods never
set on `self`, but code sets on an instance from outside, such as
`Parameter.parent`, which `ParameterNode.add_child` sets on each child and
`Parameter.clone` on its copy, or one whose name comes from data, such as a
simulation's entity attributes. The file holds names only, not signatures. The
test collects the names in a new Python process, which imports only the public
modules, so a change another test makes to a core class can't reach them. The
collector stops unless it runs from the root of its own checkout and has
imported that checkout's core, so it can't describe another copy's code. It
imports the record of deprecated names only when it collects, after that
check, so it also names a copy of core older than the record, rather than
stopping with an ImportError. The file ships in the wheel, where core's own
code reads it with `read_public_names()`, and
`.github/check_distributions.py` refuses a wheel without it.

The file lists what is public today, not what should be: a pull request can
still add a public name by regenerating the file, and the reviewer sees it in
the diff.

## Imports between packages

`core.quality.package-imports`: the Import Linter contract `package-imports` in
`pyproject.toml` lists, under `ignored_imports`, which of core's packages import
which others. A package here is each package or single module directly under
`policyengine_core`, such as `holders` or `model_api`; a new one is covered
without a change to the contract. `make quality-check` runs
`lint-imports --no-cache pyproject.toml`, which fails in two cases:

- **A package imports another, and no entry matches the import.** The message
  names both packages, then the importing module, what it imports and the row:

  ```text
  policyengine_core.periods is not allowed to import policyengine_core.tools:

  - policyengine_core.periods.helpers -> policyengine_core.tools.test_runner (l.2)
  ```

  First see whether the code can go where the import isn't needed, for example
  into the package it imports from. If it can't, add an entry, with a comment
  above it that gives the reason. The list is in alphabetical order, by importing
  package and then by imported package. An agent may add an entry too, and says
  so in the pull request's description.
- **An entry matches no import** (`No matches for ignored import ...`): the pull
  request ended the last import it stood for, so remove the entry. Import Linter
  names every such entry, and doesn't look for new imports until they are gone,
  so run it again afterwards.

Two pull requests can each pass and fail once both are merged: one ends the last
import an entry stands for and removes the entry, while the other adds an import
that the entry allowed. The next pull request that merges `master` then fails on
an import it didn't add: put the entry back, with its reason.

In an entry, `policyengine_core.holders` is the package's own `__init__.py`, and
`policyengine_core.holders.**` the modules inside it, at any depth. A single
module, such as `policyengine_core.model_api`, is only ever its own name. So the
entry for the message above is:

```toml
    # <why periods needs the test runner>
    "policyengine_core.periods.** -> policyengine_core.tools.**",
```

An entry covers every module inside the package, so a new module of
`simulations` that imports from `periods` as others do needs no entry. A pair of
packages can have up to four entries, one for each way it imports: from the
importing package's `__init__.py` or a module inside it, to the imported
package's `__init__.py` or a module inside it. The first import of another of
these kinds between two packages that are already listed therefore needs an entry
too, and moving an import from an `__init__.py` to a module inside the package
can change its entry. So can adding a module with the name of something its
package's `__init__.py` defines or imports: once there is a module
`reforms/set_parameter.py`,
`from policyengine_core.reforms import set_parameter` counts as an import of it.

Every import statement counts: inside a function, under `if TYPE_CHECKING:`, and
through `policyengine_core/__init__.py`. A module that runs
`from policyengine_core import Simulation` also imports everything that file
imports, and the message then shows both steps: import the name from the package
that defines it instead. Two things aren't read:
`policyengine_core/country_template/tests/test_microsimulation.py`, because its
folder has no `__init__.py`, and a call of `importlib.import_module`.

Run it with `--no-cache`, as the Makefile does. Import Linter's cache keeps what
an import resolved to until its own file changes, so after another module is
added or removed, by a `git checkout` for example, a cached run can pass or fail
wrongly. Without the cache it still takes about a second.

The entries without a comment are the imports core had when the contract was
added, circular ones included. They aren't a design to keep: remove one whenever
a change ends its imports. Nothing checks that a new entry has a comment, or that
its reason is good. That is for the reviewer.

## Dependencies

Core's own installs and tests use the versions `uv.lock` records, so CI and
every contributor run the same dependency versions, and only a reviewed pull
request changes them. The six rules listed here cover this. A seventh,
[Declared dependencies](#declared-dependencies), keeps the requirements in
`pyproject.toml` to what the package imports.

- `core.dependencies.lock-committed`: `uv.lock` is committed and matches
  `pyproject.toml`. `make quality-check`, which the pre-commit hook and the
  Quality checks job run, runs `uv lock --check`, which fails when a pull
  request changes a requirement without running `uv lock`.
- `core.dependencies.install-from-lock` and
  `core.dependencies.test-from-lock`: every install runs `uv sync --frozen`
  or `uv run --frozen`, and every test command (`pytest`, `coverage run`,
  `python -m unittest`) runs through `uv run --frozen`. The `locked-installs`
  check (`scripts/rules/locked_installs.py`) reads the workflows, the
  composite action, the shell scripts under `.github`, the Makefile and the
  commands the Python scripts under `.github` run, and fails on any other
  install or test command. A `[[rule.exception]]` allows the sites in the
  file `path` names whose command holds `match`; each needs a `reason` and a
  `removal`, the condition for removing it, written to follow "remove when".
  An exception that matches no site fails the check, so a stale one goes.
  Four are registered: the smoke job's install and its two
  `python -m pytest` commands (one exception), which test this core with
  released country packages that pin older cores, the policyengine-us
  jobs' install of this core over policyengine-us's own lock, and the install
  check in `.github/check_distributions.py`, which installs the built wheel as
  a user would, without the lock. The Makefile
  runs every Python command as `uv run --frozen --all-extras`, written out on
  each recipe line, because the check reads the recipe text and doesn't
  expand Make variables. `--frozen` makes `uv run` and `uv sync` use
  `uv.lock` as it is, without checking it against `pyproject.toml`;
  `uv lock --check` does that check, in `make quality-check`.
- `core.dependencies.uv-version-pinned`: one uv release, the line
  `uv==X.Y.Z` in `.github/uv-version.txt`, is what every
  `astral-sh/setup-uv` step installs (`version-file`), and `[tool.uv]
  required-version` in `pyproject.toml` is a lower bound (`>=0.13`) that the
  release meets, so an older uv refuses the project. The `uv-version` check
  (`scripts/rules/uv_version.py`) fails on a step without `version-file` or
  with a `version:` of its own. The composite action reads the file through
  `working-directory: core`, since its jobs check core out into `core/`. To
  raise uv, change the file and relock with the new release.
- `core.dependencies.dependabot-relock`: Dependabot (`.github/dependabot.yml`)
  proposes newer locked versions once a week, as one pull request that
  changes only `uv.lock`. Its pull requests skip the policyengine-us jobs,
  which install this core into policyengine-us's environment and don't read
  core's lock. The lower bound above lets Dependabot's own uv release relock
  while it is 0.13 or newer.
- `core.distributions.lock-only-merges-release-nothing`: such a pull request
  needs no changelog fragment (`.github/check_changelog.py` passes a
  Dependabot pull request that changes only `uv.lock`), and its merge
  releases nothing: `.github/update-version.sh`, which push.yaml's versioning
  job and `make changelog` run, changes no file when `changelog.d` holds no
  fragment, so no version commit is made and no release job starts. With
  fragments, it bumps the version, builds `CHANGELOG.md` and runs `uv lock`,
  so the version commit records core's new version in `uv.lock` and the next
  pull request's `uv lock --check` passes.

The tests of the last two rules are in `tests/core/test_dependabot.py`, one of
the files `[discovery] guard_test_globs` lists, so each of its tests must be
named by a rule.

### Declared dependencies

`core.dependencies.declared-and-used`: `pyproject.toml` declares the
distributions `policyengine_core` imports, and nothing it doesn't use. The
`declared-dependencies` quality guard (`scripts/rules/declared_dependencies.py`,
copied from API v1) runs [deptry](https://deptry.com/) on `policyengine_core`
in the uv.lock environment (`uv run --frozen --all-extras`) and fails on:

- **DEP001**: an import whose top-level module no declared distribution
  provides. Declare the distribution in `[project] dependencies` and run
  `uv lock`. deptry checks only the top-level name: `google.cloud.storage`
  and `google.auth` both count as `google`, which google-cloud-storage and
  google-auth both provide;
- **DEP002**: a declared runtime dependency that the package never imports.
  Remove it and run `uv lock`, or move it to the `dev` extra if only tests,
  documentation or tools use it;
- **DEP003**: an import of a module installed only because another package
  depends on it, as PyYAML was through huggingface_hub. Declare it, so that a
  change to the other package can't remove it from under core;
- **DEP004**: an import of a package declared only in the `dev` extra. Move it
  to `[project] dependencies`, or stop importing it from the package;
- **DEP005**: a standard-library module declared as a dependency. Remove it.

deptry counts every extra except `dev` as runtime dependencies. That is right
for the `gcs` extra, which holds google-cloud-storage and google-auth:
`policyengine_core/tools/google_cloud.py` imports both when it reads a
`gs://` URL, and users who read one install `policyengine-core[gcs]`. A new
extra fails the guard: packages that depend on core get only
`[project] dependencies` unless they name an extra, so a runtime dependency
goes there, and a group of development tools goes in the `dev` extra.

Each message says how to fix the finding. Run the guard with
`scripts/run_quality_guards.py`. uv syncs `.venv` to `uv.lock` with every extra
before deptry runs, on the Python `UV_PYTHON` names, or `.python-version`'s
when it is unset, as it is in the Quality checks job.

The rule is enforced with no list of tolerated findings. A declared package
that core loads by name rather than by import would be a `[[rule.exception]]`
with `category = "not-imported-package"` (see the module's docstring); core
has none. The guard also fails on anything else that would hide a finding
from deptry:

- `[tool.deptry]` in `pyproject.toml` holding anything but
  `known_first_party = ["policyengine_core"]` and
  `optional_dependencies_dev_groups = ["dev"]`;
- a `[project] dependencies` or `gcs` extra entry with an environment marker,
  which deptry ignores;
- an inline `# deptry: ignore` comment in `policyengine_core`;
- a tracked file in `policyengine_core` that deptry didn't scan, because a
  `.gitignore`, `.git/info/exclude`, the global git excludes file or an
  `.ignore` file lists it, or one it couldn't parse.

deptry treats every module and directory directly in `policyengine_core/`
(`parameters`, `tools`, `data`, ...) as core's own, so a new top-level module
named after a third-party package would hide that package's imports. Don't
name one so.

## Workflow scripts

A workflow step runs one command, and anything longer is a shell or Python
script that a test runs. Five enforced rules say so:

- `core.ci.multiline-run-is-script`: every `run:` step of a workflow under
  `.github/workflows` is one line of code, with no commands chained by `&&`,
  `||` or `;` (one pipeline is one command). Move longer logic into a script
  directly under `.github`, and call it from the step:
  `bash .github/<script>.sh` in a job that checks core out at the workspace
  root, `bash core/.github/<script>.sh` in one that checks it out into
  `core/`, or `bash ../core/.github/<script>.sh` from the policyengine-us
  checkout. The step keeps its `env:` block, and the script reads those
  variables.
- `core.ci.workflow-scripts-tested`: every shell script directly under
  `.github` that a workflow calls is named by a test file under `tests/` or
  `scripts/rules/tests/`. `tests/core/test_github_scripts.py` runs the
  policyengine-us jobs' scripts and `get-changelog-diff.sh` with stand-in
  `gh`, `uv`, `python`, `sudo` and `git` commands, so no test reaches the
  network; `tests/core/test_dependabot.py` runs `update-version.sh`, and
  `tests/core/test_release_tagging.py` runs `publish-git-tag.sh`.
- `core.ci.shell-scripts-pass-shellcheck`: every shell script directly under
  `.github` passes shellcheck 0.11.0 with no finding. Start each with
  `#!/usr/bin/env bash` and `set -euo pipefail`.
- `core.ci.composite-action-run-is-one-command`: every `run:` step of a
  composite action under `.github/actions` is one command too. The test
  reads each step's script as YAML gives it, so a command continued on
  another text line of a plain or quoted value fails as well, and counts its
  lines of code and chained commands as the `ci-scripts` check does, each
  text line of a folded (`>`) script included.
- `core.ci.python-workflow-scripts-tested`: every Python script directly
  under `.github` is named by a test file under `tests/` or
  `scripts/rules/tests/`.

The `ci-scripts` quality guard (`scripts/rules/ci_scripts.py`) checks the
first three. It reads the workflows `[ci_scripts].workflows` lists, the test
files `[ci_scripts].test_globs` lists, and the `.sh` files directly in each
`[repository].script_directories` entry, not in folders below it. It doesn't
read composite actions or Python scripts, so tests in
`tests/core/test_workflow_scripts.py` check the last two:
`test_composite_action_run_steps_are_one_command` reads every composite
action, and `test_every_python_script_under_github_is_named_by_a_test`
searches the test files `[ci_scripts].test_globs` lists. The three lists
`[ci_scripts]` names under `rules/baselines/ci/` stay empty, since the rules
are enforced.

To run the checks locally, in the locked environment, which holds shellcheck:

```bash
uv run --frozen --all-extras python -S scripts/run_quality_guards.py   # every quality guard, ci-scripts included
uv run --frozen --all-extras python -m pytest tests/core/test_workflow_scripts.py tests/core/test_github_scripts.py
```

Without shellcheck the guard skips the shellcheck check and says so, except
on GitHub Actions, where it fails.

## One way to read current law

`core.formulas.current-law`: a formula that compares a reform with current law
reads current law through one call for each thing it can need. It holds for
core's template formulas and for every country package's. Nothing checks it
yet, so follow it yourself when you write or review a formula.

In a formula, with `simulation = person.simulation`:

| What you need | Use | Example |
| --- | --- | --- |
| A variable's value | `<entity>.current_law(variable, period)` | `person.current_law("income_tax", period)` |
| A parameter's value | `parameters.current_law(period)`, once core has it; until then, `simulation.current_law_system.parameters(period)`, as a temporary exception | `simulation.current_law_system.parameters(period).taxes.income_tax_rate` |
| Whether there is a reform to compare with | `simulation.compares_with_current_law` | `if not simulation.compares_with_current_law:` |

- The variable must declare `current_law_read = True`; otherwise the call
  raises `UndeclaredCurrentLawReadError`.
- List each parameter read through `simulation.current_law_system` as a
  temporary exception in the package's rules registry, once it has one. Core's
  template formulas have none.
- Without a reform to compare with, the first two return the simulation's own
  values.
- A test reads current law with the same calls, for example
  `simulation.persons.current_law("income_tax", "2017-01")`.

A formula uses none of these:

| Refused | Example | Use instead |
| --- | --- | --- |
| `simulation.baseline` | `simulation.baseline.calculate("income_tax", period)` | `person.current_law("income_tax", period)` |
| `parameters.baseline` | `parameters(period).baseline.taxes.income_tax_rate` | the parameter call above |
| a system's `.baseline` | `simulation.tax_benefit_system.baseline.parameters(period)` | the parameter call above |
| an import of the package's own system | `from policyengine_us.system import system` | the variable or parameter call above |
| `simulation.current_law_simulation()`, or `simulation.current_law_system` for anything but the temporary exception above | `simulation.current_law_simulation().calculate("income_tax", period)` | the variable call above, or a shared helper |

Only a shared helper function may use the last row's two calls, and only to
recalculate current law with some inputs held fixed or to compare the two
systems' variable definitions. The package's rules registry names each such
helper.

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
make quality-check  # every check, changing no tracked file: what CI runs
```

`make quality-check` runs `uv lock --check`, `ruff check .`,
`ruff format --check .`, Pyright (`python -m scripts.rules pyright --sync`;
see `type-checking.md`), Import Linter
(`lint-imports --no-cache pyproject.toml`; see
[Imports between packages](#imports-between-packages)) and every guard in
`scripts/run_quality_guards.py`, the last five through
`uv run --frozen --all-extras`. Pyright's `--sync` first makes `.venv` match
`uv.lock` exactly: it removes any package the lock doesn't list, such as a
country package installed by hand, whose imports would change which listed
errors occur. `make pyright` leaves it in place. Install such a package again
after committing. `make quality` first applies `ruff check --fix .` and
`ruff format .`. The Quality checks job (`quality`) of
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
  tests, which `make quality-check` doesn't. Run them ([Commands](#commands))
  after changing either tool, a workflow or a make target: some of them read
  this repository's workflows and Makefile.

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

Two checks sum up what `master`'s branch rules require; its ruleset requires
both, so a merge waits until they pass:

- **Required checks** (`core.ci.required-checks`), the `required` job of
  `.github/workflows/pr.yaml`, needs every other job of that workflow except
  the six policyengine-us jobs and the four policyengine-uk jobs, whose rules
  are advisory, and passes only when each of them succeeded. It runs even
  when one failed (`if: always()`), since GitHub counts a skipped required
  check as passed, and a skipped job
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
that commit and the three places the copy differs. That copy started from the one in
PolicyEngine/policyengine-sim-api, which started from the one in
PolicyEngine/policyengine-api (API v1). Everything the tool assumes
about a repository is read from the registry (`repo`, `issue_repository`,
`[repository]`, `[discovery]`, `[agents]` and, once a rule needs it,
`[ci_scripts]`), so another repository can copy it and change only its
registry. policyengine.py, policyengine-us and policyengine-uk are to copy
core's copy. Change the tool in the emitter first, then
copy the new commit here and record it.
