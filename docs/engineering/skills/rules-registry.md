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
GITHUB_BASE_REF=master uv run --frozen --all-extras python -S scripts/run_quality_guards.py   # every quality guard, as CI runs them
uv run --frozen --all-extras python -S -m unittest discover -s scripts/rules/tests -t .   # the tool's own tests
uv run --frozen --all-extras python -S -m unittest discover -s scripts/ruff_baselines/tests -t .   # the Ruff baseline check's tests
uv run --frozen --all-extras python -S -m scripts.ruff_baselines           # the Ruff baselines alone
uv run --frozen --all-extras python -S -m scripts.ruff_baselines --write   # rewrite them after fixing findings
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
[Baselines](#baselines). CI runs the tool's tests,
`scripts/run_quality_guards.py` and `uv lock --check` in the "Rules registry"
job (`rules`) of `.github/workflows/pr.yaml`.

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
the `rules` job) runs Ruff with every rule selected, keeps those families'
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

## Dependencies

Core's own installs and tests use the versions `uv.lock` records, so CI and
every contributor run the same dependency versions, and only a reviewed pull
request changes them. The six rules listed here cover this. A seventh,
[Declared dependencies](#declared-dependencies), keeps the requirements in
`pyproject.toml` to what the package imports.

- `core.dependencies.lock-committed`: `uv.lock` is committed and matches
  `pyproject.toml`. The Rules registry job runs `uv lock --check`, which fails
  when a pull request changes a requirement without running `uv lock`.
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
  `uv lock --check` does that check, once per pull request.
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

The tests of the last two rules are in `tests/core/test_dependabot.py`, which
`[discovery] guard_test_globs` lists, so each of its tests must be named by a
rule.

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
before deptry runs, on the Python `UV_PYTHON` names (3.13 in the `rules` job),
or `.python-version`'s when it is unset.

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

## File-level exceptions

A Ruff `per-file-ignores` entry switches rules off for whole files. It is
allowed only where that's the norm rather than an exception to it:

- files under a directory named in `[repository].file_exception_directories`
  (here `tests`, `.github` and `scripts`);
- modules that run as a program through `if __name__ == "__main__":`.

Everywhere else, keep a finding only with an inline suppression and its reason.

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
- a job in a `[discovery].workflows` file (here `.github/workflows/pr.yaml`).

Register it, or list it under `discovery.ignore_jobs` / `discovery.ignore_tests`
with a reason.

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
