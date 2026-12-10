# Rules Registry

Read this before adding, changing, relaxing or removing a rule, a guard test, a
checker configuration (ruff, mypy, Pyright, Import Linter), or a CI job that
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
uv run --no-project python -m scripts.rules guard --base-ref origin/main   # everything CI checks
uv run --no-project python -m unittest discover -s scripts/rules/tests -t .   # the tool's own tests
```

All commands use only the standard library (Python 3.11 or later), so they run
without installing the project; any `python3` works in place of
`uv run --no-project python`. When a rule has a `[rule.downgrade]` section,
`guard` also runs `gh api` to look up its tracking issue; see
[Baselines](#baselines). CI runs the tool's tests and
`scripts/run_quality_guards.py` in the "Rules registry" job of
`.github/workflows/pr.yaml`.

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
| `rule_prefix` | One lowercase word that starts every rule id, followed by a dot (`emitter` here). The locked-installs check names its rules `<rule_prefix>.dependencies.<name>`. |
| `pr_workflow` | The workflow that runs on every pull request. `[discovery].workflows` defaults to it, and the locked-installs check looks for `uv lock --check` in it and in the reusable workflows it calls. |
| `script_directories` | Directories whose shell scripts workflows call. The locked-installs check follows workflow commands into them, and the ci-scripts check tests and shellchecks them. |
| `test_directories` | Directories that hold tests and their support code. The locked-installs and uv-version checks read each as a directory name and skip Python modules under any directory of that name; files under a `fixtures` directory count as test support there too. The file-length check reads each as a path from the repository root and gives files under it, and under the rules tool's own `scripts/rules/tests`, the test-code limit; nothing else gets it, so a package's shipped `fixtures` directory does not. |
| `packages` | Globs of the package directories, each holding a `pyproject.toml`; `.` is the repository root. The Pyright coverage check requires a Pyright rule for each. |
| `file_exception_directories` | Directory names under which a ruff per-file ignore may switch rules off (see [File-level exceptions](#file-level-exceptions)). |

`[ci_scripts].workflows` is one glob or a list of them, so a repository whose
workflows end in both `.yml` and `.yaml` lists both.

## Fields

| Field | Meaning |
| --- | --- |
| `id` | Lowercase dotted id that starts with `rule_prefix`, e.g. `emitter.process.rules-registry`. Never reuse an id. |
| `category` | One of the `[[category]]` ids; controls grouping in the rendered views. |
| `statement` | One plain-English sentence an agent can follow. |
| `rationale` | Path (optionally `#anchor`) to the doc that explains the rule. |
| `scope` | Globs for the files the rule constrains; each must match a file. |
| `tier` | How mechanically the rule can be checked (see "Tiers"). |
| `status` | `enforced`, `ratcheted`, `advisory` or `doc-only`. |
| `autofix` | Whether the enforcer can fix violations itself (e.g. ruff format). |
| `review_by` | Optional date; the guard fails once it passes. |
| `[rule.enforcer]` | What checks the rule; `kind` plus kind-specific fields. |
| `[[rule.ci]]` | `workflow`, `job`, and an `invocation` string that must appear in that job's `run:` text (or its reusable-workflow `uses:`). |
| `[rule.proof]` | Optional; see "Proof". |
| `[rule.baseline]` | Only for `ratcheted` rules: `file` listing tolerated violations, and their `count`. |
| `[[rule.exception]]` | Temporary carve-out: `path`, `reason`, `expires`. |
| `[rule.downgrade]` | `reason`, and `issue`: the number of an open issue in the registry's `issue_repository` that tracks restoring the rule. Not allowed on an enforced rule. Required when a rule moves from enforced/ratcheted to advisory/doc-only, or from enforced to ratcheted; on a new rule that starts ratcheted with a baseline count above 0; and on a rule that now lists a package from a stronger rule on the base branch. |

`blocking` is derived, never declared: a rule blocks merges when its status is
`enforced` or `ratcheted` and its tier is not `judgment`.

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
under `rules/fixtures/<rule-id>/` and add a test named `test_rule_proof_<name>`
that runs the rule's checker on them.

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
Blocking rules without proof are listed as "unproven" in `rules.md`; they don't
fail the guard yet.

## Baselines

- **Ruff is never ratcheted.** Every rule family `pyproject.toml` selects is
  described by a ruff lint rule, and every one applies except those listed in
  `ignore` and the registered [file-level exceptions](#file-level-exceptions).
  When a ruff upgrade or a wider selection adds rules, the same PR fixes every
  new violation. Don't use `--add-noqa`. Outside the files that allow
  file-level exceptions, a justified exception is an inline
  `# noqa: CODE  # reason`.
- **The number of inline suppressions may not grow.** The ratcheted rule
  `emitter.quality.inline-suppressions-only-shrink` lists every suppression
  directive Ruff applies in `rules/baselines/noqa-comments.txt`, one entry per
  directive: a `# noqa`; Ruff's `ruff: ignore`, `disable` and `file-ignore`
  forms; a file-level `ruff: noqa` or `flake8: noqa` on its own line; and the
  isort comments that switch off import sorting, read as Ruff 0.16.10 reads
  them. The guard compares the
  baseline's total with the base branch's, so the total may not grow. It
  counts directives only, so a swap at the same total, a rename or a code
  added to an existing comment passes once the baseline lists the result.
  - An agent may remove suppressions and shrink the baseline.
  - A new suppression, even one that replaces a removed one at the same total,
    adds an entry to the baseline, which only a swap allows and a person
    approves in review (see the person-only list below). Otherwise, an agent
    that can't fix a finding without a new suppression stops and reports it.
  - Raising the total is a person's decision. The guard refuses a count that
    grows against the base branch, with or without a `[rule.downgrade]`.
  - The comparison matches rules by id, so renaming a ratcheted rule's id
    makes it a new rule and restarts its comparison: a renamed rule with a
    higher count passes with notes only. Review catches an id change; #79
    tracks closing this in the tool.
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
  `GITHUB_TOKEN`. On GitHub Actions, a
  missing token or a failed lookup fails it, and so does an
  `issue_repository` other than the repository the workflow runs in
  (`GITHUB_REPOSITORY`), so a pull request can't name an issue elsewhere.
  Elsewhere, without a token, it prints a note for each issue it didn't
  check. Closing the issue while the section is still in the registry fails
  the guard on every pull request, and an enforced rule can't have the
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
  move a package or path out of a rule's scope. An agent adds an entry to a
  baseline only as part of a swap at the same total, such as a new inline
  suppression in place of one it removes, and that entry needs a person's
  approval in review. Nothing enforces that approval today: `main` requires
  no approving review and the repository has no code-owners file, so it is a
  review practice. When a rule
  reports violations an agent can't fix in its pull request, the agent stops
  and reports them, with what it tried. Fixing violations and shrinking a
  baseline is fine.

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

## File-level exceptions

A ruff `per-file-ignores` entry switches rules off for whole files. It is
allowed only where that's the norm rather than an exception to it:

- files under a directory named in `[repository].file_exception_directories`
  (here `tests`, `.github`, and the script directories `tools` and `scripts`);
- modules that run as a program through `if __name__ == "__main__":`.

Everywhere else, keep a finding only with an inline suppression and its reason,
within the total that [Baselines](#baselines) allows.

Each entry needs a `per-file-ignore` rule (see below). The guard expands the
entry's pattern like ruff does and fails when the pattern:

- covers any other file;
- is negated;
- matches nothing.

`scripts/rules/file_exceptions.py` holds these definitions.

## Hidden rules

The guard fails when something enforces a rule that the registry doesn't
describe:

- a `GUARDS` entry in `scripts/run_quality_guards.py`;
- a ruff format check in CI, an explicitly selected ruff code, or a ruff
  per-file ignore;
- a `[tool.mypy].files` entry;
- a test matching `[discovery].guard_test_globs` or listed in
  `extra_guard_tests`;
- a job in a `[discovery].workflows` file.

Register it, or list it under `discovery.ignore_jobs` / `discovery.ignore_tests`
with a reason.

## The tool in other repositories

This copy of `scripts/rules/` started from the simulation API's
(PolicyEngine/policyengine-sim-api at `4b09f76d`), which started from the
Public API's. What that copy assumed about its own repository (script
directories, the pull-request workflow's file name, package locations, test
directories, the rule-id prefix, where file-level exceptions are allowed, and
the PR description script its issue lookup came from) is now read from
`[repository]`, so another repository, such as microcosm-collector,
can copy this version and change only its registry. The copies may diverge:
each repository owns its copy. Port a change by hand when it's useful in more
than one.
