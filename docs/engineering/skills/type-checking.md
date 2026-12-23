# Type checking

Read this before changing the Pyright settings, the Pyright baseline or the
pinned Pyright version, and when the Pyright check fails.

## Rules

Pyright type-checks core on every pull request, through `make quality-check`
in the Quality checks job (`quality`) of `.github/workflows/pr.yaml`, and
before each commit, through the pre-commit hook's `make quality` (see
[make quality](rules-registry.md#make-quality)):

- `core.quality.pyright`: `policyengine_core` and `tests` have no Pyright
  errors other than those `rules/baselines/pyright-policyengine-core.txt`
  lists, and the list may only shrink. The rule's status is `ratcheted`: core
  had these errors when the check was added, and issue #698 tracks bringing
  them to zero. The rule's `[rule.baseline] count` in `rules/registry.toml`
  says how many are left.
- `core.quality.every-package-type-checked`: a Pyright rule lists every
  package that `[repository].packages` in `rules/registry.toml` names. Today
  that is only policyengine-core, at the repository root (`.`). The
  `pyright-coverage` check, which `scripts/run_quality_guards.py` runs in
  `make quality-check`, checks it.

## Running the check

From the repository root, on Linux or macOS:

```bash
make pyright                                 # the same as the next command
uv run --frozen --all-extras python -m scripts.rules pyright
python -m scripts.rules pyright --list-packages
```

`uv run --frozen --all-extras` first syncs `.venv` from `uv.lock`, creating
it if needed and installing or updating every locked package, but leaves in
place a package `uv.lock` doesn't list (a country package installed into
`.venv` by hand, for example). To remove those too, pass `--sync`, which runs
`uv sync --frozen --all-extras` first; `make quality-check` passes it. Without
`uv run`, `python -m scripts.rules pyright` checks `.venv` as it is.

The check:

- runs one pinned Pyright version, `PYRIGHT_VERSION` in
  `scripts/rules/pyright.py`, through `uv tool run`;
- points it at the interpreter of the locked environment (`.venv/bin/python`),
  so imports resolve against the locked dependencies. On Windows, uv puts that
  interpreter at `.venv\Scripts\python.exe`, which the check doesn't look for,
  so it doesn't run there;
- checks the paths in `[tool.pyright] include` in `pyproject.toml`
  (`policyengine_core` and `tests`), at the level `typeCheckingMode` sets
  (`standard`, Pyright's default) and for the platform `pythonPlatform` sets
  (`Linux`, as in CI, so a run on macOS reports the same errors). Without an
  `include`, Pyright would check the whole repository. The rules guard fails
  when a package a Pyright rule lists has no `include` or has a
  `pyrightconfig.json`, which Pyright would read instead.

The list quotes Pyright's English messages, and Pyright prints its messages in
the language the environment names (`LC_ALL` or `LANG` set to `de` or
`de-DE`, for example, or `VSCODE_NLS_CONFIG`, which VS Code passes to the
processes it starts). If the check's output isn't in English, every listed
error reads as new: run it again with `LC_ALL=C.UTF-8` and without
`VSCODE_NLS_CONFIG`.

Pyright checks for the Python version of `.venv`, which uv takes from
`.python-version` unless `UV_PYTHON`, or the `python-version` input of
`astral-sh/setup-uv` in a CI job, names another. Another Python version can
report different errors, so the Quality checks job names none.

Other settings can weaken the check without failing anything:

- in `[tool.pyright]`: narrowing `include` (the errors in the paths it drops
  then read as fixed), `exclude`, `ignore`, a lower `typeCheckingMode` or a
  rule set to `"none"`, `"information"` or `"warning"` (the check counts only
  errors);
- in a Python file: a `# pyright: basic` comment or one that turns a rule off
  or below error (`# pyright: reportOptionalMemberAccess=false`), and a
  `# type: ignore` comment before the file's first statement, which hides
  every error in the file.

Review a change to them as you would a rule change.

### Why one pinned version

Pyright's messages and checks change between releases, and the baseline quotes
messages, so a new release can report a listed error with different text. A
pinned version means a new Pyright release can't change the check's result.

To upgrade Pyright, change `PYRIGHT_VERSION` in its own pull request (it is part
of the rules tool, copied from PolicyEngine/microcosm-emitter, so change it
there first). The new version may report listed errors with different text,
which a person rewrites the list for (see "When errors stay but their entries
change" below), and may report errors that are new: fix them, or stop and
report them.

## Baselines

### How the baseline works

`rules/baselines/pyright-policyengine-core.txt` lists the errors core may still
have, one line per error, sorted:

```text
<path> :: <Pyright rule> :: <first line of the message>
```

Entries carry no line numbers, so editing elsewhere in a file doesn't change
them. The check fails on an error the baseline doesn't list, and on an entry
for an error that no longer occurs, so a pull request that fixes an error
removes its entry in the same commit, and the baseline only shrinks.

After fixing errors, or when the check reports entries that no longer occur:

1. run `python -m scripts.rules pyright --sync --write-baseline`. It rewrites
   the baseline as the errors that occur now, and refuses when one of them
   isn't already listed;
2. set `count` under the rule's `[rule.baseline]` in `rules/registry.toml` to
   the number of entries left;
3. run `python -m scripts.rules render`. `docs/generated/rules.md` shows the
   count, and `make quality-check` fails when that page is out of date.

What stops the baseline growing is the rules guard (run by
`make quality-check`), which compares the registry with the base branch when
`GITHUB_BASE_REF` names it, as it does in the Quality checks job. It fails
when:

- the rule's baseline count doesn't match its file, or is higher than on the
  base branch (to compare with `master` locally, run
  `python -m scripts.rules guard --base-ref origin/master`);
- the rule becomes weaker than on the base branch (`enforced` to `ratcheted`,
  or `ratcheted` to `advisory`) without a `[rule.downgrade]` section that
  gives a `reason` and the number of an open issue that tracks restoring the
  rule;
- a package that an enforced or ratcheted Pyright rule listed on the base
  branch is listed by none, whether or not a `[rule.downgrade]` section is
  present. Deleting the package's `pyproject.toml` allows it, and so does an
  earlier pull request that made the rule `advisory`;
- a `[rule.downgrade]` section's `issue` isn't an open issue in this
  repository. In CI the guard looks it up with the job's token; locally,
  without a token, it prints a note instead. To check it locally, run it with
  `GH_TOKEN="$(gh auth token)"`.

The guard doesn't catch every weakening of this rule. `core.quality.pyright`
already has a `[rule.downgrade]` section, naming issue #698, so the guard
accepts a further weakening of its status with only a note. And a rule with a
new id (the rule renamed, or replaced by another) has no count on the base
branch to compare with, so its count may start higher. Review changes to the
rule in the registry's diff.

Neither check looks at which entries changed. A pull request that fixes one
listed error, adds a new one and swaps the two entries in the list keeps the
count and passes both the Pyright check and the rules guard. Only a review of
the list's diff catches it: a pull request should only remove entries, apart
from the rewrite below.

### When errors stay but their entries change

Some changes make the check report listed errors as new errors, together with
as many listed entries that no longer occur, although no error was added:

- moving code to another file, since each entry names its file;
- editing a type or name that an entry quotes, for example rewriting
  `List[int]` as `list[int]`;
- a change to `uv.lock` that changes the text of a message, since many entries
  quote numpy or pandas types;
- a new Pyright version.

`--write-baseline` refuses these, because the new text isn't listed. Rewriting
the list is a decision for a person, as is any change that adds entries: an
agent stops and reports the errors, as below. A person rewrites the list from
the repository root:

```bash
baseline=rules/baselines/pyright-policyengine-core.txt
grep '^#' "$baseline" > baseline-header.txt &&
  rm "$baseline" &&
  python -m scripts.rules pyright --sync --write-baseline &&
  { cat baseline-header.txt; grep -v '^#' "$baseline"; } > baseline-new.txt &&
  mv baseline-new.txt "$baseline" &&
  rm baseline-header.txt
```

Without a list, `--write-baseline` writes every error and a header of its own;
the commands after it put the old header back. If a command fails, the rest
don't run; restore the list with `git checkout -- "$baseline"`. Then set the
count and render as above, check that the count is no higher than on `master`
(`python -m scripts.rules guard --base-ref origin/master`), and read the list's
diff: each added entry should replace a removed entry for the same error.

On 2026-12-16 Anthony Volk approved that the agents preparing the pull requests
that split core's long files (#793) and fix its listed Ruff findings (#732) run
these commands themselves when the list's total doesn't rise and each added
entry pairs with a removed one for the same Pyright rule and message (for a
rewritten type, the same rule in the same function). Each such pull request's
description gives a table of the changed entries, which its reviewer checks
against the list's diff.

### When you can't fix Pyright errors

Weakening the Pyright rule is a decision for a person, not an agent. If Pyright
reports errors you can't fix in your pull request, including after a Pyright
upgrade, stop and report them: list the errors and say what you tried. Don't:

- add entries to the baseline, or raise its count;
- change the rule's `status`, or add or change a `[rule.downgrade]` section;
- rename, replace or remove the rule;
- remove the package from the rule's `enforcer.projects`;
- weaken the settings above, in `[tool.pyright]` or in a file's comments.

Fixing errors and shrinking the baseline is fine.

Once the baseline is empty, delete it, make the rule `enforced` and remove its
`[rule.baseline]` and `[rule.downgrade]` sections, which an enforced rule can't
have. That pull request then closes issue #698. Closing the issue while the
section still names it fails the guard on every pull request.

## Fixing errors

- Prefer narrowing a type (an `isinstance` check, an early return) or
  correcting an annotation to `cast`.
- If an error shows a real bug, first write a test that demonstrates it, then
  fix it.
- Suppressing an error is a decision for a person, as adding an entry to the
  list is: the comment hides the error without fixing it. Two registry rules
  cover it. `core.quality.inline-suppressions-only-shrink` counts every
  `type: ignore` and `pyright: ignore` comment with the repository's other
  suppressions, and the total may not grow, except up to the `max_count` a
  person recorded for the rule on the base branch; beyond it a new one is
  allowed only in place of one removed. `core.quality.suppressions-explained`
  requires each to name the rule in brackets and give a reason after it:
  `# pyright: ignore[reportAttributeAccessIssue]  # <reason>`. If suppressing
  is the only way, stop and report it, as above.
