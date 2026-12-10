# Type checking

Read this before changing the Pyright settings, the Pyright baseline or the
pinned Pyright version, and when the Pyright check fails.

## Rules

Pyright type-checks core on every pull request, in the `pyright` job of
`.github/workflows/pr.yaml`:

- `core.quality.pyright`: `policyengine_core` and `tests` have no Pyright
  errors other than those `rules/baselines/pyright-policyengine-core.txt`
  lists, and the list may only shrink. The rule's status is `ratcheted`: core
  had 8,305 errors when the check was added (1,213 in `policyengine_core` and
  7,092 in `tests`, at `master` `52ec560`), and issue #698 tracks bringing
  them to zero.
- `core.quality.every-package-type-checked`: a Pyright rule lists every
  package that `[repository].packages` in `rules/registry.toml` names. Today
  that is only policyengine-core, at the repository root (`.`). The rules guard
  in the `rules` job checks it.

## Running the check

From the repository root:

```bash
make pyright                                 # the same as the next command
python -m scripts.rules pyright --sync
python -m scripts.rules pyright --list-packages
```

`--sync` first runs `uv sync --frozen --all-extras`, which creates or updates
`.venv` from `uv.lock`; leave it out to check `.venv` as it is.

The check:

- runs one pinned Pyright version, `PYRIGHT_VERSION` in
  `scripts/rules/pyright.py`, through `uv tool run`;
- points it at the interpreter of the locked environment (`.venv/bin/python`),
  so imports resolve against the locked dependencies;
- checks the paths in `[tool.pyright] include` in `pyproject.toml`
  (`policyengine_core` and `tests`), at the level `typeCheckingMode` sets
  (`standard`, Pyright's default) and for the platform `pythonPlatform` sets
  (`Linux`, as in CI, so a run on macOS or Windows reports the same errors).
  Without an `include`, Pyright would check the whole repository. The rules
  guard fails when a package a Pyright rule lists has no `include` or has a
  `pyrightconfig.json`, which Pyright would read instead.

Other `[tool.pyright]` settings can weaken the check without failing anything,
for example `exclude`, `ignore`, a lower `typeCheckingMode` or a rule set to
`"none"`. Review a change to them as you would a rule change.

### Why one pinned version

Pyright's messages and checks change between releases, and the baseline quotes
messages. For example, one error in the simulation API reads
`Series | Unknown | DataFrame` with Pyright 1.1.409 and
`Series | Unknown | Self@DataFrame` with 1.1.414. A pinned version means a new
Pyright release can't change the check's result.

To upgrade Pyright, change `PYRIGHT_VERSION` in its own pull request (it is part
of the rules tool, copied from PolicyEngine/microcosm-emitter, so change it
there first), and fix the errors the new version reports.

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
   the number of entries left.

What stops the baseline growing is the rules guard (`rules` job), which
compares the registry with the base branch. It fails when:

- the rule's baseline count doesn't match its file, or is higher than on the
  base branch;
- the rule becomes weaker than on the base branch (`enforced` to `ratcheted`,
  or `ratcheted` to `advisory`), or the package leaves the Pyright rules,
  without a `[rule.downgrade]` section that gives a `reason` and the number of
  an open issue that tracks restoring the rule;
- a `[rule.downgrade]` section's `issue` isn't an open issue in this
  repository. In CI the guard looks it up with the job's token; locally,
  without a token, it prints a note instead. To check it locally, run it with
  `GH_TOKEN="$(gh auth token)"`.

It doesn't check which entries changed: a change that fixes one error and adds
another keeps the count and passes the guard, though the `pyright` job still
fails on the new error.

### When you can't fix Pyright errors

Weakening the Pyright rule is a decision for a person, not an agent. If Pyright
reports errors you can't fix in your pull request, including after a Pyright
upgrade, stop and report them: list the errors and say what you tried. Don't:

- add entries to the baseline, or raise its count;
- change the rule's `status`, or add or change a `[rule.downgrade]` section;
- remove the package from the rule's `enforcer.projects`;
- weaken the `[tool.pyright]` settings (see above).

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
- Suppress an error only as a last resort, naming the rule and giving the
  reason on the same line:
  `# pyright: ignore[reportAttributeAccessIssue]  # <reason>`.
