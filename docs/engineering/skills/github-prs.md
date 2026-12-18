# GitHub PRs

These rules apply to every developer and AI agent opening pull requests in this
repository.

## Repository and branch

Open PRs against `master` in `PolicyEngine/policyengine-core`.

Before creating or sharing a PR:

1. Confirm the canonical repository is reachable:
   `gh repo view PolicyEngine/policyengine-core --json nameWithOwner`.
2. Add the required towncrier changelog fragment under `changelog.d/`.
3. Push the current branch to `PolicyEngine/policyengine-core`.
4. Create the PR against `master`.
5. Verify the PR head repository before reporting it:
   `gh pr view <PR> --repo PolicyEngine/policyengine-core --json headRepositoryOwner,headRepository`.

If you cannot push to the canonical repository, stop and ask for access. Do not
open a fork PR as a fallback unless the user explicitly asks for one.

## Changelog fragment

A changelog entry is required before opening, replacing, or sharing a PR. When a
user asks an AI agent to open a PR, the agent must check for an appropriate
fragment and add one if it is missing before running `gh pr create`.

Use towncrier fragments in this format:

```text
changelog.d/<short-slug>.<type>.md
```

Allowed `<type>` values are configured in `pyproject.toml`:

- `breaking`
- `added`
- `changed`
- `fixed`
- `removed`

Examples:

```text
changelog.d/fix-enum-utf8-bytes.fixed.md
changelog.d/add-agent-pr-guidance.changed.md
```

Write one concise Markdown sentence in the fragment. Use `fixed` for bug fixes,
`added` for new user-facing capabilities, `changed` for behavior, documentation,
tooling, or refactors, `removed` for removals, and `breaking` only for changes
that intentionally break compatibility. Prefer updating an existing branch
fragment over adding duplicate fragments for the same PR.

Do not run `make changelog` for a PR. The release workflow builds
`CHANGELOG.md` from fragments after merge.

Dependabot's weekly pull requests change only `uv.lock` and need no fragment:
`.github/check_changelog.py` passes them, and their merge releases nothing
(rule `core.distributions.lock-only-merges-release-nothing`). Every other pull
request needs one, including a person's change to `uv.lock`.

## PR title

Do not add `[codex]`, `[claude]`, `[copilot]`, or other agent labels to PR
titles. Use a plain descriptive title.

## PR body

Keep the description concrete:

- Make the first line `Fixes #ISSUE_NUMBER`, naming the open issue in this
  repository that the PR fixes, with nothing before it
  (`core.process.pr-tracking-issue`). The PR description job checks it
  whenever the PR is opened, edited, reopened or pushed to; a PR Dependabot
  opens needs none. Never name an issue that a `[rule.downgrade]` in
  `rules/registry.toml` names: merging would close it, and the registry check
  would then fail every PR until someone reopens it. Nothing checks this. Open
  an issue for the PR's part of that work, name it on the first line, and write
  `Part of #N` below. Only the PR that removes the last `[rule.downgrade]`
  naming an issue names that issue itself.
- Summarize the user-visible behavior change.
- List the tests or checks run.
- Call out any commands that were not run and why.

## policyengine-us compatibility

policyengine-us CI installs each new Core release, so a Core change can break
policyengine-us right after it is released. On every push to a PR marked ready
(not a draft), CI runs policyengine-us main's Python tests (not its YAML tests)
against the PR's Core and compares them with policyengine-us's latest
successful release run. It takes about 30 minutes. Mark a draft ready to start
it.

Before reporting a PR as ready for review or merge, wait for the bot comment
headed **policyengine-us main against this Core**. The bot keeps one comment
and edits it on each push, so check that its commit is the PR's head commit.

- **No policyengine-us test breaks**: the PR does not affect policyengine-us's
  Python tests.
- **This Core breaks N policyengine-us tests**: list those tests in your
  report. The check is neutral, not a failure, because the change may be
  intended. If it is, policyengine-us needs a fix right after this Core is
  released.
- **No comment for the head commit**: a policyengine-us job failed before
  the comparison. Report the failed job; do not treat it as no effect.
