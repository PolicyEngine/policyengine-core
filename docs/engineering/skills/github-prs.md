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

A fragment is a file directly in `changelog.d/`, not in a folder there, where:

- `<short-slug>` is lowercase letters, digits and hyphens, starting with a
  letter or digit. Don't name it after a branch whose name holds `/`, such as
  `claude/fix-enum`: that puts the fragment in a folder.
- `<type>` is one of the `[[tool.towncrier.type]]` directories in
  `pyproject.toml`:
  - `breaking`
  - `added`
  - `changed`
  - `fixed`
  - `removed`
- the file holds text, not only white space.

`.github/changelog_fragments.py` holds this definition, and both the PR check
(`.github/check_changelog.py`) and the release's version bump
(`.github/bump_version.py`) read `changelog.d/` through it (rule
`core.distributions.version-from-fragments`). So the PR check fails on any
other file in `changelog.d/`, and if one reaches `master`, the release stops on
it rather than releasing without it.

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

## Releases

A merge to `master` that adds changelog fragments releases core: push.yaml's
`versioning` job raises the version in `pyproject.toml` from the fragments'
types (a `breaking` fragment makes a major release, `added` or `removed` a
minor one, anything else a patch) and commits it with `CHANGELOG.md` and the
relocked `uv.lock` as "Update PolicyEngine Core", and the jobs that run on that
commit publish it.

`make build` builds and checks what PyPI receives (rule
`core.distributions.package-builds`). It empties `dist/`, builds the source
archive and then the wheel from it with `python -m build`, and then runs:

1. `twine check --strict`, which reads both files' metadata and fails when the
   README text or its content type is missing (twine renders only
   reStructuredText, so it doesn't check how PyPI shows core's Markdown
   README);
2. `.github/check_distributions.py`, which requires `dist/` to hold exactly the
   source archive and the wheel at `pyproject.toml`'s version, and the source
   archive to hold only `policyengine_core/`, `pyproject.toml`, `README.md`,
   `LICENSE` and `CHANGELOG.md` (the `only-include` list in `pyproject.toml`'s
   `[tool.hatch.build.targets.sdist]`), plus the `.gitignore` and `PKG-INFO`
   hatchling adds (rule `core.distributions.archive-holds-only-the-package`),
   and the wheel to hold the data files core reads from an installed copy,
   today `policyengine_core/_public_names/public_names.json` (rule
   `core.quality.public-names-snapshot`), before the install check;
3. an install check in the same script: it installs the wheel with
   `uv pip install`, resolving core's dependencies from PyPI as a user's
   install does, into a new virtual environment in a temporary folder outside
   the checkout, and runs `import policyengine_core` and
   `policyengine-core --help` there. Those commands get only the `PATH`,
   `HOME` and `UV_*` variables, so no credential reaches them unless a `UV_*`
   variable holds it, such as uv's `UV_INDEX_<name>_PASSWORD`, which no
   workflow sets; the OpenID Connect token variables that `Publish`'s steps
   get, for example, don't (rule
   `core.distributions.install-check-outside-the-checkout`). Proxy and
   certificate settings such as `HTTPS_PROXY` and `SSL_CERT_FILE` don't reach
   them either, so behind a proxy that uv needs them for, the install check
   fails after the build and `twine check` have passed.

pr.yaml's "Build and check distributions" job (`build-packages`) runs
`make build` once for each pull request, and push.yaml's `Publish` job runs it
again on the release commit before uploading the two files.

Publishing follows a fixed order (rule `core.distributions.release-order`):
`Publish` runs only after the release commit's `Test` job passes, uploads to
PyPI, and only then pushes the git tag of the version with
`.github/publish-git-tag.sh`. PyPI accepts the upload through trusted
publishing: only `Publish`, in the `pypi` environment with `id-token: write`,
can upload, and no other job, composite action or Makefile recipe declares
those or runs an upload command (rule `core.distributions.release-credentials`).
There is no stored PyPI token.

push.yaml's `Test` job, which `Publish` waits for, fails whenever a test
fails: it runs exactly `make test`, with nothing in the workflow or the
Makefile that ignores or hides a failing command (rule
`core.ci.test-failures-fail-the-test-job`). `tests/core/test_release_tagging.py`
holds the tests behind these three rules.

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
