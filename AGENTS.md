# Agent Instructions

These instructions apply repository-wide.

## Skills system

Canonical AI-facing engineering skills live under `docs/engineering/skills/`.
Use those files as the source of truth across Codex, Claude, Copilot, and other
AI tools.

When adding, moving, or reviewing tests, read
`docs/engineering/skills/testing.md`.

When reviewing changes to public APIs, architecture, documentation, or generated
artifacts, read `docs/engineering/skills/documentation_review.md`.

## GitHub PRs

Read `docs/engineering/skills/github-prs.md` before opening, replacing, or
sharing any pull request.

Before creating or sharing any PR, all developers and agents must:

1. Confirm the target remote is the canonical repository:
   `gh repo view PolicyEngine/policyengine-core --json nameWithOwner`.
2. Add a towncrier changelog fragment in `changelog.d/` using the format
   documented in `docs/engineering/skills/github-prs.md`.
3. Push the branch to `PolicyEngine/policyengine-core`.
4. Create the PR against `master`.
5. Verify the PR head repository before reporting it.

If you cannot push to the canonical repository, stop and ask for access. Do not
open a fork PR as a fallback unless the user explicitly asks for one.

After opening a PR, wait for the bot comment that says whether the PR breaks
any policyengine-us tests, and include its result when you report the PR. See
the policyengine-us compatibility section of
`docs/engineering/skills/github-prs.md`.

## Rules

<!-- BEGIN GENERATED: rules (python -m scripts.rules render) -->

Every rule for this repository lives in `rules/registry.toml` and is rendered,
with its enforcement and gaps, in `docs/generated/rules.md`. Blocking rules
fail CI. Doc-only rules are not checked automatically, so follow them yourself.
To add or change a rule, read `docs/engineering/skills/rules-registry.md`.

### Code quality

- `core.quality.inline-suppressions-only-shrink`: The total number of inline suppressions may not grow. Every suppression directive in a tracked Python file (a # noqa; Ruff's ruff: ignore, disable and file-ignore forms; a file-level ruff: noqa or flake8: noqa on its own line; the isort directives that switch off import sorting; and a type: ignore or pyright: ignore comment) is listed in rules/baselines/noqa-comments.txt, one entry per directive as `<path>: <codes>`, and the total may not grow against the base branch: a pull request may add a suppression only by removing another. The check counts directives only, so it does not stop a swap at the same total, a rename, or a code added to an existing comment. (blocking: quality guard `noqa-comments`)
- `core.quality.ruff-format`: All Python is formatted with ruff format. (blocking: ruff format)
- `core.quality.ruff-lint`: Python passes ruff check with pyproject.toml's selection. (blocking: ruff check (E, F))
- `core.quality.suppressions-explained`: Every noqa, ruff: disable, ruff: ignore, ruff: file-ignore, type: ignore and pyright: ignore comment names what it suppresses and says why: a noqa comment, line-level or file-level (ruff: noqa, flake8: noqa), lists its Ruff codes; a ruff: disable, ruff: ignore or ruff: file-ignore comment lists its Ruff codes in brackets; a type: ignore or pyright: ignore comment lists its type checker's rule names in brackets; and the comment also gives a reason in another # part, as # noqa: CODE  # reason or # type: ignore[code]  # reason; apart from the suppressions rules/baselines/suppressions.txt lists. (blocking: quality guard `suppressions`)
- `core.quality.tests-pass`: Tests pass. (blocking: CI job `Test`)

### CI workflows and scripts

- `core.ci.workflows-pass-actionlint`: Workflows pass actionlint. (blocking: CI job `lint-workflows`)

### Process and repository hygiene

- `core.agents.adapters-point-to-agents-md`: CLAUDE.md only points to AGENTS.md. (blocking: quality guard `rules-registry`)
- `core.process.changelog-fragment`: Every PR adds a changelog fragment in changelog.d/. (blocking: CI job `check-changelog`)
- `core.process.rules-registry`: Every rule is registered in rules/registry.toml, is enforced where it claims to be, and its rendered views are current. (blocking: quality guard `rules-registry`)

### Country package compatibility

- `core.compatibility.country-smoke-tests`: Core with the legacy country packages passes the smoke tests. (blocking: CI job `SmokeTestForMultipleVersions`)

<!-- END GENERATED: rules -->
