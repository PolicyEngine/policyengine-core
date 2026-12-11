# Agent Instructions

These instructions apply repository-wide. The Rules section at the end is
generated from `rules/registry.toml`. Change a rule in the registry, never in
this file.

## Skills system

Canonical AI-facing engineering skills live under `docs/engineering/skills/`.
Use those files as the source of truth across Codex, Claude, Copilot, and other
AI tools.

When adding, moving, or reviewing tests, read
`docs/engineering/skills/testing.md`.

When reviewing changes to public APIs, architecture, documentation, or generated
artifacts, read `docs/engineering/skills/documentation_review.md`.

Before adding, changing, relaxing or removing a rule, a checker's
configuration, or a CI job that enforces one, read
`docs/engineering/skills/rules-registry.md`.

When the Pyright check fails, or before changing the Pyright settings, its
baseline or its pinned version, read `docs/engineering/skills/type-checking.md`.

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

- `core.quality.every-package-type-checked`: Every package that [repository].packages names (today only policyengine-core, at the repository root) is listed by a Pyright rule, so the pyright CI job type-checks it. (blocking: quality guard `pyright-coverage`)
- `core.quality.pyright`: policyengine_core and tests have no Pyright errors other than those rules/baselines/pyright-policyengine-core.txt lists, checked at Pyright's standard level for Linux with the Pyright version pinned in scripts/rules/pyright.py, in the environment uv sync --frozen --all-extras makes from uv.lock. The list may only shrink: an error it doesn't list fails, and so does a listed error that no longer occurs. (blocking: pyright in `.`)
- `core.quality.ruff-format`: All Python files, Jupyter notebooks and Python code blocks in Markdown files are formatted with ruff format. (blocking: ruff format)
- `core.quality.ruff-lint`: All Python files and Jupyter notebooks pass ruff check with Ruff's E and F rules selected, except the codes that pyproject.toml's [tool.ruff.lint] ignore lists. (blocking: ruff check (E, F))
- `core.quality.rules-tool-tests-pass`: The rules tool's own tests, the unittest tests under scripts/rules/tests, pass in pr.yaml's rules job, on Ubuntu with Python 3.13 and only the standard library. (blocking: CI job `rules`)
- `core.quality.tests-pass`: The country template's tests under policyengine_core/country_template/tests (its YAML tests and test_microsimulation.py) and every pytest test under tests/ pass in pr.yaml's Test job (make test), on Ubuntu and Windows with Python 3.11, 3.12, 3.13 and 3.14; the smoke tests under tests/smoke skip there, because the job installs no country package and the policyengine-us microsimulation test runs only when RUN_SMOKE_TESTS is 1. (blocking: CI job `Test`)

### CI workflows and scripts

- `core.ci.workflows-pass-actionlint`: Every workflow passes actionlint 1.7.12, which also runs shellcheck on each run: step. (blocking: CI job `lint-workflows`)

### Process and repository hygiene

- `core.agents.adapters-point-to-agents-md`: CLAUDE.md only points to AGENTS.md: it names no other document, holds no generated rules block and has at most 20 non-empty lines. Guidance goes in AGENTS.md and the skills it points to, and rules in rules/registry.toml. (blocking: quality guard `rules-registry`)
- `core.process.changelog-fragment`: Every pull request adds a changelog fragment directly in changelog.d/, not in a subdirectory, named with a short slug and its type, such as fix-enum-utf8-bytes.fixed.md, with a type of breaking, added, changed, fixed or removed; the release reads only files directly in changelog.d/, and the check-changelog job fails a pull request whose changelog.d/ holds no file other than .gitkeep. (blocking: CI job `check-changelog`)
- `core.process.rules-registry`: Every rule is registered in rules/registry.toml, is enforced where it claims to be, and its rendered views are current. (blocking: quality guard `rules-registry`)

### Distributions and releases

- `core.distributions.package-builds`: The wheel and the source archive build with python -m build (make build) in every run of pr.yaml's Test job. (blocking: CI job `Test`)

### Documentation

- `core.docs.documentation-builds`: The Jupyter Book documentation under docs/ builds with make documentation in every run of pr.yaml's Test job. (blocking: CI job `Test`)

### Country package compatibility

- `core.compatibility.country-smoke-tests`: Core installed together with the policyengine-us, policyengine-uk and spm-calculator releases that .github/requirements/legacy-country-smoke.txt pins passes the smoke-marked tests under tests/smoke, which build each country's tax-benefit system, on Ubuntu and Windows with Python 3.11, 3.12, 3.13 and 3.14; the job sets RUN_SMOKE_TESTS to 0, so the policyengine-us microsimulation test is skipped. (blocking: CI job `SmokeTestForMultipleVersions`)
- `core.compatibility.policyengine-us-main-python-tests`: On every pull request that is not a draft, policyengine-us's Python tests, at the commit of its latest successful release run, run with this core, and the comparison with that run's results reports each test this core breaks as a neutral check and a pull-request comment, or only in the job summary on a pull request from a fork. (advisory: CI job `PolicyEngineUSPlan`, `PolicyEngineUSRest`, `PolicyEngineUSMicrosimulation`, `PolicyEngineUSSPM`, `PolicyEngineUSContrib`, `PolicyEngineUSCompare`, not blocking)

<!-- END GENERATED: rules -->
