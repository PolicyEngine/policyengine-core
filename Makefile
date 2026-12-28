.PHONY: all documentation format install test-country-template pyright test changed-line-coverage quality quality-check compare-template-values benchmark-country-packages build changelog public-names

all: install format test build changelog

# Every Python command runs through uv run --frozen --all-extras, in the .venv
# that make install creates from uv.lock.
documentation:
	uv run --frozen --all-extras jb clean docs
	uv run --frozen --all-extras jb build docs
	uv run --frozen --all-extras python docs/add_plotly_to_book.py docs/_build

format:
	uv run --frozen --all-extras ruff format .
	uv run --frozen --all-extras ruff check .

# Turns on the hooks in .githooks, which run make quality before each commit
# (core.quality.pre-commit-hook), then installs the dev environment.
# core.hooksPath is shared by every worktree of the clone. .githooks/turn-on.sh
# says why it changes nothing outside the root of a git working tree, on
# Windows, when core.hooksPath is already set, or when the clone has hooks of
# its own. The leading - lets make go on to install where no sh is on PATH,
# as in a Git for Windows install whose make runs commands with cmd.exe.
install:
	-sh .githooks/turn-on.sh
	uv sync --frozen --all-extras

test-country-template:
	uv run --frozen --all-extras policyengine-core test policyengine_core/country_template/tests -c policyengine_core.country_template

pyright:
	uv run --frozen --all-extras python -m scripts.rules pyright

test: test-country-template
	uv run --frozen --all-extras coverage run -a --branch -m pytest tests --disable-pytest-warnings --reruns 2 --reruns-delay 5
	uv run --frozen --all-extras coverage xml -i

# At least 80% of the lines a branch changes in policyengine_core that
# coverage.py measures must have run in the tests (rule
# core.quality.diff-coverage), a line counting as run if any report says so.
# COVERAGE_REPORTS defaults to the coverage.xml that make test writes, and
# COMPARE_WITH to origin/master, the branch's base after git fetch origin
# master. make test adds to an earlier .coverage file, so run
# uv run --frozen --all-extras coverage erase before it. coverage.py names
# each module relative to policyengine_core, and diff-cover also looks a
# changed file up by that name, so --include counts only changed files under
# policyengine_core. pr.yaml's Changed-line coverage job passes the four
# Ubuntu Test runs' reports and HEAD^1, the base branch in the merge commit
# CI checks out.
COVERAGE_REPORTS ?= coverage.xml
COMPARE_WITH ?= origin/master

changed-line-coverage:
	uv run --frozen --all-extras diff-cover $(COVERAGE_REPORTS) --compare-branch=$(COMPARE_WITH) --include 'policyengine_core/**/*.py' --fail-under=80

# The quality checks, the same in the pre-commit hook and in pr.yaml's Quality
# checks job (core.quality.make-quality): Ruff's fixes first, then every check.
quality:
	uv run --frozen --all-extras ruff check --fix .
	uv run --frozen --all-extras ruff format .
	$(MAKE) quality-check

# Every check, changing no tracked file: the lock, Ruff, Pyright, Import Linter,
# every quality guard in scripts/run_quality_guards.py, check-formulas and
# check-usage.
# Pyright's --sync first makes .venv match uv.lock exactly, removing any package
# the lock doesn't list, whose imports would change which listed errors occur
# (make pyright leaves it). lint-imports checks the imports between core's
# packages against the contract in pyproject.toml
# (core.quality.package-imports), without its cache, which misses what adding or
# removing a module changes for a file that imports it. The guards compare
# baselines and rule statuses with the base branch only when GITHUB_BASE_REF
# names it, as it does in CI. Outside GitHub Actions they run with GH_TOKEN and
# GITHUB_TOKEN empty, so they only note each downgraded rule's tracking issue
# instead of looking it up on GitHub, one call per rule, which would slow every
# commit and stop one made offline; CI looks them up. check-formulas compares
# the country template's formulas, and check-usage its uses of core, with the
# base branch when GITHUB_BASE_REF names it, and otherwise with the last commit.
quality-check:
	uv lock --check
	uv run --frozen --all-extras ruff check .
	uv run --frozen --all-extras ruff format --check .
	uv run --frozen --all-extras python -m scripts.rules pyright --sync
	uv run --frozen --all-extras lint-imports --no-cache pyproject.toml
	$(if $(GITHUB_ACTIONS),,GH_TOKEN= GITHUB_TOKEN=) uv run --frozen --all-extras python scripts/run_quality_guards.py
	uv run --frozen --all-extras policyengine-core check-formulas --base-ref $(if $(GITHUB_BASE_REF),origin/$(GITHUB_BASE_REF),HEAD)
	uv run --frozen --all-extras policyengine-core check-usage --base-ref $(if $(GITHUB_BASE_REF),origin/$(GITHUB_BASE_REF),HEAD)

# Compare the country template's calculated values between a base version of
# core (BASE, by default where this branch left origin/master) and this working
# tree. Lists every value that differs; OUTPUT_DIR keeps both value files.
compare-template-values:
	uv run --frozen --all-extras python scripts/template_values.py run $(if $(BASE),--base "$(BASE)") $(if $(OUTPUT_DIR),--output-dir "$(OUTPUT_DIR)")

# Measure a country package's import, system build, reformed simulation, one
# household and a population sample in two Python environments side by side.
# ARGS holds the script's arguments; see docs/usage/benchmark_country_packages.md.
benchmark-country-packages:
	uv run --frozen --all-extras python scripts/benchmark_country_packages.py run $(ARGS)

# Write policyengine_core/_public_names/public_names.json, the snapshot of the
# names of core's public modules and of their classes' public members, from
# the code (rule core.quality.public-names-snapshot). Run it after adding,
# removing or renaming a public name, and commit the file.
public-names:
	uv run --frozen --all-extras python -m scripts.public_names

# Build the source archive, then the wheel from it, into an empty dist/, and
# check what the upload would send: twine check --strict, then
# .github/check_distributions.py (rule core.distributions.package-builds).
build:
	rm -rf dist
	uv run --frozen --all-extras python -m build --outdir dist
	uv run --frozen --all-extras twine check --strict dist/*
	uv run --frozen --all-extras python .github/check_distributions.py dist

# What the release job runs after a merge: with fragments in changelog.d, it
# bumps the version, builds CHANGELOG.md and relocks; without, it changes
# nothing.
changelog:
	bash .github/update-version.sh
