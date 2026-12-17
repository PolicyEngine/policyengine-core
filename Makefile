.PHONY: all documentation format install test-country-template pyright test quality quality-check compare-template-values benchmark-country-packages build changelog

all: install format test build changelog

documentation:
	jb clean docs
	jb build docs
	python docs/add_plotly_to_book.py docs/_build

format:
	ruff format .
	ruff check .

# Turns on the hooks in .githooks, which run make quality before each commit
# (core.quality.pre-commit-hook), then installs the dev environment.
# core.hooksPath is shared by every worktree of the clone. .githooks/turn-on.sh
# says why it changes nothing outside the root of a git working tree, on
# Windows, when core.hooksPath is already set, or when the clone has hooks of
# its own. The leading - lets make go on to install where no sh is on PATH,
# as in a Git for Windows install whose make runs commands with cmd.exe.
install:
	-sh .githooks/turn-on.sh
	uv pip install $(if $(VIRTUAL_ENV),,--system) -e ".[dev]" --config-settings editable_mode=compat

test-country-template:
	policyengine-core test policyengine_core/country_template/tests -c policyengine_core.country_template

pyright:
	python -m scripts.rules pyright --sync

test: test-country-template
	coverage run -a --branch -m pytest tests --disable-pytest-warnings --reruns 2 --reruns-delay 5
	coverage xml -i

# The quality checks, the same in the pre-commit hook and in pr.yaml's Quality
# checks job (core.quality.make-quality): Ruff's fixes first, then every check.
quality:
	uv run --frozen --all-extras ruff check --fix .
	uv run --frozen --all-extras ruff format .
	$(MAKE) quality-check

# Every check, changing no tracked file: the lock, Ruff, Pyright and every
# quality guard in scripts/run_quality_guards.py. Pyright's --sync first makes
# .venv match uv.lock exactly, as make pyright does, removing any package the
# lock doesn't list, whose imports would change which listed errors occur. The
# guards run without site-packages (python -S), so they keep to the standard
# library. They compare baselines and rule statuses with the base branch only
# when GITHUB_BASE_REF names it, as it does in CI. Outside GitHub Actions they
# run with GH_TOKEN and GITHUB_TOKEN empty, so they only note each downgraded
# rule's tracking issue instead of looking it up on GitHub, one call per rule,
# which would slow every commit and stop one made offline; CI looks them up.
quality-check:
	uv lock --check
	uv run --frozen --all-extras ruff check .
	uv run --frozen --all-extras ruff format --check .
	uv run --frozen --all-extras python -m scripts.rules pyright --sync
	$(if $(GITHUB_ACTIONS),,GH_TOKEN= GITHUB_TOKEN=) uv run --frozen --all-extras python -S scripts/run_quality_guards.py

# Compare the country template's calculated values between a base version of
# core (BASE, by default where this branch left origin/master) and this working
# tree. Lists every value that differs; OUTPUT_DIR keeps both value files.
compare-template-values:
	python scripts/template_values.py run $(if $(BASE),--base "$(BASE)") $(if $(OUTPUT_DIR),--output-dir "$(OUTPUT_DIR)")

# Measure a country package's import, system build, reformed simulation, one
# household and a population sample in two Python environments side by side.
# ARGS holds the script's arguments; see docs/usage/benchmark_country_packages.md.
benchmark-country-packages:
	python scripts/benchmark_country_packages.py run $(ARGS)

build:
	python -m build

changelog:
	python .github/bump_version.py
	towncrier build --yes --version "$$(python -c "import re; print(re.search(r'version = \"(.+?)\"', open('pyproject.toml').read()).group(1))")"