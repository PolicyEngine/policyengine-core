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

install:
	uv sync --frozen --all-extras

test-country-template:
	uv run --frozen --all-extras policyengine-core test policyengine_core/country_template/tests -c policyengine_core.country_template

pyright:
	uv run --frozen --all-extras python -m scripts.rules pyright

test: test-country-template
	uv run --frozen --all-extras coverage run -a --branch -m pytest tests --disable-pytest-warnings --reruns 2 --reruns-delay 5
	uv run --frozen --all-extras coverage xml -i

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
