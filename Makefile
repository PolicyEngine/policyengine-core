all: install format test build changelog

documentation:
	jb clean docs
	jb build docs
	python docs/add_plotly_to_book.py docs/_build

format:
	ruff format .
	ruff check .

install:
	uv pip install $(if $(VIRTUAL_ENV),,--system) -e ".[dev]" --config-settings editable_mode=compat

test-country-template:
	policyengine-core test policyengine_core/country_template/tests -c policyengine_core.country_template

pyright:
	python -m scripts.rules pyright --sync

test: test-country-template
	coverage run -a --branch -m pytest tests --disable-pytest-warnings --reruns 2 --reruns-delay 5
	coverage xml -i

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

# Build the source archive, then the wheel from it, into an empty dist/, and
# check what the upload would send: twine check --strict, then
# .github/check_distributions.py (rule core.distributions.package-builds).
build:
	rm -rf dist
	uv run --frozen --all-extras python -m build --outdir dist
	uv run --frozen --all-extras twine check --strict dist/*
	uv run --frozen --all-extras python .github/check_distributions.py dist

changelog:
	python .github/bump_version.py
	towncrier build --yes --version "$$(python -c "import re; print(re.search(r'version = \"(.+?)\"', open('pyproject.toml').read()).group(1))")"