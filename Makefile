all: install format test build changelog

documentation:
	uv run --locked --extra dev jb clean docs
	uv run --locked --extra dev jb build docs
	uv run --locked --extra dev python docs/add_plotly_to_book.py docs/_build

format:
	uv run --locked --extra dev ruff format .
	uv run --locked --extra dev ruff check .

# Create or update .venv with the versions uv.lock records. See
# docs/engineering/skills/dependencies.md.
install:
	uv sync --locked --extra dev

test-country-template:
	uv run --locked --extra dev policyengine-core test policyengine_core/country_template/tests -c policyengine_core.country_template

pyright:
	uv run --locked --extra dev python -m scripts.rules pyright --sync

test: test-country-template
	uv run --locked --extra dev coverage run -a --branch -m pytest tests --disable-pytest-warnings --reruns 2 --reruns-delay 5
	uv run --locked --extra dev coverage xml -i

# Compare the country template's calculated values between a base version of
# core (BASE, by default where this branch left origin/master) and this working
# tree. Lists every value that differs; OUTPUT_DIR keeps both value files.
compare-template-values:
	uv run --locked --extra dev python scripts/template_values.py run $(if $(BASE),--base "$(BASE)") $(if $(OUTPUT_DIR),--output-dir "$(OUTPUT_DIR)")

# Measure a country package's import, system build, reformed simulation, one
# household and a population sample in two Python environments side by side.
# ARGS holds the script's arguments; see docs/usage/benchmark_country_packages.md.
benchmark-country-packages:
	uv run --locked --extra dev python scripts/benchmark_country_packages.py run $(ARGS)

build:
	uv run --locked --extra dev python -m build

changelog:
	bash .github/update-version.sh
