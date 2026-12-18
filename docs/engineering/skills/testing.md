# Testing Skill

Use this skill whenever adding, moving, or reviewing tests.

## Commands

Use `uv run --frozen --all-extras` for Python commands, as the Makefile does,
so they run in `.venv` with the versions `uv.lock` records.

Common checks:

```bash
uv run --frozen --all-extras pytest tests/core/enums/test_enum.py -v
uv run --frozen --all-extras pytest tests/core/test_file.py::test_name -v
make format
make test
make documentation
```

Run the narrowest test that proves the change while working. Before handing off a
broader behavioral change, run the relevant focused tests and formatting check.

pr.yaml's `Test` job runs `make install` and `make test` on Python 3.11, 3.12,
3.13 and 3.14, on Ubuntu and Windows. It sets `UV_PYTHON` to each run's version,
because uv otherwise uses the one in `.python-version` (rule
`core.ci.test-job-runs-each-python`).

## Placement

- Put core package tests under `tests/core/`.
- Put smoke tests under `tests/smoke/`.
- Keep fixtures under `tests/fixtures/` unless pytest fixture discovery requires
  a local `conftest.py`.
- Do not add tests inside `policyengine_core/`.

## Fixture and dependency boundaries

- Keep root `tests/conftest.py` lightweight.
- Avoid network access, cloud credentials, or country package imports in ordinary
  unit tests unless the test is explicitly a smoke/integration check.
- Prefer small synthetic fixtures for regression tests.
- When fixing a bug, add a regression test that fails without the fix and passes
  with it unless the change is documentation-only.

## Comparing calculated values with a base version

A change to how core calculates (simulations, holders, periods, parameters,
reforms, datasets) must show which calculated values it changes, if any. Run:

```bash
make compare-template-values
make compare-template-values BASE=<git ref> OUTPUT_DIR=<folder>
```

It installs the base version (by default, where the branch left
`origin/master`; run `git fetch origin master` first) and the working tree,
uncommitted changes included, into two temporary environments with `uv`. It
calculates a fixed set of variables on the country template in each and lists
every value that differs, exactly, to the last bit of a float. The script
exits with 0 when nothing differs, 1 when a value differs and 2 when it fails;
`make` reports both 1 and 2 as an error. The report it prints says either
"No calculated value differs." or "Entries that differ: N" followed by each
entry; an error message instead of a report means the command failed.
`OUTPUT_DIR` keeps both value files and the report; give a folder outside the
repository, because the command copies every file in the working tree that git
does not ignore. Each run builds two new environments and takes a few minutes.

The base is installed with the working tree's versions of every other package,
so that only core differs between the two sides. A base whose own requirements
exclude one of those versions (an older core that needs an older pytest or
numpy, for example) is installed with the versions its requirements resolve to
instead. The report then lists each package whose version differs, and a
difference in values can come from those packages as well as from core.

Put its result in the PR description. A change meant to keep values should
report no difference. A change meant to alter values lists the entries that
change and why, and adds a `changed` changelog fragment. The command is
`scripts/template_values.py` and is not part of the published package. It is
not a test, and CI does not run it, because changes that are meant to alter
values would fail it.
