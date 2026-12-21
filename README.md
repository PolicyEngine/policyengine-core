# PolicyEngine Core

[![codecov](https://codecov.io/gh/PolicyEngine/policyengine-core/branch/master/graph/badge.svg?token=BLoCjCf5Qr)](https://codecov.io/gh/PolicyEngine/policyengine-core)
[![PyPI version](https://badge.fury.io/py/policyengine-core.svg)](https://badge.fury.io/py/policyengine-core)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

A fork of [OpenFisca-Core](https://github.com/OpenFisca/OpenFisca-Core) that powers PolicyEngine country models (`policyengine-uk`, `policyengine-us`, `policyengine-canada`, `policyengine-il`, `policyengine-ng`) and the downstream apps and APIs. Provides the simulation engine, parameter tree, variable system, and reform machinery that each country package builds on top of.

## Install

```bash
pip install policyengine-core
```

Supports Python 3.11–3.14.

## Usage

Most users reach this package transitively through a country model. Import directly if you're building a new country model, writing a reform, or extending the core:

```python
from policyengine_core.simulations import Simulation
from policyengine_core.reforms import Reform
```

See the [documentation](https://policyengine.github.io/policyengine-core/) for API reference and tutorials.

## Development

`make install` creates `.venv` from `uv.lock` (`uv sync --frozen --all-extras`)
and needs uv 0.13 or newer: `pyproject.toml` refuses older releases, and CI
installs the release `.github/uv-version.txt` names. It always uses the
project's `.venv` and ignores an activated virtual environment, which
`make install` installed into from 3.49.14. If an earlier `make install` put
core into your system Python or an activated environment, run it again and
use `uv run` from then on.

```bash
# Create .venv from uv.lock, with every extra, and turn on the pre-commit hook
make install

# Run the full test suite
make test

# Run a single test
uv run --frozen --all-extras pytest tests/core/test_file.py::test_name -v

# Apply Ruff's fixes, then run every quality check, as the pre-commit hook
# does (CI's Quality checks job runs make quality-check, the checks alone)
make quality

# Lint GitHub Actions workflows after editing .github/, from the repo root
# (CI enforces; install shellcheck so actionlint also checks run: scripts)
uvx --from actionlint-py==1.7.12.25 actionlint
```

**Always use `uv run --frozen --all-extras`** for Python commands, as the
Makefile does: it runs them in `.venv` with the versions `uv.lock` records,
while bare `python` / `pytest` / `pip` may pick up another environment.
A pull request that changes a requirement in `pyproject.toml` runs `uv lock`
and commits `uv.lock`, since `make quality` and the Quality checks job fail
otherwise.
Dependabot proposes newer locked versions every week, in a pull request that
changes only `uv.lock` and needs no changelog fragment.

`make install` turns on the git hooks in `.githooks`, which run `make quality` before each commit and each merge commit, and stop it on a failure. Stage everything the commit needs first: the hook stops a commit while the working tree holds unstaged changes or untracked files, since `make quality` would check those instead. See [make quality](docs/engineering/skills/rules-registry.md#make-quality).

Contributions: see [CONTRIBUTING.md](./CONTRIBUTING.md) for branching, PR conventions, and the towncrier `changelog.d/` workflow. Default branch is `master`.

## License

Distributed under the AGPL License. See [`LICENSE`](./LICENSE) for details.

## Acknowledgements

- Forked from [OpenFisca-Core](https://github.com/OpenFisca/OpenFisca-Core).
- README template adapted from Othneil Drew's [Best-README-Template](https://github.com/othneildrew/Best-README-Template).

## How to cite

If you use PolicyEngine Core in your research, please cite the PolicyEngine JOSS paper (DOI [10.21105/joss.11115](https://doi.org/10.21105/joss.11115)) or use GitHub's "Cite this repository" button (`CITATION.cff`).
