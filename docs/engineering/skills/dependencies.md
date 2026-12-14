# Dependencies and locking

Read this before changing a dependency, the uv release, an install or test
command in CI or the `Makefile`, or how a release updates `uv.lock`.

`pyproject.toml` says which versions of each package core accepts. `uv.lock`
records the exact version of every package that core and its `dev` extra need,
directly or through another package. Users of the published package don't get
those versions: pip and uv resolve core's requirements from `pyproject.toml`
again.

## One uv release

`.github/uv-version.txt` holds the one uv release CI installs, as the line
`uv==X.Y.Z`. Every `astral-sh/setup-uv` step reads it with
`version-file: .github/uv-version.txt` (rule
`core.dependencies.uv-version-pinned`). The composite action in
`.github/actions/policyengine-us-main` also sets `working-directory: core`,
because the jobs that use it check core out into `core/`.

`[tool.uv] required-version` in `pyproject.toml` is a lower bound: an older uv
stops with "Required uv version ... does not match the running version". Upgrade
it, or put `uvx --from uv==X.Y.Z` before the `uv` command to run the release CI
uses. The bound isn't the exact release because Dependabot relocks with its own
uv release.

To move to a newer release, change the line in `.github/uv-version.txt`, run
`uv lock` with that release, for example with
`uvx --from uv==X.Y.Z uv lock`, and commit both files.

## Installing and testing from uv.lock

```bash
make install                                    # uv sync --locked --extra dev
make test                                       # runs in that environment
uv run --locked --extra dev pytest tests/core/test_file.py::test_name -v
```

`make install` creates or updates `.venv` with the locked versions and an
editable install of core. It doesn't touch the Python environment you have
active. Every other `Makefile` target that runs a Python tool runs it through
`uv run --locked --extra dev`, which updates `.venv` first; only
`make changelog`, the release script, runs some steps outside it. `--locked`
makes uv stop with an error, instead of changing `uv.lock`, when the lock
doesn't match `pyproject.toml`.

The `locked-installs` check (`scripts/rules/locked_installs.py`) fails CI on an
install or a test command that uses no lock and isn't a registered exception
(rules `core.dependencies.install-from-lock` and
`core.dependencies.test-from-lock`).

uv uses the Python that `.python-version` names. pr.yaml's Test job sets
`UV_PYTHON` to its matrix's Python, so that each of its jobs tests the version in
its name.

## Changing dependencies

Edit `pyproject.toml`, run `uv lock` and commit `uv.lock` in the same pull
request. pr.yaml's Lint job runs `uv lock --check`, which fails when the two
don't match (rule `core.dependencies.lock-committed`). `uv lock` keeps the
locked version of every package that still meets the requirements. To move one
package to its newest allowed version, run `uv lock --upgrade-package <name>`.

## Weekly lock updates

Dependabot (`.github/dependabot.yml`) opens one pull request a week that moves
the locked packages to the newest versions that `pyproject.toml` and the other
packages allow (rule `core.dependencies.dependabot-relock`). It changes only
`uv.lock`. Most locked packages are there only because another package needs
them. By default Dependabot updates only the packages `pyproject.toml` names;
`allow` with `dependency-type: "all"` adds the others, so CI tests versions close
to the ones a new install of core gets. To do the same by hand, run
`uv lock --upgrade`.

CI treats Dependabot's pull requests differently from others in two ways:

- One that changes only `uv.lock` needs no changelog fragment
  (`.github/check-changelog.sh`), because it changes no requirement of the
  published package.
- They skip the policyengine-us jobs, because those run in policyengine-us's own
  locked environment, which core's `uv.lock` doesn't affect. The jobs stay
  skipped when someone pushes other commits to Dependabot's branch, so change
  core's code in a pull request of your own.

**Any of these updates can fail the Pyright check.** The check compares core's
type errors with a list, and a package's new version can add errors, change the
text of listed ones or make them go away. Each of the three fails the check. In
December 2026, updates to numpy, pandas, `microdf-python` and `hypothesis` did.
`uv.lock` alone can't fix that, so make the update in a pull request of your own,
with a changelog fragment: relock, fix the added errors, and change the list as
[Baselines](type-checking.md#baselines) says. Rewriting the list, as opposed to
removing entries, is a decision for a person. Don't merge Dependabot's pull
request while the check fails: every later pull request would fail it too.

## Releases relock

`uv.lock` records core's own version, so raising the version makes the lock out
of date. `.github/update-version.sh`, which push.yaml's versioning job runs
after each merge, raises the version, relocks and then builds the changelog, and
the job commits the three changes together.

A merge without a changelog fragment releases nothing: the script changes no
file and the job makes no commit, so no tag is made and nothing is published
(rule `core.distributions.lock-only-merges-release-nothing`).

## Exceptions

`rules/registry.toml` lists each install or test command that the
`locked-installs` check would otherwise refuse, with its reason, under the rule
it is an exception to:

- **Tools at an exact version:** Ruff (`uvx ruff@<release>` in the Lint jobs,
  `uv tool install` in the `rules` job) and shellcheck. Those jobs don't install
  core. The Ruff release is written in `pyproject.toml` and in each of those
  commands.
- **The rules tool and the Ruff baseline check:** they use only the standard
  library and Ruff, so the `rules` and `pyright` jobs run them with
  `uv run --no-project`.
- **The country smoke job:** it installs this core with the country package
  releases that `.github/requirements/legacy-country-smoke.txt` pins, resolved
  together as a user installing them gets them.
- **The policyengine-us jobs:** they install policyengine-us from its own
  `uv.lock`, then replace its locked core with this checkout. Syncing again would
  put the locked core back, so their later commands use `uv run --no-sync`.

The check doesn't see every install outside core's lock. These aren't listed:

- **Build backends:** `uv.lock` doesn't record them. `make install`, `make build`
  and any `uv run` that builds core use the newest hatchling, and MarkupSafe
  2.0.1, which is built from source, uses its own build requirements.
- **Pyright:** the rules tool runs the exact release that
  `scripts/rules/pyright.py` names, with `uv tool run`.
- **`uv sync --frozen` in the policyengine-us jobs:** it uses policyengine-us's
  lock. The check doesn't look at whose lock a command uses.
- **The policyengine-us contrib tests:** `.github/country_main_tests.py` runs them
  with `uv run --no-sync`, like those jobs' other commands, but builds the
  command in a way the check doesn't read.
- **`make compare-template-values` and `make benchmark-country-packages`:** they
  install the versions they compare into environments of their own.

Adding an exception relaxes a rule, which is a decision for a person: see
[Baselines](rules-registry.md#baselines).
