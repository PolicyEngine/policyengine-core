# Dependencies and locking

Read this before changing a dependency in `pyproject.toml`, importing a new
package in `policyengine_core`, or when the `declared-dependencies` check fails.

## We declare what we import

`core.dependencies.declared-and-used`: `pyproject.toml` declares the packages
`policyengine_core` imports, and none that it doesn't import. The
`declared-dependencies` check (`scripts/rules/declared_dependencies.py`) runs
[deptry](https://deptry.com/) on `policyengine_core` in the `uv.lock`
environment and fails on:

- **DEP001**: an import whose top-level module no declared package provides.
  deptry checks only the top-level name, so `import google.auth` passes while
  any declared package provides `google`;
- **DEP002**: a declared runtime dependency that `policyengine_core` never
  imports;
- **DEP003**: an import of a module installed only because another package
  depends on it. Declare it, so a change to the other package can't remove it.
  deptry reports this only when no declared package provides the same top-level
  name;
- **DEP004**: an import of a package declared only as a development dependency,
  in the `dev` extra;
- **DEP005**: a standard-library module declared as a dependency.

Each error message says how to fix the finding. After changing a dependency, run
`uv lock` and commit `uv.lock` in the same pull request.

## Running the check

```bash
GITHUB_BASE_REF=master uv run --isolated --no-project python scripts/run_quality_guards.py
```

That runs every quality guard, as the `rules` job of `.github/workflows/pr.yaml`
does. This one runs deptry on Python 3.13, the job's Python, unless `UV_PYTHON`
says otherwise. uv first syncs `.venv` to `uv.lock` with every extra, so a
`.venv` on another Python is rebuilt.

## Optional extras

`[project.optional-dependencies]` may hold only these groups:

- `dev`: tools for developing core. `policyengine_core` may not import them;
- `gcs`: google-cloud-storage and google-auth, which
  `policyengine_core/tools/google_cloud.py` imports when a dataset URL starts
  with `gs://`. Users who need them install `policyengine-core[gcs]`.

The country packages and policyengine.py install core without extras. deptry
can't tell whether an import is inside a `try` that handles the missing package,
so a package that only an extra declares passes wherever it is imported. Import
it only where its feature is used, and raise an error that says what to install.

To add an extra for another optional feature, add its name to `OPTIONAL_EXTRAS`
in `scripts/rules/declared_dependencies.py`, and to the test that lists them,
`test_the_optional_extras_pass`.

## A package core loads by name

A declared package that core loads by name, not by import, is a
`[[rule.exception]]` on the rule, with `category = "not-imported-package"`,
`match` set to the package's name as `pyproject.toml` writes it (without extras
or version), and `path` set to the file that loads it. Core has none today. An
exception covers only that package's DEP002 finding. Its `path` must be one
file's exact path from the repository root, not a glob, and a file core runs
from: a shell script, a Dockerfile or a module in `policyengine_core`. The
exception fails once no line in the file other than a whole-line comment names
the package, or once deptry stops reporting it. Never use one to tolerate an
unused dependency.

## What else the check refuses

It also fails on each of these, which would hide findings from deptry:

- `[tool.deptry]` in `pyproject.toml` holding anything but
  `known_first_party = ["policyengine_core"]` and
  `optional_dependencies_dev_groups = ["dev"]`;
- an extra other than those [above](#optional-extras), which deptry would count
  as runtime dependencies;
- an environment marker on an entry of `[project].dependencies` or of the `gcs`
  extra. deptry ignores markers, so the package could be missing on one of the
  Python versions or platforms core supports;
- an inline `# deptry: ignore` comment in `policyengine_core`;
- a tracked file in `policyengine_core` that deptry didn't scan, because a
  `.gitignore`, `.git/info/exclude`, the global git excludes file, or an
  `.ignore` file in its directory or a parent directory lists it. The check
  compares the files deptry's verbose log says it scanned with `git ls-files`;
- a file in `policyengine_core` that deptry couldn't parse, which it skips with
  a warning.

## What the check can't see

Look for these in review:

- **Packages that share a top-level name.** google-auth, google-cloud-storage
  and other Google packages all provide `google`. While one of them is declared,
  deptry accepts an import of any of them, and counts any import of `google` as
  a use of each one that is declared. Declare each one core imports, and no
  other;
- **Imports in an `if TYPE_CHECKING:` statement.** deptry skips the whole
  statement, including an `else` branch, which does run;
- **Modules imported by name**: deptry reads
  `importlib.import_module("package")` only when the call is a statement of its
  own, not when its result is assigned or the name is a variable;
- **A module of core named after a third-party package.** deptry treats every
  module and directory directly in `policyengine_core/` (`data`, `tools`,
  `charts`, ...) as core's own, so a new `policyengine_core/requests.py` would
  make `import requests` look local.
