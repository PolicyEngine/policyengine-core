# CI Workflows

Read this before adding or changing a step of a GitHub Actions workflow or of a
composite action, or a script under `.github/`.

## One line of code per `run:` step

A workflow's `run:` step holds one command: one line of code, with no chained
commands (rule `core.ci.multiline-run-is-script`). Two commands that don't need
each other's shell state can be two steps. Anything more goes in a shell script
under `.github/`, called from a one-line step:

```yaml
- name: Publish a git tag
  run: bash .github/publish-git-tag.sh
```

Shell written inside YAML can't be tested or run locally; a script can.

Every line that is neither empty nor a comment counts, including each line of a
folded (`>`) block and each line continued with a backslash. Chaining commands
on one line with `&&`, `||` or `;` counts as more than one command. Operators
inside quotes or `${{ }}` expressions don't count, and a single pipeline
(`a | b`) is one command.

Start the command beside `run:` and keep it on that row. In a workflow, the
check doesn't read the rest of a value that continues on the next row without
`|` or `>`.

## Writing a workflow script

- Put a shell script directly in `.github/`, not in a folder below it: the
  `ci-scripts` check reads only those.
- Start with `#!/usr/bin/env bash` and `set -euo pipefail`.
- Say in a comment which job calls the script and which environment variables
  it reads.
- Take inputs from arguments or environment variables. A `${{ }}` expression
  works only in the workflow, so pass its value in the step's `env:`.
- The script must pass `shellcheck` with no finding of any level (rule
  `core.ci.shell-scripts-pass-shellcheck`).
- The policyengine-us jobs check core out into `core/`, so their steps call
  `core/.github/<script>`, or `../core/.github/<script>` from
  `policyengine-us/`.

## Testing a workflow script

Every shell script in `.github/` that a workflow calls must be named in a test file under `tests/`
(rule `core.ci.workflow-scripts-tested`). The check only looks for the name, so
make the test run the script: start it with `subprocess`, put stand-ins for the
commands it calls (`gh`, `git`) first on `PATH`, and check what they were called
with and what the script wrote. Cover a success and at least one failure. Skip
the test on Windows and where `bash` is missing.

Examples: `tests/core/test_policyengine_us_job_scripts.py`, and
`tests/core/test_release_tagging.py`, which uses real Git repositories.

## Composite actions and Python scripts

The `ci-scripts` check reads only workflow files and shell scripts, so
`tests/core/test_workflow_scripts.py` checks two more things. Each `run:` step
of a composite action under `.github/actions/` holds one command, by the same
definition (rule `core.ci.action-run-is-one-command`). Each Python script under
`.github/` is named in a test file (rule
`core.ci.python-workflow-scripts-tested`).

Neither check asks for a test of a shell script that only a composite action
calls, so add one yourself.

## Enforcement

The `ci-scripts` quality guard checks the three rules on workflows and shell
scripts in the "Rules registry" job. Run it alone with:

```bash
uv run --no-project python -m scripts.rules ci-scripts
```

It skips shellcheck, with a note, when `shellcheck` isn't installed; CI installs
the version the rule names. The lists of tolerated findings in
`rules/baselines/ci-*.txt` are empty and may not grow, so fix a new finding
instead of listing it.
