#!/usr/bin/env bash
# Run policyengine-uk's YAML policy tests with its own command. Run by
# pr.yaml's PolicyEngineUKYAML job from the policyengine-uk checkout, with
# PYTHONPATH and PYTEST_ADDOPTS set in the step's environment: pytest, which
# Core's test command runs, loads core's yaml_case_node_ids plugin and
# policyengine-uk's outcome log plugin from them.
#
# pytest exits 1 when a test fails, which compare sorts out. Any other failing
# status means the tests stopped before they all ran, and the release run kept
# no record of its YAML tests from which compare could find the rest missing,
# so the script fails then. When the command exits 1 before pytest starts, as
# when it can't load policyengine-uk, it writes no outcome log, and compare
# fails for want of one. `--frozen --no-sync` keeps policyengine-uk's lock
# unread and this Core in place of the locked one.
set -euo pipefail

exit_code=0
uv run --frozen --no-sync policyengine-core test policyengine_uk/tests/policy -c policyengine_uk || exit_code=$?
if [ "$exit_code" -gt 1 ]; then
  echo "::error::The YAML policy tests stopped before they all ran: policyengine-core test exited $exit_code."
  exit "$exit_code"
fi
