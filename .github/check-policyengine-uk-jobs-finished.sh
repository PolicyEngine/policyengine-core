#!/usr/bin/env bash
# Fail when a policyengine-uk test job did not succeed: one that failed set up
# or lost a runner ran less than the comparison can see. A failing test does
# not fail its job: the Python test step continues on error, and the YAML
# script fails only when the YAML tests stop before they all ran. Run by pr.yaml's
# PolicyEngineUKCompare job, with each job's result in PYTHON_TESTS and
# YAML_TESTS.
set -euo pipefail

exit_code=0
for job in "Python:$PYTHON_TESTS" "YAML:$YAML_TESTS"; do
  if [ "${job##*:}" != success ]; then
    echo "::error::The policyengine-uk ${job%:*} job did not finish: ${job##*:}."
    exit_code=1
  fi
done
exit "$exit_code"
