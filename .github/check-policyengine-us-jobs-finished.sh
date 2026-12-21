#!/usr/bin/env bash
# Fail when a policyengine-us test job did not succeed: one that failed set up,
# lost its runner or, for the contrib tests, stopped early ran less than the
# comparison can see. Run by pr.yaml's PolicyEngineUSCompare job, with each
# job's result in REST, MICROSIMULATION, SPM and CONTRIB.
set -euo pipefail

status=0
for job in "Rest Python:$REST" "Microsimulation:$MICROSIMULATION" "SPM:$SPM" "Contrib Python:$CONTRIB"; do
  if [ "${job##*:}" != success ]; then
    echo "::error::The ${job%:*} job did not finish: ${job##*:}."
    status=1
  fi
done
exit "$status"
