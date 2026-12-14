#!/usr/bin/env bash

# Fails, naming each one, unless every policyengine-us test job finished.
# pr.yaml's PolicyEngineUSCompare job calls it.
#
# Environment: each test job's result, from the needs context.
#   REST, MICROSIMULATION, SPM, CONTRIB

set -euo pipefail

status=0
for job in "Rest Python:$REST" "Microsimulation:$MICROSIMULATION" "SPM:$SPM" "Contrib Python:$CONTRIB"; do
  if [ "${job##*:}" != success ]; then
    echo "::error::The ${job%:*} job did not finish: ${job##*:}."
    status=1
  fi
done
exit "$status"
