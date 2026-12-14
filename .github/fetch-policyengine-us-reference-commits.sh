#!/usr/bin/env bash

# Fetches, once each, the commits that policyengine-us's python-tests.yaml
# fetches before its Microsimulation tests, which compare with them. pr.yaml's
# PolicyEngineUSMicrosimulation job calls it from the policyengine-us checkout.

set -euo pipefail

shas=$(grep -oE 'git fetch --no-tags --depth=1 origin [0-9a-f]{40}' .github/workflows/python-tests.yaml | awk '{print $NF}' | sort -u) || shas=""
for sha in $shas; do
  git fetch --no-tags --depth=1 origin "$sha"
done
