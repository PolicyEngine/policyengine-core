#!/usr/bin/env bash
# Fetch each commit that policyengine-us's Python test workflow fetches before
# its tests, since some tests compare with a reference commit. Run by pr.yaml's
# PolicyEngineUSMicrosimulation job from the policyengine-us checkout. A
# workflow that fetches no commit, or is missing, leaves nothing to fetch.
set -euo pipefail

shas=$(grep -oE 'git fetch --no-tags --depth=1 origin [0-9a-f]{40}' .github/workflows/python-tests.yaml | awk '{print $NF}' | sort -u) || shas=""
for sha in $shas; do
  git fetch --no-tags --depth=1 origin "$sha"
done
