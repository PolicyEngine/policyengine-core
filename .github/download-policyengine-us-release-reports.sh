#!/usr/bin/env bash

# Downloads the JUnit reports of policyengine-us's latest successful release
# run into ./released. pr.yaml's PolicyEngineUSPlan job calls it.
#
# It reads successful first attempts only: a failed run can lack a lost
# runner's reports, and a re-run keeps an earlier attempt's. Of the newest
# three, it takes the first that has every Python test report.
#
# Environment:
#   GH_TOKEN       a token that can read policyengine-us's workflow runs
#   GITHUB_OUTPUT  gets `run` (the release run's ID), `sha` (its commit) and
#                  `baseline` (its description for the summary, with the Core
#                  version from the run's SPM log when the log names it)

set -euo pipefail

repo=PolicyEngine/policyengine-us
runs=$(gh run list --repo "$repo" --workflow push.yaml --branch main \
  --status success --limit 40 --json databaseId,displayTitle,attempt,headSha \
  --jq '[.[] | select(.displayTitle == "Update PolicyEngine US" and .attempt == 1)][:3][] | "\(.databaseId) \(.headSha)"')
while read -r run sha; do
  [ -n "$run" ] || continue
  rm -rf released
  if gh run download "$run" --repo "$repo" --dir released \
      --pattern 'rest-python-test-timings-*' \
      --pattern simulation-test-timings \
      --pattern spm-test-timings &&
    compgen -G 'released/rest-python-test-timings-*/rest-python-*.xml' > /dev/null &&
    [ -f released/simulation-test-timings/simulation-microsimulation.xml ] &&
    [ -f released/spm-test-timings/simulation-spm.xml ]; then
    job=$(gh api "repos/$repo/actions/runs/$run/jobs?per_page=100" --jq '.jobs[] | select(.name == "Full Suite - SPM") | .id') || job=""
    gh api "repos/$repo/actions/jobs/$job/logs" > spm.log || true
    core=$(grep -m 1 -oE 'policyengine-core==[0-9][0-9a-z.]*' spm.log | cut -d= -f3) || core=""
    {
      echo "run=$run"
      echo "sha=$sha"
      echo "baseline=policyengine-us release run [$run](https://github.com/$repo/actions/runs/$run) at \`${sha:0:7}\`${core:+, with Core $core}"
    } >> "$GITHUB_OUTPUT"
    exit 0
  fi
  echo "::warning::Release run $run lacks a Python test report; trying an earlier one."
done <<< "$runs"
echo "::error::No recent successful policyengine-us release run has every Python test report."
exit 1
