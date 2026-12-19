#!/usr/bin/env bash
# Download the Python test reports of policyengine-us's latest successful
# release run into ./released, and write the run's ID, its commit and a
# one-line description of it to $GITHUB_OUTPUT. Only first attempts count: a
# failed run can lack a lost runner's reports, and a re-run keeps an earlier
# attempt's. The Core version comes from the run's SPM log, for the summary.
# Run by pr.yaml's PolicyEngineUSPlan job from the workspace root, with
# GH_TOKEN set.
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
