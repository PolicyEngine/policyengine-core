#!/usr/bin/env bash
# Download the test outcome logs of policyengine-uk's latest successful
# release run into ./released, and write the commit it tested and a one-line
# description of the run to $GITHUB_OUTPUT. Run by pr.yaml's
# PolicyEngineUKPlan job from the workspace root, with GH_TOKEN set.
#
# A release run (versioning.yaml on main) tests the version commit it makes,
# which its release-manifest artifact names; the run's own head commit is the
# one before. It keeps each Python test shard's outcome log for 7 days, as
# test-outcomes-1 to test-outcomes-23, and these jobs use shards 1 to 20:
# the last 3 hold the tests that need a licensed dataset. A run that released
# nothing keeps no outcome logs. Only first attempts count, since a re-run
# keeps an earlier attempt's artifacts. A run with any other set of outcome
# artifacts splits its tests into other shards than PolicyEngineUKPython's
# --shard K/23, so the script stops there. The Core version comes from
# policyengine-uk's uv.lock at the tested commit, for the summary.
set -euo pipefail

repo=PolicyEngine/policyengine-uk
shards=23
dataset_shards=3
last_shard=$((shards - dataset_shards))
expected=$(seq 1 "$shards" | sed 's/^/test-outcomes-/' | sort)

# Whether ./release and ./released hold the manifest and shards 1 to 20's logs.
has_every_log() {
  [ -f release/manifest.json ] || return 1
  local shard
  for shard in $(seq 1 "$last_shard"); do
    [ -f "released/test-outcomes-$shard/outcomes-$shard.jsonl" ] || return 1
  done
}

patterns=()
for shard in $(seq 1 "$last_shard"); do
  patterns+=(--pattern "test-outcomes-$shard")
done
runs=$(gh run list --repo "$repo" --workflow versioning.yaml --branch main \
  --status success --limit 40 --json databaseId,attempt,event \
  --jq '.[] | select(.attempt == 1 and .event != "pull_request") | .databaseId')
for run in $runs; do
  artifacts=$(gh api "repos/$repo/actions/runs/$run/artifacts?per_page=100" \
    --jq '.artifacts[] | select(.name | startswith("test-outcomes-")) | "\(.name) \(.expired)"')
  [ -n "$artifacts" ] || continue
  if [ "$(cut -d ' ' -f 1 <<< "$artifacts" | sort)" != "$expected" ]; then
    count=$(wc -l <<< "$artifacts" | tr -d ' ')
    echo "::error::policyengine-uk's release run $run kept $count test outcome artifacts, not test-outcomes-1 to test-outcomes-$shards: its tests are split differently now, so PolicyEngineUKPython's shards need to change with them."
    exit 1
  fi
  if grep -q ' true$' <<< "$artifacts"; then
    continue
  fi
  rm -rf release released
  sha=""
  if gh run download "$run" --repo "$repo" --dir release --name release-manifest &&
    gh run download "$run" --repo "$repo" --dir released "${patterns[@]}" &&
    has_every_log; then
    sha=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["sha"])' release/manifest.json) || sha=""
  fi
  if [[ "$sha" =~ ^[0-9a-f]{40}$ ]]; then
    lock=$(gh api "repos/$repo/contents/uv.lock?ref=$sha" -H "Accept: application/vnd.github.raw") || lock=""
    core=$(grep -A 1 '^name = "policyengine-core"$' <<< "$lock" | sed -n 's/^version = "\(.*\)"$/\1/p') || core=""
    {
      echo "sha=$sha"
      echo "baseline=policyengine-uk release run [$run](https://github.com/$repo/actions/runs/$run) at \`${sha:0:7}\`${core:+, with Core $core}"
    } >> "$GITHUB_OUTPUT"
    exit 0
  fi
  echo "::warning::Release run $run lacks a test outcome log or its manifest; trying an earlier one."
done
echo "::error::No successful policyengine-uk release run from the last 7 days has the test outcomes of shards 1 to $last_shard."
exit 1
