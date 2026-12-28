#!/usr/bin/env bash
# Run shard SHARD of policyengine-uk's Python tests (1 to 20 of 23) with the
# command its test-suite.yaml runs them with, writing policyengine-uk's
# outcome log to ../candidate/outcomes-$SHARD.jsonl. Run by pr.yaml's
# PolicyEngineUKPython job from the policyengine-uk checkout, with SHARD and
# PYTHONPATH (where pytest finds policyengine-uk's outcome log plugin and
# core's no_hypothesis_shrinking plugin) set in the step's environment.
#
# core's plugin stops Hypothesis shrinking a failing property test: when a
# Core breaks many of them, the shrinking in four workers at once can run the
# runner out of memory. A test that fails still fails
# (.github/no_hypothesis_shrinking.py).
#
# --continue-on-collection-errors keeps a module that this Core stops
# importing from stopping the shard's other tests. The one test left out
# passes only with the Core versions policyengine-uk has qualified, and
# compare leaves it out of the release run's results too (UK.left_out in
# country_packages.py). `--frozen --no-sync` keeps policyengine-uk's lock
# unread and this Core in place of the locked one.
set -euo pipefail

: "${SHARD:?Set SHARD to the shard number, 1 to 20}"
uv run --frozen --no-sync pytest policyengine_uk/tests -c pyproject.toml \
  -p no:cacheprovider -p no_hypothesis_shrinking \
  -p pytest_outcome_log "--outcome-log=../candidate/outcomes-$SHARD.jsonl" \
  -o xfail_strict=true --maxfail=0 -n 4 --dist worksteal --shard "$SHARD/23" \
  --dataset-shards 3 \
  --continue-on-collection-errors \
  --deselect policyengine_uk/tests/code_health/test_core_version_gate.py::test_the_installed_core_is_qualified
