#!/usr/bin/env bash
# Run one shard of policyengine-us's Rest Python tests with its own shard
# runner, writing the JUnit reports to ../candidate. Run by pr.yaml's
# PolicyEngineUSRest job from the policyengine-us checkout; the runner reads
# REST_PYTHON_PROCESSES and pytest reads PYTEST_ADDOPTS from the step's
# environment. `--frozen --no-sync` keeps policyengine-us's lock unread and
# this Core in place of the locked one.
set -euo pipefail

mkdir -p ../candidate
uv run --frozen --no-sync python policyengine_us/tests/rest_python_shards.py run --report-dir ../candidate
