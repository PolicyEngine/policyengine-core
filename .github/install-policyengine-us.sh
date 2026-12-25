#!/usr/bin/env bash
# Install policyengine-us from its lock, then run its update_itemization.sh,
# which turns off default branching, as policyengine-us's CI does before its
# tests. Run by the policyengine-us-main composite action from the
# policyengine-us checkout.
set -euo pipefail

uv sync --frozen --extra dev
bash ./update_itemization.sh
