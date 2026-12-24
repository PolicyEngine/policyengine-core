#!/usr/bin/env bash
# Upgrade the runner's certificate authorities, as policyengine-us's
# setup-system-ca action does before its tests. Run by the policyengine-us-main
# composite action from the workspace root.
set -euo pipefail

sudo apt-get update
sudo apt-get install --only-upgrade --yes ca-certificates
