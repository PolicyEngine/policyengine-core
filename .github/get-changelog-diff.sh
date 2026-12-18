#!/usr/bin/env bash
# Print how CHANGELOG.md changed since the last release tag on master. Run by
# push.yaml's versioning job after the changelog is built.
set -euo pipefail

git remote add upstream https://github.com/policyengine/policyengine-core
git fetch --tags upstream
last_tagged_commit=$(git describe --tags --abbrev=0 --first-parent)
git --no-pager diff "$last_tagged_commit" -- CHANGELOG.md
