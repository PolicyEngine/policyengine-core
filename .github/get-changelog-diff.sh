#!/usr/bin/env bash

# Prints how CHANGELOG.md differs from the last release's. push.yaml's
# versioning job calls it before committing the new version; that job's
# checkout has every tag.

set -euo pipefail

last_tagged_commit=$(git describe --tags --abbrev=0 --first-parent)
git --no-pager diff "$last_tagged_commit" -- CHANGELOG.md
