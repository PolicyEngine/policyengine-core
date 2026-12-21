#!/usr/bin/env bash
# Release core when changelog.d holds fragments: bump the version in
# pyproject.toml from the fragment types (.github/bump_version.py), collect
# the fragments into CHANGELOG.md, and record the new version in uv.lock, so
# the version commit carries a current lock.
#
# A merge without fragments, such as a Dependabot pull request that changes
# only uv.lock, releases nothing: the script changes no file, so push.yaml's
# versioning job commits nothing, and the release jobs, which run only on the
# version commit, never start.
set -euo pipefail

uv run --frozen --all-extras python .github/bump_version.py
if git diff --quiet -- pyproject.toml; then
  echo "No changelog fragments: this merge releases nothing."
  exit 0
fi
version="$(grep -m 1 -E '^version = "' pyproject.toml | cut -d '"' -f 2)"
uv run --frozen --all-extras towncrier build --yes --version "${version}"
uv lock
