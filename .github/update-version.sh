#!/usr/bin/env bash
set -euo pipefail

# Prepare a release: raise the version in pyproject.toml by the types of the
# fragments in changelog.d/, record the new version in uv.lock, which
# `uv sync --locked` checks, and collect the fragments into CHANGELOG.md.
#
# Fragments are the files .github/check-changelog.sh accepts. A merge without
# fragments, such as a Dependabot pull request that changes only uv.lock,
# releases nothing: the script changes no file, and push.yaml then makes no
# version commit, so nothing is tagged or published.
#
# Environment:
#   GITHUB_OUTPUT  receives released: true when there is a release to commit

released() {
  if [[ -n "${GITHUB_OUTPUT:-}" ]]; then
    echo "released=$1" >> "${GITHUB_OUTPUT}"
  fi
}

shopt -s nullglob
fragments=(changelog.d/*.{breaking,added,changed,fixed,removed}.md)
if [[ ${#fragments[@]} -eq 0 ]]; then
  echo "No changelog fragment: this merge releases nothing."
  released false
  exit 0
fi
python .github/bump_version.py
version="$(python -c 'import tomllib; from pathlib import Path; print(tomllib.loads(Path("pyproject.toml").read_text())["project"]["version"])')"
uv lock
uv run --locked --extra dev towncrier build --yes --version "$version"
released true
