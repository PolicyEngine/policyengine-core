#!/usr/bin/env bash
set -euo pipefail

# Refuse a pull request that leaves changelog.d/ without a changelog fragment.
# Only files directly in changelog.d/ and named <slug>.<type>.md count: the
# release puts no others in the changelog.
#
# A pull request that Dependabot opened and that changes only uv.lock needs
# none: it changes no requirement of the published package, and
# .github/update-version.sh releases nothing for a merge without fragments.
#
# Environment:
#   PR_AUTHOR  the login of the pull request's author
#   BASE_REF   the branch it merges into, fetched as origin/<BASE_REF>

if [[ "${PR_AUTHOR:-}" == "dependabot[bot]" ]]; then
  : "${BASE_REF:?BASE_REF is required}"
  changed="$(git diff --name-only "origin/${BASE_REF}...HEAD")"
  if [[ "${changed}" == "uv.lock" ]]; then
    echo "Dependabot's pull request changes only uv.lock, which releases nothing; it needs no fragment."
    exit 0
  fi
fi

shopt -s nullglob
fragments=(changelog.d/*.{breaking,added,changed,fixed,removed}.md)
if [[ ${#fragments[@]} -eq 0 ]]; then
  echo "::error::No changelog fragment found in changelog.d/"
  echo "Add one with: echo 'Description.' > changelog.d/<slug>.<type>.md"
  echo "Types: added, changed, fixed, removed, breaking"
  exit 1
fi
