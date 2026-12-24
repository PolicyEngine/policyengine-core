#!/usr/bin/env bash
# Replace the Core that policyengine-us's lock installed with the Core checkout
# in ../core, even at the same version number; check that the installed Core
# came from the checkout, and that the dependency set still resolves. Run by
# the policyengine-us-main composite action from the policyengine-us checkout.
#
# policyengine-us can hold Core below the version under test: --no-config skips
# its [tool.uv] settings, and check-install allows the upper limit in its
# dependencies. uv run --frozen neither checks nor updates policyengine-us's
# uv.lock, and --no-sync keeps this Core in place.
set -euo pipefail

uv pip install --no-config --python .venv/bin/python --reinstall-package policyengine-core ../core
uv run --frozen --no-sync python -c "import json; from importlib.metadata import distribution; url = json.loads(distribution('policyengine-core').read_text('direct_url.json'))['url']; print(url); assert url.startswith('file://'), url"
python ../core/.github/country_main_tests.py check-install --package us
