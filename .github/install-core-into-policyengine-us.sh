#!/usr/bin/env bash
# Replace the Core that policyengine-us's lock installed with the Core checkout
# in ../core, even at the same version number; check that the installed Core
# came from the checkout, and that the dependency set still resolves. Run by
# the policyengine-us-main composite action from the policyengine-us checkout.
set -euo pipefail

uv pip install --python .venv/bin/python --reinstall-package policyengine-core ../core
uv run --frozen --no-sync python -c "import json; from importlib.metadata import distribution; url = json.loads(distribution('policyengine-core').read_text('direct_url.json'))['url']; print(url); assert url.startswith('file://'), url"
uv pip check --python .venv/bin/python
