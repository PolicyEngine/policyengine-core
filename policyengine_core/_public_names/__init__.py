"""The snapshot of core's public names.

``public_names.json``, beside this file, lists the names of core's public
modules and the public members of the classes among them. ``make public-names``
writes it from the code (``scripts/public_names.py``), and
``tests/core/test_public_names.py`` fails when the two differ (rule
core.quality.public-names-snapshot). It ships in the wheel, so core's own
tools can read the installed version's names with ``read_public_names()``.
"""

from __future__ import annotations

import json
from pathlib import Path

# The modules whose names are public: the package itself, for applications,
# country_api, for country packages, and model_api, for formula authors. Each
# lists its names in __all__.
PUBLIC_MODULES = (
    "policyengine_core",
    "policyengine_core.country_api",
    "policyengine_core.model_api",
)
PUBLIC_NAMES_FILE = Path(__file__).resolve().parent / "public_names.json"


def read_public_names() -> dict:
    """Return the snapshot: ``modules`` and ``classes``, each a name to its names."""
    return json.loads(PUBLIC_NAMES_FILE.read_text(encoding="utf-8"))
