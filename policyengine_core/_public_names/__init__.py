"""The snapshot of core's public names, and the record of the ones that are deprecated.

``public_names.json``, beside this file, lists the names of core's public
modules, the public members of the classes among them, the members marked
``@internal``, which are for core's own use, and which of the deprecated
names recorded below are still public. ``make public-names``
writes it from the code (``scripts/public_names.py``), and
``tests/core/test_public_names.py`` fails when the two differ (rule
core.quality.public-names-snapshot). It ships in the wheel, so core's own
tools can read the installed version's names with ``read_public_names()``.

``deprecated_names.toml``, also beside this file and in the wheel, records
each deprecated name with its first warning release and its replacement.
``deprecated_names`` reads it, ``deprecation`` holds the warning helper, and
``docs/engineering/skills/deprecations.md`` says how to add an entry.

``internal`` holds the marker ``@internal``, and
``docs/engineering/skills/public-names.md`` says when to use it.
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
    """Return the snapshot.

    ``modules`` and ``classes`` map each module or class to its names,
    ``core_internal`` maps a class to its members marked ``@internal``, and
    ``deprecated`` lists the recorded deprecated names that are still public.
    """
    return json.loads(PUBLIC_NAMES_FILE.read_text(encoding="utf-8"))
