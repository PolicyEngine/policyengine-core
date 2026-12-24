"""Example situations of the country template, read from JSON files in this folder.

``single`` and ``couple`` are read from ``single.json`` and ``couple.json``; the
folder's ``housing.json`` isn't read here.
"""

import json
import os
from pathlib import Path

DIR_PATH = str(Path(os.path.abspath(__file__)).parent)  # noqa: PTH100  # abspath keeps links, which Path.resolve() follows, and drops '..', which Path.absolute() keeps


def parse(file_name: str) -> dict:
    """Load json example situations."""
    file_path = Path(DIR_PATH) / file_name
    with file_path.open(encoding="utf8") as file:
        return json.loads(file.read())


single = parse("single.json")
couple = parse("couple.json")
