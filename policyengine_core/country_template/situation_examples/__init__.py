"""Example situations of the country template, read from JSON files in this folder.

``single`` and ``couple`` are read from ``single.json`` and ``couple.json``; the
folder's ``housing.json`` isn't read here.
"""

import json
import os

DIR_PATH = os.path.dirname(os.path.abspath(__file__))


def parse(file_name):
    """Load json example situations."""
    file_path = os.path.join(DIR_PATH, file_name)
    with open(file_path, encoding="utf8") as file:
        return json.loads(file.read())


single = parse("single.json")
couple = parse("couple.json")
