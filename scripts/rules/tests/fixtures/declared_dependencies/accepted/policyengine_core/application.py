"""Proof fixture for core.dependencies.declared-and-used (the accepted case).

pyproject.toml beside this package declares requests and urllib3, the two
distributions this module imports.
"""

import requests
import urllib3

IMPORTED_MODULES = (requests, urllib3)
