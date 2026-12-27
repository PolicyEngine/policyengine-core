"""Import a package's modules, and report each connection an import tries to open.

Run as a program, in a process of its own, with the package's name, by
tests/core/test_imports_open_no_connection.py. It refuses each call that looks up
a host or sends to one, imports every module of the package, and prints JSON: the
modules imported, and each refused call with the module that was being imported.
A call counts even if the code that made it hides the error.
"""

from __future__ import annotations

import importlib
import json
import pkgutil
import sys
from typing import Any

# The events Python reports before a socket does each of these, whichever
# function calls it, with the position of the host or the address in the event's
# arguments (https://docs.python.org/3/library/audit_events.html).
ADDRESS_POSITIONS = {
    "socket.connect": 1,
    "socket.getaddrinfo": 0,
    "socket.gethostbyaddr": 0,
    "socket.gethostbyname": 0,
    "socket.getnameinfo": 0,
    "socket.sendmsg": 1,
    "socket.sendto": 1,
}


class RefusedConnectionError(OSError):
    """A connection or a host lookup that an import tried to make."""


def import_modules(package_name: str) -> dict[str, list]:
    """Import ``package_name``'s modules and return what the module docstring says."""
    imported: list[str] = []
    refused: list[str] = []

    def refuse(event: str, arguments: tuple) -> None:
        if event in ADDRESS_POSITIONS:
            address = arguments[ADDRESS_POSITIONS[event]]
            refused.append(f"{imported[-1]}: {event} {address!r}")
            raise RefusedConnectionError(event)

    sys.addaudithook(refuse)

    def import_module(name: str) -> Any:
        imported.append(name)
        refused_before = len(refused)
        try:
            return importlib.import_module(name)
        except Exception:
            # A library may raise an error of its own for a refused call.
            if len(refused) == refused_before:
                raise
            return None

    waiting = [import_module(package_name)]
    while waiting:
        parent = waiting.pop()
        folders = getattr(parent, "__path__", [])
        prefix = f"{getattr(parent, '__name__', '')}."
        waiting.extend(
            import_module(found.name) for found in pkgutil.iter_modules(folders, prefix)
        )
    return {"imported": imported, "refused": refused}


if __name__ == "__main__":
    print(json.dumps(import_modules(sys.argv[1])))
