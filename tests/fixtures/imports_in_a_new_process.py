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
import socket
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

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
# Given a host's name, these look it up before Python reports their event, and
# report nothing if that fails.
EVENTS_AFTER_A_LOOKUP = {
    "connect": "socket.connect",
    "connect_ex": "socket.connect",
    "sendmsg": "socket.sendmsg",
    "sendto": "socket.sendto",
}


class RefusedConnectionError(OSError):
    """A connection or a host lookup that an import tried to make."""


def refuse_connections(report: Callable[[str], None]) -> None:
    """Refuse, and ``report``, each call that looks up a host or sends to one."""

    def refuse(event: str, arguments: tuple) -> None:
        if event in ADDRESS_POSITIONS:
            report(f"{event} {arguments[ADDRESS_POSITIONS[event]]!r}")
            raise RefusedConnectionError(event)

    def refusing(event: str) -> Callable[..., None]:
        def refusing_method(connection: socket.socket, *arguments: Any) -> None:
            refuse(event, (connection, arguments[-1]))

        return refusing_method

    sys.addaudithook(refuse)
    for method, event in EVENTS_AFTER_A_LOOKUP.items():
        # Windows has no sendmsg.
        if hasattr(socket.socket, method):
            setattr(socket.socket, method, refusing(event))


def import_modules(package_name: str) -> dict[str, list]:
    """Import ``package_name``'s modules and return what the module docstring says."""
    imported: list[str] = []
    refused: list[str] = []
    refuse_connections(lambda attempt: refused.append(f"{imported[-1]}: {attempt}"))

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
