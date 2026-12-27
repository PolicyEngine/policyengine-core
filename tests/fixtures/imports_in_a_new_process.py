"""Import a package's modules, and report each connection an import tries to open.

Run as a program, in a process of its own, with the package's name, by
tests/core/test_imports_open_no_connection.py. It replaces the functions that
look up a host or connect to one, imports every module of the package, and
prints JSON: the modules imported, and each refused call with the module whose
import made it. A call counts even if the code that made it hides the error.
"""

from __future__ import annotations

import importlib
import json
import pkgutil
import socket
import sys
from typing import TYPE_CHECKING, Any, NoReturn

if TYPE_CHECKING:
    from collections.abc import Callable


class RefusedConnectionError(OSError):
    """A connection or a host lookup that an import tried to make."""


def import_modules(package_name: str) -> dict[str, list]:
    """Import ``package_name``'s modules and return what the module docstring says."""
    imported: list[str] = []
    refused: list[str] = []

    def refuse(function: str, address_position: int) -> Callable[..., NoReturn]:
        def refused_function(*arguments: Any, **_keywords: Any) -> NoReturn:
            address = arguments[address_position]
            refused.append(f"{imported[-1]} calls {function} for {address!r}")
            raise RefusedConnectionError(function)

        return refused_function

    socket.socket.connect = refuse("socket.connect", 1)
    socket.socket.connect_ex = refuse("socket.connect_ex", 1)
    socket.getaddrinfo = refuse("socket.getaddrinfo", 0)

    def import_module(name: str) -> Any:
        imported.append(name)
        try:
            return importlib.import_module(name)
        except RefusedConnectionError:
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
