import os
from collections.abc import Iterable
from typing import Any


class SituationParsingError(Exception):
    """Exception raised when a simulation's input situation cannot be parsed"""

    def __init__(
        self, path: Iterable[object], message: object, code: int | None = None
    ) -> None:
        message = str(message).strip(os.linesep).replace(os.linesep, " ")
        # Every step of the path is a name, even if it looks like a list
        # position, as a year ("2025") or a person's ID ("1") can.
        *parents, last = [str(item) for item in path] or [""]
        error: dict[str, Any] = {last: message}
        for name in reversed(parents):
            error = {name: error}
        self.error = error
        self.code = code
        Exception.__init__(self, str(self.error))

    def __str__(self) -> str:
        return str(self.error)
