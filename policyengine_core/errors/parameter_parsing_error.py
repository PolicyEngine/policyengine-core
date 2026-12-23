"""The ``ParameterParsingError`` exception, for a parameter that cannot be parsed."""

import os


class ParameterParsingError(Exception):
    """Exception raised when a parameter cannot be parsed."""

    def __init__(
        self, message: str, file: str | None = None, traceback: str | None = None
    ) -> None:
        """Build the message, preceded by the file's name and the traceback if given.

        :param message: Error message
        :param file: Parameter file which caused the error (optional)
        :param traceback: Traceback (optional)
        """
        if file is not None:
            message = os.linesep.join(
                [f"Error parsing parameter file '{file}':", message]
            )
        if traceback is not None:
            message = os.linesep.join([traceback, message])
        super().__init__(message)
