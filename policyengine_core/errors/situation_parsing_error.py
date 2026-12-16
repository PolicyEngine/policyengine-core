import os


class SituationParsingError(Exception):
    """Exception raised when the situation provided as an input for a simulation cannot be parsed"""

    def __init__(self, path, message, code=None):
        # Every step of the path is a name, even if it looks like a list
        # position, as a year ("2025") or a person's ID ("1") can.
        error = str(message).strip(os.linesep).replace(os.linesep, " ")
        for name in reversed([str(item) for item in path] or [""]):
            error = {name: error}
        self.error = error
        self.code = code
        Exception.__init__(self, str(self.error))

    def __str__(self):
        return str(self.error)
