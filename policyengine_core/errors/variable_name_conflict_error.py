"""The ``VariableNameConflictError`` exception, for two variables with the same name."""


class VariableNameConflictError(Exception):
    """Exception raised when two variables with the same name are added.

    They are added to the same tax and benefit system.
    """
