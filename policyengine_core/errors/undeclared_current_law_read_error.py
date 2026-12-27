"""The ``UndeclaredCurrentLawReadError`` exception.

It is raised for a formula's read of a current-law value it did not declare.
"""


class UndeclaredCurrentLawReadError(ValueError):
    """A formula read the current-law value of a variable not declared for it.

    Raised by ``Population.current_law`` when the variable's
    ``current_law_read`` attribute, in the current-law tax-benefit system, is
    not true. Declaring the reads lets core know in advance which current-law
    values a simulation may need.
    """
