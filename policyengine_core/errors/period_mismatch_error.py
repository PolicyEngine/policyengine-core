"""The ``PeriodMismatchError`` exception, for a period a variable cannot use."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from policyengine_core.periods import Period


class PeriodMismatchError(ValueError):
    """A period or a particular input row cannot be used for a variable."""

    def __init__(
        self,
        variable_name: str,
        period: "Period | str",
        definition_period: str,
        message: str,
        *,
        input_index: int | None = None,
    ) -> None:
        """Store the variable's name, the period, the definition period and the message.

        ``input_index`` is the position of the input row at fault, if one is.
        """
        self.variable_name = variable_name
        self.period = period
        self.definition_period = definition_period
        self.message = message
        self.input_index = input_index
        ValueError.__init__(self, self.message)
