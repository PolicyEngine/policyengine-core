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
        self.variable_name = variable_name
        self.period = period
        self.definition_period = definition_period
        self.message = message
        self.input_index = input_index
        ValueError.__init__(self, self.message)
