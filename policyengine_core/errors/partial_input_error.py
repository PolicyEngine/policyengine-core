"""Reading a partial input as if it held a value for every record."""


class PartialInputError(ValueError):
    """Only some records supplied the value, and it has not been calculated.

    ``Holder.get_array`` raises it rather than return ``None``, which would
    read as no input, and lose the values supplied. See
    ``policyengine_core.holders.partial_inputs``.
    """
