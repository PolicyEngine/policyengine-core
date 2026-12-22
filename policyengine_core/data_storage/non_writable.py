"""Mark a stored numpy array, and a masked array's mask, non-writable."""

import numpy


def make_non_writable(value) -> None:
    """Mark ``value``'s data non-writable, if it is a numpy array.

    The flag is set on the array object itself, so it holds for every holder
    of that object: a later in-place write through it raises ``ValueError``.
    A masked array's mask is a separate array, so it is marked too, after
    giving an array with no mask an all-false one of its own: otherwise
    masking an entry in place would make a new, writable mask. Values that
    are not numpy arrays are left as they are.
    """
    if not isinstance(value, numpy.ndarray):
        return
    value.flags.writeable = False
    if isinstance(value, numpy.ma.MaskedArray):
        if value._mask is numpy.ma.nomask:
            value.mask = numpy.ma.make_mask_none(value.shape, value.dtype)
        value._mask.flags.writeable = False
