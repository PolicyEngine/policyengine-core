import numpy


def make_non_writable(value) -> None:
    """Mark ``value``'s data non-writable, if it is a numpy array.

    The flag is set on the array object itself, so it holds for every holder
    of that object: a later in-place write through it raises ``ValueError``.
    A masked array's mask is a separate array and stays writable. Values that
    are not numpy arrays are left as they are.
    """
    if isinstance(value, numpy.ndarray):
        value.flags.writeable = False
