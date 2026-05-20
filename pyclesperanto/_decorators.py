import inspect
from functools import wraps
from typing import Callable, Optional, get_args

from toolz import curry  # type: ignore

from ._array import Array, Image, is_image
from ._core import Device, get_device
from ._memory import push


@curry
def plugin_function(
    function: Callable,
    categories: Optional[list] = None,
) -> Callable:
    """Function decorator to ensure correct types and values of all parameters.

    The given input parameters are either of type OpenCL data/image/buffer (which the GPU
    understands) or are converted to this type (see push function). If output
    parameters of type Image are not set, an empty image is created and
    handed over.

    Parameters
    ----------
    function : callable
        The function to be executed on the GPU.
    categories : list of str, optional
        A list of category names the function is associated with

    Returns
    -------
    worker_function : callable
        The actual function call that will be executed, magically creating
        output arguments of the correct type.
    """

    sig = inspect.signature(function)  # cached once at decoration time


    worker_function.categories = categories
    worker_function.__module__ = "pyclesperanto"

    return worker_function
