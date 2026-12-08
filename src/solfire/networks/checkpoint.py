"""
Loading checkpoints without running arbitrary pickled code.
"""

from collections.abc import Callable

import numpy as np
import torch
from numpy._core.multiarray import scalar

DTYPE_CLASSES = [cls for cls in vars(np.dtypes).values() if isinstance(cls, type) and issubclass(cls, np.dtype)]
NUMPY_SCALARS: list[Callable | tuple[Callable, str]] = [scalar, np.dtype, *DTYPE_CLASSES]


def load_checkpoint(path, device="cpu") -> dict:
    """
    ``torch.load`` with ``weights_only=True``: tensors, containers, numbers and strings only.
    :param path: Checkpoint file
    :param device: Device to map the tensors to
    :return: The checkpoint dictionary
    :raises pickle.UnpicklingError: The file holds anything else
    """
    with torch.serialization.safe_globals(NUMPY_SCALARS):
        return torch.load(path, map_location=device, weights_only=True)
