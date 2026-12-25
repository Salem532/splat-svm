"""SPLAT: Large-scale Twin Support Vector Machine with Surrogate Piecewise Linear Approximated Kernels."""

from ._kernels import KERNEL_NAMES, additive_kernel_matrix
from .baselines import ExactKernelTWSVM
from .classifier import SPLATClassifier

__version__ = "0.1.0"

__all__ = [
    "SPLATClassifier",
    "ExactKernelTWSVM",
    "additive_kernel_matrix",
    "KERNEL_NAMES",
    "__version__",
]
