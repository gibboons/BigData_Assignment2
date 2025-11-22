"""
Dense matrix multiplication using NumPy (Basic Linear Algebra Subprograms - optimized).
"""

import numpy as np


def multiply(A, B, **kwargs):
    return np.dot(A, B)