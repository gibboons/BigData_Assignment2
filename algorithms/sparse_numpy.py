"""
Sparse matrix multiplication using SciPy and numpy.
"""

import scipy.sparse as sp
import numpy as np


def multiply(A, B, **kwargs):
    if isinstance(A, np.ndarray):
        A = sp.csr_matrix(A)
    else:
        A = A.tocsr()
    
    if isinstance(B, np.ndarray):
        B = sp.csr_matrix(B)
    else:
        B = B.tocsr()
    
    C = A @ B
    
    return C