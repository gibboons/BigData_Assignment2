"""
Naive matrix multiplication.
"""

import numpy as np


def multiply(A, B, **kwargs):
    n, m = A.shape
    p = B.shape[1]
    C = np.zeros((n, p))
    
    for i in range(n):
        for k in range(m):
            a_ik = A[i, k]
            if a_ik == 0:
                continue
            for j in range(p):
                C[i, j] += a_ik * B[k, j]
    
    return C