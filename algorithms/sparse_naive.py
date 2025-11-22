"""
Naive sparse matrix-matrix multiplication using SciPy.
"""

import numpy as np
import scipy.sparse as sp


def multiply(A, B, **kwargs):
    if isinstance(A, np.ndarray):
        A = sp.csr_matrix(A)
    else:
        A = A.tocsr()

    if isinstance(B, np.ndarray):
        B = sp.csr_matrix(B)
    else:
        B = B.tocsr()

    m, k = A.shape[0], B.shape[1]

    C = np.zeros((m, k), dtype=A.dtype)

    for j in range(k):
        bj = B[:, j].toarray().ravel()
        C[:, j] = _csr_spmv(A, bj)

    return C


def _csr_spmv(A, x):
    indptr = A.indptr
    indices = A.indices
    data = A.data
    m = A.shape[0]

    y = np.zeros(m, dtype=data.dtype)

    for i in range(m):
        start = indptr[i]
        end = indptr[i + 1]

        acc = 0.0
        for k in range(start, end):
            acc += data[k] * x[indices[k]]
        y[i] = acc

    return y
