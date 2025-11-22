"""
Strassen algorithm for matrix multiplication.
"""

import numpy as np
import scipy.sparse as sp


def _strassen_multiply(A, B, min_size=128):
    """
    Recursive Strassen multiplication.
    """
    n = A.shape[0]

    # use numpy for small matrices
    if n <= min_size:
        return A.dot(B)

    mid = n // 2
    A11 = A[:mid, :mid]
    A12 = A[:mid, mid:]
    A21 = A[mid:, :mid]
    A22 = A[mid:, mid:]

    B11 = B[:mid, :mid]
    B12 = B[:mid, mid:]
    B21 = B[mid:, :mid]
    B22 = B[mid:, mid:]

    M1 = _strassen_multiply(A11 + A22, B11 + B22, min_size)
    M2 = _strassen_multiply(A21 + A22, B11, min_size)
    M3 = _strassen_multiply(A11, B12 - B22, min_size)
    M4 = _strassen_multiply(A22, B21 - B11, min_size)
    M5 = _strassen_multiply(A11 + A12, B22, min_size)
    M6 = _strassen_multiply(A21 - A11, B11 + B12, min_size)
    M7 = _strassen_multiply(A12 - A22, B21 + B22, min_size)

    C11 = M1 + M4 - M5 + M7
    C12 = M3 + M5
    C21 = M2 + M4
    C22 = M1 - M2 + M3 + M6

    C = np.empty((n, n), dtype=A.dtype)
    C[:mid, :mid] = C11
    C[:mid, mid:] = C12
    C[mid:, :mid] = C21
    C[mid:, mid:] = C22

    return C


def _next_power_of_two(x: int) -> int:
    p = 1
    while p < x:
        p <<= 1
    return p


def _pad_to_power_of_two(A, B):
    """
    Pad A (n x m) and B (m x p) to square arrays of size s x s
    """
    n, m = A.shape
    m2, p = B.shape
    if m2 != m:
        raise ValueError(f"Incompatible shapes for multiplication: {A.shape} x {B.shape}")

    s = _next_power_of_two(max(n, m, p))

    A_padded = np.zeros((s, s), dtype=A.dtype)
    B_padded = np.zeros((s, s), dtype=B.dtype)

    A_padded[:n, :m] = A
    B_padded[:m, :p] = B

    return A_padded, B_padded, n, m, p


def multiply(A, B, min_size=128, **kwargs):
    if sp.issparse(A):
        A = A.toarray()
    else:
        A = np.asarray(A)

    if sp.issparse(B):
        B = B.toarray()
    else:
        B = np.asarray(B)

    if A.ndim != 2 or B.ndim != 2:
        raise ValueError("A and B must be 2-D arrays/matrices")

    if A.shape[1] != B.shape[0]:
        raise ValueError(f"Incompatible shapes for multiplication: {A.shape} x {B.shape}")

    orig_n, orig_p = A.shape[0], B.shape[1]

    A_p, B_p, orig_n_a, orig_m, orig_p_b = _pad_to_power_of_two(A, B)

    C_p = _strassen_multiply(A_p, B_p, min_size)

    return C_p[:orig_n, :orig_p]
