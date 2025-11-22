"""
Cache-optimized blocked matrix multiplication.
"""

import numpy as np


def multiply(A, B, block_size=64, **kwargs):
    n, m = A.shape
    p = B.shape[1]
    C = np.zeros((n, p), dtype=A.dtype)
    
    for i in range(0, n, block_size):
        i_end = min(i + block_size, n)
        
        for j in range(0, p, block_size):
            j_end = min(j + block_size, p)
            
            for k in range(0, m, block_size):
                k_end = min(k + block_size, m)
                
                C[i:i_end, j:j_end] += np.dot(A[i:i_end, k:k_end], B[k:k_end, j:j_end])
    
    return C