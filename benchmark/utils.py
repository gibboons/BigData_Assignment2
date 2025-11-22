import importlib
import numpy as np
import time
import tracemalloc
import resource
import scipy.sparse as sp


class AlgorithmLoader:
    """Dynamically loads and caches algorithm modules."""

    def __init__(self, algorithms_dir: str = "algorithms"):
        self.algorithms_dir = algorithms_dir
        self.cache = {}

    def load(self, method_name: str):
        if method_name in self.cache:
            return self.cache[method_name]

        try:
            mod = importlib.import_module(f"{self.algorithms_dir}.{method_name}")
        except ModuleNotFoundError:
            raise ModuleNotFoundError(
                f"Algorithm '{method_name}' not found in '{self.algorithms_dir}'"
            )

        if not hasattr(mod, "multiply"):
            raise AttributeError(
                f"Module '{method_name}' lacks multiply(A, B) function"
            )

        self.cache[method_name] = mod.multiply
        return mod.multiply


class MatrixGenerator:
    """Generates dense and sparse matrices."""

    @staticmethod
    def dense(n: int, seed=None):
        rng = np.random.default_rng(seed)
        return rng.standard_normal((n, n))

    @staticmethod
    def sparse_csr(n: int, sparsity: float, seed=None):

        rng = np.random.default_rng(seed)
        A = sp.random(n, n, density=sparsity, data_rvs=rng.standard_normal)
        return A.tocsr()


class MeasurementError(Exception):
    pass


class Measurer:
    """Handles timing and memory measurement."""

    @staticmethod
    def measure(func, *args, **kwargs):
        tracemalloc.start()
        t0 = time.perf_counter()

        try:
            result = func(*args, **kwargs)
        except Exception as e:
            tracemalloc.stop()
            raise MeasurementError(f"Function failed: {repr(e)}")

        t1 = time.perf_counter()
        cur, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        r = resource.getrusage(resource.RUSAGE_SELF)
        rss_kb = r.ru_maxrss
        rss_bytes = rss_kb * 1024 if rss_kb < 10**7 else rss_kb

        return result, {
            "time_seconds": t1 - t0,
            "python_memory_current": cur,
            "python_memory_peak": peak,
            "rss_peak": rss_bytes,
        }

    @staticmethod
    def estimate_matrix_memory(A, B):
        def size(m):
            if hasattr(m, "nbytes"):
                return m.nbytes
            if hasattr(m, "data"):
                return m.data.nbytes + m.indices.nbytes + m.indptr.nbytes
            return 0

        return size(A) + size(B)
