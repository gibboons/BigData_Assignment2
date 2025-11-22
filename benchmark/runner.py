from dataclasses import dataclass
import csv
from .utils import AlgorithmLoader, MatrixGenerator, Measurer


@dataclass
class BenchmarkResult:
    method: str
    matrix_size: int
    sparsity: float
    repeat: int
    time_seconds: float
    python_memory_current: int
    python_memory_peak: int
    rss_peak: int
    matrix_memory: int
    error: str = None


class BenchmarkRunner:
    """Runs all benchmarks."""

    def __init__(self, algorithms_dir="algorithms"):
        self.loader = AlgorithmLoader(algorithms_dir)
        self.generator = MatrixGenerator()
        self.measurer = Measurer()

    def run(self, methods, sizes, sparsities, repeats=1, out_csv=None, verbose=True):
        results = []
        total = len(methods) * len(sizes) * len(sparsities) * repeats
        i = 0

        for method in methods:
            try:
                multiply = self.loader.load(method)
            except Exception as e:
                print(f"[ERROR] Can't load {method}: {e}")
                continue

            for n in sizes:
                for rho in sparsities:
                    for rep in range(repeats):
                        i += 1

                        # Generate matrices
                        if rho > 0:
                            A = self.generator.sparse_csr(n, rho, 42 + rep)
                            B = self.generator.sparse_csr(n, rho, 43 + rep)
                        else:
                            A = self.generator.dense(n, 42 + rep)
                            B = self.generator.dense(n, 43 + rep)

                        mem = self.measurer.estimate_matrix_memory(A, B)

                        # Measure
                        try:
                            _, metrics = self.measurer.measure(multiply, A, B)
                            err = None
                        except Exception as e:
                            metrics = {
                                "time_seconds": float("nan"),
                                "python_memory_current": 0,
                                "python_memory_peak": 0,
                                "rss_peak": 0,
                            }
                            err = str(e)

                        res = BenchmarkResult(
                            method,
                            n,
                            rho,
                            rep,
                            metrics["time_seconds"],
                            metrics["python_memory_current"],
                            metrics["python_memory_peak"],
                            metrics["rss_peak"],
                            mem,
                            err,
                        )
                        results.append(res)

                        if verbose:
                            status = "✓" if err is None else "✗"
                            print(f"[{i}/{total}] {status} {method} n={n} ρ={rho} rep={rep}")

        if out_csv:
            self.write_csv(results, out_csv)

        return results

    @staticmethod
    def write_csv(results, path):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "method", "matrix_size", "sparsity", "repeat",
                "time_seconds", "python_memory_current",
                "python_memory_peak", "rss_peak",
                "matrix_memory", "error"
            ])
            for r in results:
                w.writerow([
                    r.method, r.matrix_size, r.sparsity, r.repeat,
                    r.time_seconds, r.python_memory_current,
                    r.python_memory_peak, r.rss_peak,
                    r.matrix_memory, r.error or ""
                ])
