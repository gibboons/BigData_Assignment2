# Matrix Multiplication Benchmarking Suite

Benchmarking framework for comparing dense and sparse matrix multiplication algorithms with focus on optimization techniques.

## Project Structure

```
bigdata-task2/
├── algorithms/
│   ├── blocked.py               # Cache-blocked dense MM
│   ├── naive.py                 # Naive dense MM
│   ├── numpy.py                 # BLAS-optimized dense MM
│   ├── strassen.py              # Strassen's algorithm
│   ├── naive_numpy.py           # Naive CSR SpMV
│   └── spmv_blocked.py          # Optimized SpMV with register blocking
├── benchmark/
│   ├── cli.py                   # Benchmarking command line interface
│   ├── runner.py                # Benchmarking framework
│   └── utils.py                 # Benchmarking utils
├── run_benchmark.py             # CLI entry point
├── report.tex                   # LaTeX report source
├── report.pdf                   # Compiled report
├── requirements.txt             # Python dependencies
├── results.csv                  # Results 
└── README.md
```

## Algorithms

| Algorithm | Type | Optimization |
|-----------|------|--------------|
| `blocked.py` | Dense | Cache blocking/tiling |
| `naive.py` | Dense | Naive approach |
| `numpy.py` | Dense | Loop unrolling + cache (BLAS) |
| `strassen.py` | Dense | Divide-and-conquer (O(n^2.807)) |
| `naive_numpy.py` | Sparse | CSR baseline |
| `spmv_blocked.py` | Sparse | Register blocking |

## Installation

```bash
pip install numpy scipy
```

## Usage

```bash
python run_benchmark.py \
  --methods blocked,naive,numpy,strassen,naive_numpy,spmv_blocked \
  --sizes 100,200 \
  --sparsities 0.0,0.01,0.001 \
  --repeats 3 \
  --out results.csv
```

## Options

- `--methods`: Comma-separated algorithm names
- `--sizes`: Comma-separated matrix dimensions
- `--sparsities`: Sparsity levels (0.0 = dense, 0.01 = 1% nonzeros)
- `--repeats`: Number of repetitions per configuration
- `--out`: Output CSV file

## Output

CSV file with columns:
- `method`: Algorithm name
- `matrix_size`: Matrix dimension
- `sparsity`: Sparsity level
- `time_seconds`: Execution time
- `python_memory_peak_bytes`: Peak memory usage
- `rss_peak_bytes`: Peak RSS
- `matrix_memory_bytes`: Matrix storage size

## Key Concepts

**CSR Format**: Compressed Sparse Row storage for sparse matrices (reduces index overhead)

**Cache Blocking**: Partition matrices into tiles that fit in cache to reduce memory traffic

**Register Blocking**: Group nonzeros into blocks for improved cache locality and vectorization

**Sparsity Impact**: Performance gains from both reduced arithmetic and improved memory access patterns