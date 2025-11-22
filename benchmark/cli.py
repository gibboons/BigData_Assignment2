import argparse
from .runner import BenchmarkRunner

def main():
    parser = argparse.ArgumentParser(description="Matrix multiplication benchmark")

    parser.add_argument("--methods", default="dense_naive,dense_numpy")
    parser.add_argument("--sizes", default="100,500")
    parser.add_argument("--sparsities", default="0.0,0.01")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--out", default="results.csv")
    parser.add_argument("--algorithms-dir", default="algorithms")

    args = parser.parse_args()

    methods = args.methods.split(",")
    sizes = [int(x) for x in args.sizes.split(",")]
    sparsities = [float(x) for x in args.sparsities.split(",")]

    runner = BenchmarkRunner(args.algorithms_dir)
    runner.run(methods, sizes, sparsities, args.repeats, args.out)

if __name__ == "__main__":
    main()
