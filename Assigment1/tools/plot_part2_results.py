"""Save Part 2 report figures and tables from existing CSV/PNG results."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from experiments.plot_part2 import generate_plots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=ROOT / "results/part2-v1")
    parser.add_argument("--output", type=Path, help="New directory; defaults to RESULTS/visualizations")
    args = parser.parse_args()
    generate_plots(args.results_root, args.output)


if __name__ == "__main__":
    main()
