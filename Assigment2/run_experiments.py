"""Run the experiment notebooks in order and save their outputs in place.

Usage (from the Assigment2 folder):

    python run_experiments.py            # Parts 1 to 5
    python run_experiments.py 4 5        # only Parts 4 and 5

Part 2 reads tables written by Part 1, Part 3 reads Parts 1 and 2, and Parts 4
and 5 read the earlier parts. Metrics and figures go to results/.
"""

import argparse
import os
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = {
    1: "part1_bovw.ipynb",
    2: "part2_vlad_fv.ipynb",
    3: "part3_pca.ipynb",
    4: "part4_pretrained.ipynb",
    5: "part5_retrieval.ipynb",
}


def save_notebook(notebook, path, attempts=10):
    """Write through a temporary file, because an editor or scanner may briefly lock the notebook."""
    temporary = path.with_name(f"{path.stem}.saving.ipynb")
    nbformat.write(notebook, temporary)
    for attempt in range(attempts):
        try:
            os.replace(temporary, path)
            return
        except OSError:
            if attempt == attempts - 1:
                print(f"Could not replace {path.name}; outputs are in {temporary.name}", flush=True)
                raise
            time.sleep(5)


def run_notebook(path):
    """Execute one notebook top to bottom and write it back with its outputs."""
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=None,
        kernel_name="python3",
        resources={"metadata": {"path": str(path.parent)}},
    )
    start = time.perf_counter()
    try:
        client.execute()
    finally:
        save_notebook(notebook, path)
    print(f"{path.name}: finished in {(time.perf_counter() - start) / 60:.1f} min", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", nargs="*", type=int, help="Part numbers to run (default: all, in order)")
    args = parser.parse_args()
    parts = args.parts or sorted(NOTEBOOKS)
    unknown = sorted(set(parts) - set(NOTEBOOKS))
    if unknown:
        parser.error(f"unknown part numbers: {unknown}")
    for part in parts:
        run_notebook(ROOT / "experiments" / NOTEBOOKS[part])


if __name__ == "__main__":
    main()
