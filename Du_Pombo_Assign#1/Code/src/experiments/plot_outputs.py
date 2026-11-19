"""Save report figures and tables without Jupyter or an interactive display."""
from collections import Counter
from pathlib import Path

import pandas as pd


class PlotOutputs:
    """Write to a fresh directory, keeping existing experiment outputs intact."""

    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        if self.directory.exists() and any(self.directory.iterdir()):
            raise FileExistsError(f"Choose a new --output directory: {self.directory}")
        self.figures = self.directory / "figures"
        self.tables = self.directory / "tables"
        self._section = "results"
        self._counts = Counter()

    def section(self, name):
        self._section = name

    def _path(self, kind, suffix):
        key = (self._section, kind)
        self._counts[key] += 1
        folder = self.figures if kind == "figure" else self.tables
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"{self._section}_{self._counts[key]:02d}{suffix}"

    def save_figures(self):
        import matplotlib.pyplot as plt

        for number in plt.get_fignums():
            figure = plt.figure(number)
            path = self._path("figure", ".png")
            figure.savefig(path, dpi=150, bbox_inches="tight")
            plt.close(figure)

    def table(self, frame, precision=None):
        # Save full numeric precision and original configuration identifiers.
        # Named indices (including MultiIndex) are data and must be retained.
        if isinstance(frame, pd.Series):
            frame = frame.to_frame()
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("Report tables must be pandas DataFrames or Series")
        keep_index = not isinstance(frame.index, pd.RangeIndex) or any(
            name is not None for name in frame.index.names
        )
        frame.to_csv(self._path("table", ".csv"), index=keep_index, encoding="utf-8-sig")

    def finish(self):
        figures = sum(n for (_, kind), n in self._counts.items() if kind == "figure")
        tables = sum(n for (_, kind), n in self._counts.items() if kind == "table")
        print(f"Saved {figures} PNG figures and {tables} CSV tables to {self.directory}")
        return self.directory
