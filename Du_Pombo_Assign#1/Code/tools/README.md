# Python tools

- `verify_submission.py`: standard-library checks of this curated package;
  no experiments, downloads or weights required.
- `prepare_models.py --download` / `--check`: obtain or verify pinned official
  pretrained files; downloads occur only with the explicit `--download` flag.
- `analyze_part1_results.py`: recompute the complete Part 1 statistical analysis
  from the saved raw CSVs, writing a new output directory.
- `plot_part1_results.py`: plot complete Part 1 statistics and selected examples;
  the default analysis tables are checked against raw-data hashes.
- `plot_part2_results.py`: plot a complete Part 2 rerun using its saved CSVs/PNGs.
- `analyze_part2_case_study.py`: original fixed-run Keble diagnostic analysis.
  Its precomputed results are included under `results/part2-v1/comparison/`.

See `../README.md` for exact commands. Existing nonempty output directories are
protected; choose a new output location for recomputation. Raw measurements and
published summary tables should not be overwritten.
