# IACV Assignment 2 submission

Authors: Bruno Su Du and Vasco Pombo.

- Read `Report/Report.pdf` for the final report.
- Read `Code/README.md` for setup, reproduction, protocol deviations and reused code.
- The executed notebooks in `Code/experiments/` hold every result with its outputs;
  the tables and figures they produce are in `Code/results/`.

Included data: the splits, the fixed inner validation split and the trained
encoders. `Code/wheel/` holds the course's Windows build of cyvlfeat (VLFeat),
which `Code/env-win.yml` installs; on Linux, `Code/env.yml` installs it from
conda-forge. Not included, because of their size: the dataset images
(`data/images/`) and the per-image encodings (`data/encodings/`). Copy the images
and the provided encodings from the course materials into `Code/data/`; the
other encodings are recreated as described in `Code/README.md`. Pretrained
weights are downloaded automatically and are not included.
