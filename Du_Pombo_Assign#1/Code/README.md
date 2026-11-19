# IACV Assignment 1 — Local Features and Panorama Stitching

Authors: Bruno Su Du and Vasco Pombo. Universidade de Coimbra, 2026/2027.

The accompanying report is `../Report/Report.pdf`. This directory contains the
Python implementation, configurations, input photographs, complete numerical
results, and a selection of saved visual results. Run all commands below from
this `Code` directory.

## 1. Inspect the submitted results without rerunning experiments

No installation is needed to read the PDF, CSV tables, or PNG images. Start with:

- `results/README.md`: inventory and explanation of the selected visual outputs.
- `results/part1-17x40-v1/comparison/`: complete Part 1 summaries.
- `docs/part2_selection/hpatches_metrics.csv`: all 17 main configurations,
  separated into illumination and viewpoint groups, plus auxiliary controls.
- `results/part2-v1/`: GRAF and Keble numerical results and selected panoramas.
- `results/part2-my-photos-v2/`: the main phone case in the report.
- `results/part2-my-photos-v3/` and `part2-my-photos-v4/`: additional phone cases.
- Each run's `visualizations/figures/` and `visualizations/tables/`: precomputed
  overview plots and tables. Extra plots are supporting results, not appendices.

Check the distributed files using Python's standard library only:

```text
python tools/verify_submission.py
```

This checks the package hashes, numerical record counts, input-photo identities,
and the exact list of included panorama files. It does not download anything,
load pretrained models, or run experiments.

## 2. Environment installation

The recorded experiment environment used Python 3.10.11, NumPy 2.2.6,
SciPy 1.15.3, OpenCV 4.13.0 (distribution `opencv-contrib-python==4.13.0.92`),
PyTorch 2.14.1+cu126, and CUDA 12.6 on an RTX 3070 Ti Laptop GPU.

Create a Python 3.10 virtual environment and install the ordinary dependencies:

```text
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in Windows PowerShell, or
`source .venv/bin/activate` on Linux/macOS. Then run:

```text
python -m pip install -r requirements.txt
```

For the recorded NVIDIA/CUDA configuration:

```text
python -m pip install torch==2.14.1+cu126 torchvision==0.29.1+cu126 --index-url https://download.pytorch.org/whl/cu126
```

For a machine without CUDA, install the corresponding CPU wheels instead:

```text
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
```

PyTorch wheel availability depends on the platform. The official installation
selector is <https://pytorch.org/get-started/locally/>. A different compatible
PyTorch build can run the code, but it is not the exact recorded environment.

Install the learned-feature dependencies; Git must be available for the pinned
LightGlue repository dependency:

```text
python -m pip install --no-deps -r requirements-learned.txt
```

The `--no-deps` option is intentional: keep `opencv-contrib-python` as the sole
`cv2` provider, because the upstream LightGlue requirements name `opencv-python`.
Do not install both OpenCV distributions together. Contrib supplies BRIEF/FREAK.

`requirements-lock.txt` is the original complete environment snapshot, including
notebook and development packages; it is retained as provenance, not as the
minimal installation command.

Classical methods run on CPU. Learned methods support CPU or CUDA. CUDA was used
for their reported timings; CPU reruns will have different performance. No model
training is needed. Model initialization is outside the reported warm timings.

## 3. Input data and pretrained models

### Included inputs

- `data/graf/`: supplied GRAF images 1, 2 and 4, and both GT homographies.
- `data/Panorama/`: supplied Keble a/b/c photographs.
- `phone_photo/`: all nine original input files, byte-identical to the three
  phone experiments. Group v2 uses `2_1.jpg`, `2_2.jpg`, `2_3.jpg`; v3 uses
  `3_1.jpg` to `3_3.jpg`; v4 uses `4_1.jpg` to `4_3.jpg`, in that order.

GRAF has supplied GT. Keble and the phone scenes have no GT. Missing precision,
recall and GT-error values on those scenes are intentional, not zeroes.

### HPatches full image sequences (download separately)

The large dataset is intentionally excluded, as required by the assignment.
Download **full image sequences**, not the pre-extracted descriptor patches, from
the official project's [Full image sequences section](https://github.com/hpatches/hpatches-dataset#full-image-sequences).
The download currently linked by that project is:
<https://huggingface.co/datasets/vbalnt/hpatches/resolve/main/hpatches-sequences-release.zip>.

Extract the archive and place the sequence directories directly under
`data/hpatches/` (remove any additional archive wrapper directory):

```text
data/hpatches/i_ajuntament/1.ppm ... 6.ppm H_1_2 ... H_1_6
data/hpatches/v_adam/1.ppm ... 6.ppm H_1_2 ... H_1_6
```

The full protocol requires 116 sequences: 57 illumination and 59 viewpoint;
580 reference/target pairs. Preserve the dataset's attribution/readme files.
The upstream dataset repository also provides `references.txt` with source
attributions. GRAF's original benchmark is
<https://www.robots.ox.ac.uk/~vgg/research/affine/>; the supplied course subset is
included here so no separate GRAF download is required.

### Pretrained checkpoints (download separately)

The large weights are intentionally excluded. Download and verify the four
checkpoints with the provided Python helper:

```text
python tools/prepare_models.py --download
python tools/prepare_models.py --check
```

The helper uses the official LightGlue release `v0.1_arxiv` and pinned official
SuperGlue source. It verifies SHA-256 hashes against the checkpoints actually
used in the experiments. Existing valid files are reused; mismatches are rejected.
Files are saved under `models/checkpoints/` and
`models/superglue_official/models/weights/`.

External implementations:

- LightGlue, including SuperPoint and compatible RootSIFT extraction:
  <https://github.com/cvg/LightGlue>, commit
  `eb42fee2d71449efb0aa5c10549752b5d75384d8`.
- SuperGlue: <https://github.com/magicleap/SuperGluePretrainedNetwork>, commit
  `ddcf11f42e7e0732a0c4607648f9448ea8d73590`, outdoor/MegaDepth checkpoint.
  Its unmodified Python source and official license are included in
  `models/superglue_official/`. Read that license before reusing it.
- Classical extractors and BF matching: OpenCV contrib 4.13.0.92.

The report gives the relevant algorithm and dataset references. Model hashes,
settings and actual devices are also saved in each experiment's metadata and
model manifests. No weights are downloaded implicitly during experiments.

## 4. Reproduce the experiments

Download HPatches and prepare the models first. Existing result directories are
protected against overwriting. The following commands therefore use new names.
For CPU-only machines, replace `--device cuda` with `--device cpu` in each command.

### Part 1: full protocol, including supplementary FAST/BRIEF

```text
python run_part1.py --device cuda --results-root results/reproduced-part1
```

This runs all 17 main configurations on 580 HPatches pairs, two GRAF pairs,
and 8 fixed source images × 40 synthetic conditions; compatible RootSIFT
controls and the separate 12-pair FAST/BRIEF study are also included. Summaries
are built after the experiments. The eight synthetic sources are fixed in
`configs/synthetic_sources.json`; they are not selected by the observed results.

### Part 2: supplied GRAF and Keble scenes

```text
python run_part2.py --device cuda --output results/reproduced-part2
```

This uses `configs/part2_scenes.json`: five main configurations plus four
matching controls; RANSAC thresholds 1, 2, 3 and 5 px; average/feather blending;
and central/first reference images for triples. Expected panorama records: 432.

### Part 2: the three phone scenes

Run these separately to preserve the original three-experiment organization:

```text
python run_part2.py --device cuda --images phone_photo/2_1.jpg phone_photo/2_2.jpg phone_photo/2_3.jpg --scene-id my_photos_v2 --resize-long-edge 1600 --output results/reproduced-phone-v2
python run_part2.py --device cuda --images phone_photo/3_1.jpg phone_photo/3_2.jpg phone_photo/3_3.jpg --scene-id my_photos_v3 --resize-long-edge 1600 --output results/reproduced-phone-v3
python run_part2.py --device cuda --images phone_photo/4_1.jpg phone_photo/4_2.jpg phone_photo/4_3.jpg --scene-id my_photos_v4 --resize-long-edge 1600 --output results/reproduced-phone-v4
```

All groups use the same settings. Each produces 144 panorama records. Inputs of
1702 × 1276 pixels are processed at 1600 × 1200. v2 was chosen for the main
report illustration after viewing the outputs; it is not a held-out evaluation.

### Small CPU example without HPatches or models

```text
python run_part2.py --device cpu --scenes graf_1_to_2 --methods sift --no-controls --thresholds 3 --blends average --warmup 0 --repetitions 1 --only experiments --output results/cpu-example
```

This is only an execution check, not the full protocol or a reproduction of the
reported timing measurements.

## 5. Validate and regenerate analyses

Run the implementation checks:

```text
python -B -m unittest discover -s tests -v
python -B src/experiments/build_report.py --validate-only
```

The latter validates the full submitted Part 1 numerical inventory without
loading HPatches or model weights. Model/image integration tests are opt-in;
the ordinary suite skips them unless their documented environment flags are set.

To recompute Part 1 statistical analysis and plots from saved CSVs only:

```text
python tools/analyze_part1_results.py --output results/recomputed-part1-analysis
python tools/plot_part1_results.py --output results/replotted-part1
```

The default plots use the submitted, hash-checked analysis in
`docs/part2_selection/`. To use the newly recomputed analysis, pass
`--analysis-root results/recomputed-part1-analysis` to the plotting command.

For complete newly reproduced Part 2 runs, `run_part2.py` automatically validates
all outputs, builds the comparison tables and plots. To plot a complete rerun
again, use a fresh output directory:

```text
python tools/plot_part2_results.py --results-root results/reproduced-part2 --output results/replotted-part2
```

The submitted historical runs contain complete numbers but selected PNG files.
Do not invoke the full-image Part 2 report builder on those trimmed archives:
it deliberately requires every original output image. Their summaries and
overview plots are already provided. The package-specific verifier distinguishes
an intentionally omitted image from a missing selected deliverable.

## 6. Protocol and result interpretation

Main settings: 2048 retained features; ratio 0.8; GT match tolerance 3 px;
main RANSAC tolerance 3 px, 5000 iterations, confidence 0.995; seed 0; four
OpenCV threads; two warm-up calls and five timed repetitions. Detailed settings
remain in JSON metadata. OpenCV SIFT and the LightGlue-compatible RootSIFT branch
differ in extraction and normalization, so only the compatible control isolates
the matcher contribution. SuperPoint matcher controls share feature arrays.

Part 1 counts: 9860 HPatches + 5440 synthetic + 34 GRAF primary records,
plus 1804 auxiliary records. FAST/BRIEF supplemental records are separate.
Failures remain in the appropriate denominators. Metrics are calculated per
image pair and then averaged; a mean of ratios is not a ratio of mean counts.

Part 1 extraction/matching timings exclude RANSAC, warping and blending. Part 2
`warm_e2e_ms` measures a fresh request after model initialization and warm-up;
it is not cold-start latency. CPU and CUDA timings are reported with their actual
devices and are not a controlled comparison on the same processor.

Historical CSV/JSON files preserve their original absolute input paths, run IDs,
hashes and measured values. These paths record provenance; they are not required
to exist on the reader's machine. The commands above use the included relative
paths, and the package verifier maps historical inputs by identity. Numerical
results and raw metadata have not been rewritten to conceal their original paths.

## 7. Source layout

`src/` contains feature extraction/matching, geometric evaluation, stitching,
datasets and experiment scheduling; `configs/` freezes the input scenes and
synthetic sources; `tools/` contains Python analysis and setup helpers; `tests/`
checks geometry, metric definitions, shared features and output protection.
`docs/` retains the implementation notes and Part 1 selection analysis. All
implementation and automation code is Python; MATLAB is not required.
