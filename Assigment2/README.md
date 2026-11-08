# Assignment 2: Object Recognition and Image Retrieval

Handcrafted encodings (BoVW, VLAD, Fisher Vector), pretrained representations
(ResNet-18, ViT-B/32, DINOv2, CLIP) and image retrieval on five categories. The
experiments are in `experiments/`, one notebook per part. Each one changes one
component at a time, to show what that component does, and answers the questions
of the assignment next to the evidence.

The sections from "Image Encoding" onwards are the course's original instructions.

## Reproduce the results

Run every command from this folder, after installing the environment described
below.

### 1. Prepare the data

The images, splits, encoders and encodings for `bovw_K512_C0`, `vlad_K32_C80` and
`fv_K32_C80` come with the course materials. The fixed inner validation split is
in `data/protocol/inner_val_ids.txt` (created by `utils.makeInnerValSplit`).

The remaining BoVW encodings must be created once. The encoders we trained for
them (`bovw_K256_C0`, `bovw_K1024_C0`, `bovw_K32_C80`) are already in
`data/encoders/`, so only the extraction is needed. It takes several minutes per
encoding on a CPU:

```bash
python -m src.extract -e data/encoders/bovw_K256_C0.npz --cache-dir=
python -m src.extract -e data/encoders/bovw_K1024_C0.npz --cache-dir=
python -m src.extract -e data/encoders/bovw_K32_C80.npz --cache-dir=
```

Part 4 extracts the deep features the first time it runs and caches them in
`data/encodings/`. They can also be extracted with `python -m src.deep_features`.
Pretrained weights are downloaded automatically and are not included.

### 2. Run the experiments

```bash
python run_experiments.py
```

This runs Parts 1 to 5 in order and saves the outputs inside the notebooks. Tables
and figures go to `results/tables/` and `results/figures/`.

| Notebook | Topic | Needs tables from |
|---|---|---|
| `experiments/part1_bovw.ipynb` | BoVW, normalization, layout, Hellinger, data amount | none |
| `experiments/part2_vlad_fv.ipynb` | VLAD and Fisher Vector | Part 1 |
| `experiments/part3_pca.ipynb` | Large vocabularies and PCA | Parts 1, 2 |
| `experiments/part4_pretrained.ipynb` | CNN, ViT, DINOv2, CLIP; required comparison table | Parts 1, 2 |
| `experiments/part5_retrieval.ipynb` | Retrieval without a classifier | Parts 2, 4 and Part 1 timings |

To run some parts only, once the tables they need exist, use for example
`python run_experiments.py 4 5`.

## Protocol and deviations

- **Splits.** The dataset has `train` and `val`. As in the course notebook, `val` is
  the test set. There is no separate validation split, so 20% of `train` (494
  images, stratified) is a fixed inner validation set.
- **Selection.** Every setting that is chosen uses inner-validation AP. The final
  comparison uses one configuration per method. Differences between categories are
  reported separately as analysis and do not reach the test set.
- **Limit of the inner validation set.** Vocabularies, descriptor PCA and the GMM
  were fitted from `train` before the inner split was applied, so these unsupervised
  components have seen inner-validation images. Selection is therefore supervised
  selection on fixed representations, not a validation of the whole pipeline. The
  test set is not affected.
- **Negatives.** Positives are ranked against background images only, as Stage B
  specifies. AP does not measure confusion between the five categories.
- **Preprocessing.** Handcrafted encodings see the whole image. Deep models see a
  central crop, and Part 4 measures the effect of this for DINOv2.
- **Timing.** Part 1 to 5 timings come from one machine and are described in each
  notebook, including whether they cover preprocessing. CPU values are comparable
  between all methods; GPU values are reported separately.

## Code reused

- Course code: `src/train.py`, `src/extract.py`, `src/encoders.py`, `src/features.py`,
  `src/visualization.py`, `src/deep_models.py` and parts of `src/utils.py`. Our changes:
  - `encoders.py`: `removeSpatialInformation` averaged over the wrong axis; added
    `toRepresentation`, `averageTiles`, `hellinger` and `applyNormalization`.
  - `visualization.py`: corrected how `RelevantVisualWordsDisplay` folds tile weights;
    added `save_path`.
  - `utils.py`: added `fit_svm`, `makeInnerValSplit` and `loadDevSubset`; the default
    `max_iter` of `train_svm` went from 100 to 5,000 (and up to 50,000 when a final
    model has not converged).
  - `features.py`: images can be read from Windows paths with non-ASCII characters.
  - `deep_models.py`: official bicubic DINOv2 preprocessing, xFormers disabled so the
    model runs on the CPU and the GPU alike, and CLIP loaded for the requested device.
- Libraries: dense SIFT (`dsift`, used for every handcrafted encoding), the
  colour conversions and the VLAD encoding come from VLFeat (Vedaldi and Fulkerson,
  BSD licence) through its Python binding cyvlfeat 0.7.1. k-means, the GMM and the
  Fisher Vector use scikit-learn and scikit-image. The Windows build of cyvlfeat
  supplied with the course is included in `wheel/`.
- Written for this work: `src/experiments.py`, `src/deep_features.py`,
  `run_experiments.py` and the notebooks in `experiments/`.
- Models: TorchVision ResNet-18 (`IMAGENET1K_V1`) and ViT-B/32 (`IMAGENET1K_V1`),
  DINOv2 ViT-S/14 through Torch Hub, and OpenAI CLIP ViT-B/32 (commit in
  `requirements.txt`). Torch Hub uses the `main` branch of the DINOv2 repository,
  which is not pinned to a commit; the weights file is `dinov2_vits14_pretrain.pth`.

# Image Encoding

This project trains visual encoders from local image descriptors and extracts
one global embedding per image. The supported encoders are:

- **BoVW**: a histogram of visual-word assignments.
- **VLAD**: aggregated residuals to visual-word centers.
- **Fisher vector**: first- and second-order statistics from a GMM.

Run the commands below from the project root, the directory containing
`README.md`.

## Install Anaconda Environment

Create the project environment from the included `env.yml` file:

On Linux, run:
```bash
conda env create -f env.yml
```

On Windows, the `wheel` folder must be in the project root (it is included in
this submission; it also comes with the OneDrive materials). It should contain:

```text
wheel/cyvlfeat-0.7.1-cp311-cp311-win_amd64.whl
```

Then run:
```bash
conda env create -f env-win.yml
```

Then
```
conda activate cvc-a2
```

Install the Python packages listed in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

The requirements file is configured for CUDA 12.6 PyTorch by default. If CUDA
installation or execution does not work on your machine, edit
`requirements.txt`: comment out the CUDA lines and uncomment the CPU-only
`torch` and `torchvision` lines, then rerun the installation command.


## Project Structure

```text
.
├── data/
│   ├── images/                 # Dataset images (course materials, not included).
│   ├── splits/                 # Train/validation split text files.
│   ├── protocol/               # Fixed inner validation split.
│   ├── encoders/               # Trained encoder configurations (*.npz).
│   └── encodings/              # Per-image embeddings (course materials / extracted).
├── src/
│   ├── train.py                # Train BoVW, VLAD, or Fisher encoders.
│   ├── extract.py              # Extract embeddings using a trained encoder.
│   ├── encoders.py             # Encoder implementations and image aggregation.
│   ├── deep_models.py          # Pretrained models and intermediate features.
│   ├── deep_features.py        # Extract and cache deep features; timing.
│   ├── experiments.py          # Shared helpers for the experiment notebooks.
│   ├── features.py             # Image preparation and dense SIFT/PHOW features.
│   ├── utils.py                # Dataset tables, splits, and SVM helpers.
│   └── visualization.py        # Ranking, precision-recall, and embedding plots.
├── experiments/                # One notebook per part (part1_bovw ... part5_retrieval).
├── results/                    # Tables (CSV) and figures (PNG) written by the notebooks.
├── wheel/                      # cyvlfeat build for Windows.
└── run_experiments.py          # Runs the five notebooks in order.
```

Encoder files are named `<ENCODER>_K<K>_C<C>.npz`, where `K<K>` is the number of
visual words or GMM components and `C<C>` is the PCA dimension. `C0` means PCA
is disabled. Extracted files use the same encoder name as a directory, for
example:

```text
data/encodings/bovw_K512_C0/
├── aeroplane_train.npz
├── aeroplane_val.npz
├── background_train.npz
└── ...
```

Each encoding archive contains `file_names` and `histograms`. The latter is a
matrix with one row per image.

## Train Encoders

Train a BoVW encoder with 512 visual words and no PCA:

```bash
python -m src.train -e bovw -k 512 -c 0
```

Train VLAD and Fisher encoders with 32 components and an 80-dimensional PCA
projection:

```bash
python -m src.train -e vlad -k 32 -c 80
python -m src.train -e fv -k 32 -c 80
```

The resulting configurations are written to `data/encoders/` using names such
as `vlad_K32_C80.npz`. Useful options include:

```text
--data-dir       Dataset split directory (default: data/splits)
--img-dir        Image directory (default: data/images)
--output-dir     Encoder output directory (default: data/encoders)
-i, --per-class  Images sampled per class; -1 uses all (default: 150)
-n, --per-image  Local descriptors sampled per image (default: 400)
-j, --jobs       Reserved parallel-job option (default: 4)
--cache-dir      Optional feature-cache directory (default: disabled)
```

## Extract Embeddings

Extract embeddings for selected categories with a trained encoder:

```bash
python -m src.extract \
  -e data/encoders/bovw_K512_C0.npz \
  --catg background motorbike aeroplane person

python -m src.extract \
  -e data/encoders/vlad_K32_C80.npz \
  --catg background motorbike aeroplane person

python -m src.extract \
  -e data/encoders/fv_K32_C80.npz \
  --catg background motorbike aeroplane person
```

Extraction writes files under a directory named after the encoder, for
example `data/encodings/vlad_K32_C80/`. By default, existing files are kept;
add `-f` to overwrite them. Use `-j` to control the number of worker threads
and `--cache-dir cache/` to reuse cached local descriptors.

```bash
python -m src.extract \
  -e data/encoders/vlad_K32_C80.npz \
  --catg background motorbike aeroplane person \
  --cache-dir cache/ \
  -j 4 \
  -f
```

## Deep Models and References

The deep-model notebook uses pretrained backbones and utilities from these
projects:

- [TorchVision models documentation](https://pytorch.org/vision/stable/models.html)
  and [TorchVision GitHub repository](https://github.com/pytorch/vision) for
  ResNet-18 and ViT-B/32 weights and preprocessing.
- [DINOv2 GitHub repository](https://github.com/facebookresearch/dinov2) for
  the self-supervised `dinov2_vits14` model loaded through Torch Hub.
- [OpenAI CLIP GitHub repository](https://github.com/openai/CLIP) for the
  `ViT-B/32` image-text model and preprocessing pipeline.

These models may download pretrained weights the first time they are loaded.
The notebook automatically selects CUDA when available and otherwise uses CPU.
