"""Extract frozen deep features and cache them like the provided encodings.

Files follow the provided layout, ``data/encodings/<name>/<category>_<split>.npz``
with the fields ``file_names`` and ``histograms``, so ``utils.loadEncodingSubset``
and ``utils.loadDevSubset`` work without changes. Features are stored raw;
notebooks normalize them.

Usage, from the Assigment2 folder:

    python -m src.deep_features
"""

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm

from .deep_models import IntermediateFeatureExtractor, getModel

CATEGORIES_AND_BACKGROUND = ["motorbike", "aeroplane", "person", "horse", "car", "background"]
RESNET_LAYERS = {"resnet18_layer2": "layer2.1", "resnet18_layer3": "layer3.1", "resnet18_layer4": "layer4.1"}


class _ImageDataset(Dataset):
    """Load images by ID and apply a transform, optionally after a horizontal flip."""

    def __init__(self, image_ids, image_dir, transform, flip=False):
        self.image_ids = list(image_ids)
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.flip = flip

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        with Image.open(self.image_dir / f"{image_id}.jpg") as image:
            image = image.convert("RGB")
            if self.flip:
                image = ImageOps.mirror(image)
            return self.transform(image), image_id


def _read_splits(split_dir):
    """Return ``{(category, split): [image IDs]}`` for the provided split files."""
    splits = {}
    for category in CATEGORIES_AND_BACKGROUND:
        for split in ["train", "val"]:
            splits[category, split] = (Path(split_dir) / f"{category}_{split}.txt").read_text().split()
    return splits


def build_model(family, device):
    """Return ``(preprocess, forward)``, where ``forward`` maps a batch to named features."""
    device = torch.device(device)

    if family == "resnet18":
        model, preprocess = getModel("resnet18", device=device, nofc=True)
        extractor = IntermediateFeatureExtractor(model)

        def forward(batch):
            _, blocks = extractor(batch)
            return {
                name: F.adaptive_avg_pool2d(blocks[block], 1).flatten(1)
                for name, block in RESNET_LAYERS.items()
            }

    elif family == "vit_b_32":
        model, preprocess = getModel("vit_b_32", device=device, nofc=True)

        def forward(batch):
            return {"vit_b_32": model(batch)}

    elif family == "dinov2_vits14":
        model, preprocess = getModel("dinov2_vits14", device=device)

        def forward(batch):
            output = model.forward_features(batch)
            return {
                "dinov2_vits14": output["x_norm_clstoken"],
                "dinov2_vits14_patchmean": output["x_norm_patchtokens"].mean(dim=1),
            }

    elif family == "clip_vit_b_32":
        model, preprocess = getModel("clip_vit_b_32", device=device)

        def forward(batch):
            return {"clip_vit_b_32": model.encode_image(batch.type(model.dtype))}

    else:
        raise ValueError(f"Unknown model family: {family}")

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return preprocess, forward


def squash_preprocess():
    """DINOv2 preprocessing without cropping: the whole image is resized to 224 x 224."""
    return transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


@torch.inference_mode()
def _extract(image_ids, image_dir, preprocess, forward, device, flip=False, batch_size=32, description=""):
    loader = DataLoader(
        _ImageDataset(image_ids, image_dir, preprocess, flip=flip),
        batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=str(device).startswith("cuda"),
    )
    features, names = {}, []
    for batch, batch_ids in tqdm(loader, desc=description, leave=False):
        for name, values in forward(batch.to(device, non_blocking=True)).items():
            features.setdefault(name, []).append(values.float().cpu().numpy())
        names.extend(batch_ids)
    return {name: np.concatenate(values).astype(np.float32) for name, values in features.items()}, names


def _save(features, names, splits, output_dir, split_filter=None, suffix=""):
    index = {name: i for i, name in enumerate(names)}
    for (category, split), image_ids in splits.items():
        if split_filter is not None and split != split_filter:
            continue
        rows = [index[image_id] for image_id in image_ids]
        for name, values in features.items():
            folder = Path(output_dir) / f"{name}{suffix}"
            folder.mkdir(parents=True, exist_ok=True)
            np.savez(folder / f"{category}_{split}.npz",
                     file_names=np.asarray(image_ids), histograms=values[rows])


def extract_missing(root_dir="data", device=None, force=False):
    """Extract every feature set used by Parts 4 and 5, skipping those already cached."""
    root_dir = Path(root_dir)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    image_dir, output_dir = root_dir / "images", root_dir / "encodings"
    splits = _read_splits(root_dir / "splits")
    all_ids = sorted({image_id for ids in splits.values() for image_id in ids})
    train_ids = sorted({i for (category, split), ids in splits.items() if split == "train" for i in ids})

    def exists(name, split_filter=None):
        # A run stopped halfway leaves some files, so every expected file is checked.
        return not force and all(
            (output_dir / name / f"{category}_{split}.npz").exists()
            for category, split in splits
            if split_filter is None or split == split_filter
        )

    jobs = [
        ("resnet18", ["resnet18_layer4", "resnet18_layer3", "resnet18_layer2"]),
        ("vit_b_32", ["vit_b_32"]),
        ("dinov2_vits14", ["dinov2_vits14", "dinov2_vits14_patchmean"]),
        ("clip_vit_b_32", ["clip_vit_b_32"]),
    ]
    for family, names in jobs:
        need_plain = not all(exists(name) for name in names)
        need_flip = (
            family in ("resnet18", "dinov2_vits14", "vit_b_32")
            and not exists(f"{names[0]}_flip", split_filter="train")
        )
        need_squash = family == "dinov2_vits14" and not exists("dinov2_vits14_squash")
        if not (need_plain or need_flip or need_squash):
            print(f"{family}: already cached")
            continue

        preprocess, forward = build_model(family, device)
        if need_plain:
            start = time.perf_counter()
            features, names_out = _extract(all_ids, image_dir, preprocess, forward, device, description=family)
            _save(features, names_out, splits, output_dir)
            print(f"{family}: {len(names_out)} images in {time.perf_counter() - start:.1f} s")
        if need_flip:
            features, names_out = _extract(
                train_ids, image_dir, preprocess, forward, device, flip=True, description=f"{family} flip"
            )
            _save(features, names_out, splits, output_dir, split_filter="train", suffix="_flip")
            print(f"{family}: flipped {len(names_out)} training images")
        if need_squash:
            features, names_out = _extract(
                all_ids, image_dir, squash_preprocess(), forward, device, description="dinov2 squash"
            )
            _save({"dinov2_vits14_squash": features["dinov2_vits14"]}, names_out, splits, output_dir)
            print("dinov2_vits14: whole-image variant saved")
        torch.cuda.empty_cache()


@torch.inference_mode()
def measure_extraction(family, image_ids, image_dir, device, rounds=3):
    """Median per-image extraction time, including reading and preprocessing.

    The model is loaded before timing starts and one warm-up image is excluded.
    Images are processed one at a time, as in the handcrafted measurements.
    """
    preprocess, forward = build_model(family, device)
    image_dir = Path(image_dir)
    is_cuda = str(device).startswith("cuda")

    def run(image_id):
        with Image.open(image_dir / f"{image_id}.jpg") as image:
            batch = preprocess(image.convert("RGB")).unsqueeze(0).to(device)
        output = forward(batch)
        if is_cuda:
            torch.cuda.synchronize()
        return output

    run(image_ids[0])
    times = []
    for _ in range(rounds):
        for image_id in image_ids:
            start = time.perf_counter()
            run(image_id)
            times.append(time.perf_counter() - start)
    return float(np.median(times) * 1000), float(np.std(times) * 1000), len(times)


if __name__ == "__main__":
    extract_missing()
