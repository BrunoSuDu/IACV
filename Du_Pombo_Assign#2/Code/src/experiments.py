"""Small helpers shared by the experiment notebooks.

Every notebook follows the same protocol:

* ``stage="dev"``: train on the supplied train split without the inner
  validation images and score the inner validation images. Used for every
  analysis of a component and for every selection.
* ``stage="final"``: train on the complete train split and score the supplied
  val split, which the course notebook also uses as the test set. Used only to
  report configurations fixed beforehand.
"""

from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score

from . import utils

CATEGORIES = ["motorbike", "aeroplane", "person", "horse", "car"]


def load_features(category, encoding, stage, root_dir, transform=None):
    """Load train and evaluation data of one category.

    Returns:
        A dict with ``X_train``, ``y_train``, ``names_train``, ``X_eval``,
        ``y_eval``, ``names_eval`` and ``stage``.
    """
    if stage not in ("dev", "final"):
        raise ValueError(f"Unknown stage: {stage}")
    loader = utils.loadDevSubset if stage == "dev" else utils.loadEncodingSubset
    X_train, y_train, names_train = loader(category, encoding, "train", root_dir=str(root_dir))
    X_eval, y_eval, names_eval = loader(category, encoding, "val", root_dir=str(root_dir))
    if transform is not None:
        X_train, X_eval = transform(X_train), transform(X_eval)
    return {
        "stage": stage,
        "X_train": X_train,
        "y_train": y_train,
        "names_train": names_train.astype(str),
        "X_eval": X_eval,
        "y_eval": y_eval,
        "names_eval": names_eval.astype(str),
    }


def run_svm(data, C, seed=42, *, max_iter=utils.SVM_MAX_ITER):
    """Fit the shared SVM and return its scores, AP values and convergence flag."""
    model, converged = utils.fit_svm(
        data["X_train"], data["y_train"], C, seed=seed, max_iter=max_iter,
        require_convergence=data.get("stage") == "final",
    )
    train_scores = model.decision_function(data["X_train"])
    eval_scores = model.decision_function(data["X_eval"])
    return {
        "model": model,
        "converged": converged,
        "train_scores": train_scores,
        "eval_scores": eval_scores,
        "train_AP": average_precision_score(data["y_train"], train_scores),
        "AP": average_precision_score(data["y_eval"], eval_scores),
    }


def evaluate_svm_grid(cases, setting_cols, *, seed=42):
    """Fit a validation grid and retry if no setting converged on every category.

    ``cases()`` yields (data, settings) pairs. The settings include the SVM's C
    and the fields needed to identify each fit in the returned table.
    """
    def evaluate(max_iter):
        rows = []
        for data, settings in cases():
            result = run_svm(data, settings["C"], seed, max_iter=max_iter)
            rows.append({**settings, "AP": result["AP"], "train_AP": result["train_AP"],
                         "converged": result["converged"]})
        return pd.DataFrame(rows)

    results = evaluate(utils.SVM_MAX_ITER)
    if results.groupby(list(setting_cols), dropna=False)["converged"].all().any():
        return results
    print(f"No setting fully converged. Retrying the grid with {utils.SVM_RETRY_MAX_ITER:,} iterations.")
    return evaluate(utils.SVM_RETRY_MAX_ITER)


def select_best(summary, *, group_cols=(), score_col="mAP_dev", converged_col="all_converged",
                tie_cols=("C",), allow_unconverged=False):
    """Select one configuration per group from its aggregated validation scores.

    Use the supplied ascending tie order for scores within 1e-9 of the best.
    Unconverged configurations can only be returned for explicit diagnostics.
    """
    groups = summary.groupby(list(group_cols), sort=False, dropna=False) if group_cols else [(None, summary)]
    selected = []
    for name, group in groups:
        group = group.dropna(subset=[score_col])
        if group.empty:
            raise ValueError(f"No validation scores for {name or 'the grid'}")
        converged = group[group[converged_col].eq(True)]
        if converged.empty and not allow_unconverged:
            raise RuntimeError(f"No fully converged configuration for {name or 'the grid'}")
        candidates = group if converged.empty else converged
        tied = candidates[candidates[score_col].max() - candidates[score_col] <= 1e-9]
        best = tied.sort_values(list(tie_cols), kind="stable").head(1)
        selected.append(best.assign(selected_all_converged=not converged.empty))
    return pd.concat(selected, ignore_index=True)


def precision_at_k(labels, scores, k):
    """Return the share of positives among the ``k`` highest scores."""
    return float(np.mean(np.asarray(labels)[np.argsort(-np.asarray(scores))[:k]] == 1))


def recall_at_k(labels, scores, k):
    """Return the share of all positives found among the ``k`` highest scores."""
    labels = np.asarray(labels)
    return float(np.sum(labels[np.argsort(-np.asarray(scores))[:k]] == 1) / np.sum(labels == 1))


def bootstrap_map_difference(results_a, results_b, names, n_boot=1000, seed=42):
    """Paired bootstrap interval for ``mAP(a) - mAP(b)`` that resamples images.

    The categories share background and multi-label images, so each draw gives an
    image one count, used in every category and for both methods.

    Args:
        results_a, results_b: Dicts mapping each category to ``(labels, scores)``.
        names: Dict mapping each category to the image names of those arrays.
            Both methods must use this order.
        n_boot: Number of bootstrap draws.
        seed: Random seed.

    Returns:
        A dict with the observed difference and the 95% percentile interval.
    """
    rng = np.random.default_rng(seed)
    all_names = sorted({name for values in names.values() for name in values})
    index = {name: i for i, name in enumerate(all_names)}
    positions = {category: np.array([index[name] for name in values]) for category, values in names.items()}

    observed = []
    for category, (labels, scores_a) in results_a.items():
        labels_b, scores_b = results_b[category]
        if not np.array_equal(labels, labels_b):
            raise ValueError(f"Labels differ for {category}")
        observed.append(
            average_precision_score(labels, scores_a) - average_precision_score(labels, scores_b)
        )

    draws = np.empty(n_boot)
    for draw in range(n_boot):
        counts = rng.multinomial(len(all_names), np.full(len(all_names), 1 / len(all_names)))
        differences = []
        for category, (labels, scores_a) in results_a.items():
            weights = counts[positions[category]]
            keep = weights > 0
            differences.append(
                average_precision_score(labels[keep], scores_a[keep], sample_weight=weights[keep])
                - average_precision_score(labels[keep], results_b[category][1][keep], sample_weight=weights[keep])
            )
        draws[draw] = np.mean(differences)
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"difference": float(np.mean(observed)), "ci_low": float(low), "ci_high": float(high)}


def show_image_grid(rows, image_dir, figsize_per_image=(2.6, 2.3), title=None, save_path=None):
    """Show rows of images with short captions.

    Args:
        rows: List of ``(row_label, [(image_id, caption), ...])``.
        image_dir: Folder with the JPEG images.
        figsize_per_image: Width and height of one panel, in inches.
        title: Optional figure title.
        save_path: Optional output file.
    """
    n_cols = max(len(items) for _, items in rows)
    fig, axes = plt.subplots(
        len(rows), n_cols,
        figsize=(figsize_per_image[0] * n_cols, figsize_per_image[1] * len(rows)),
        squeeze=False,
    )
    for row, (label, items) in enumerate(rows):
        for col in range(n_cols):
            ax = axes[row, col]
            ax.axis("off")
            if col >= len(items):
                continue
            image_id, caption = items[col]
            with Image.open(Path(image_dir) / f"{image_id}.jpg") as image:
                ax.imshow(image.convert("RGB"))
            ax.set_title(f"{label}\n{image_id} | {caption}" if col == 0 else f"{image_id} | {caption}", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.97) if title else None)
    if title:
        fig.suptitle(title, fontsize=12)
    if save_path is not None:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()


# Fixed colour for each category and method, so a colour means the same thing in every figure.
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
CATEGORY_COLORS = dict(zip(CATEGORIES, SERIES_COLORS))
METHOD_COLORS = {
    "BoVW": SERIES_COLORS[0],
    "VLAD": SERIES_COLORS[1],
    "Fisher Vector": SERIES_COLORS[2],
    "ResNet-18": SERIES_COLORS[3],
    "ViT-B/32": SERIES_COLORS[4],
    "DINOv2": SERIES_COLORS[5],
    "CLIP": SERIES_COLORS[6],
    "CLIP text": SERIES_COLORS[7],
}


def apply_plot_style():
    """Use the same thin marks and recessive grid in every notebook."""
    plt.rcParams.update({
        "figure.dpi": 110,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#e4e3df",
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#8a8980",
        "lines.linewidth": 2,
        "lines.markersize": 5,
        "legend.frameon": False,
        "savefig.bbox": "tight",
        "savefig.dpi": 200,
    })


@contextmanager
def cpu_thread_limit(limit):
    """Set and restore the CPU thread limits used during feature timing."""
    if limit is None:
        yield
        return

    import cv2
    import torch
    from threadpoolctl import threadpool_limits

    opencv_threads = cv2.getNumThreads()
    torch_threads = torch.get_num_threads()
    with threadpool_limits(limits=limit):
        try:
            cv2.setNumThreads(limit)
            torch.set_num_threads(limit)
            yield
        finally:
            torch.set_num_threads(torch_threads)
            cv2.setNumThreads(opencv_threads)


def cpu_thread_settings():
    """Record the configured thread counts for a CPU timing row."""
    import cv2
    import torch
    from threadpoolctl import threadpool_info

    pools = threadpool_info()

    def thread_counts(api):
        counts = sorted({pool["num_threads"] for pool in pools if pool["user_api"] == api})
        return "/".join(str(count) for count in counts)

    return {
        "torch_threads": torch.get_num_threads(),
        "opencv_threads": cv2.getNumThreads(),
        "blas_threads": thread_counts("blas"),
        "openmp_threads": thread_counts("openmp"),
    }


def hardware_info():
    """Return a short description of the CPU, GPU and library versions in use."""
    import platform
    import subprocess

    import sklearn
    import torch

    try:
        cpu = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
            capture_output=True, text=True, timeout=30,
        ).stdout.strip() or platform.processor()
    except (OSError, subprocess.SubprocessError):
        cpu = platform.processor()
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    return {
        "CPU": cpu,
        "GPU": gpu,
        "Python": platform.python_version(),
        "NumPy": np.__version__,
        "scikit-learn": sklearn.__version__,
        "PyTorch": torch.__version__,
    }
