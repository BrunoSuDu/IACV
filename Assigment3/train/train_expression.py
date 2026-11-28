"""Train MobileNetV3-Large 7-class facial expression classifier (E1 weighted or ablation) and export ONNX."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import tomllib
from collections import Counter
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

from src.attributes.models import EXPRESSION_LABELS, ExpressionModel
from src.eval.attribute_metrics import classification_metrics, evaluate_threshold, fit_expression_threshold
from train.common import (
    ThreadedBatchLoader,
    export_and_verify_onnx,
    gpu_augment_and_normalize,
    gpu_normalize,
    read_rgb_chw_uint8,
    seed_everything,
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
LABEL_TO_IDX = {name: i for i, name in enumerate(EXPRESSION_LABELS)}


def make_expr_fetcher(cache_dir: Path):
    def fetch(row: dict[str, str]):
        img_chw = read_rgb_chw_uint8(cache_dir / row["crop_path"])
        return img_chw, np.int64(LABEL_TO_IDX[row["label"]]), np.int64(row["sample_id"])
    return fetch


class MobileNetV3Expression(nn.Module):
    def __init__(self, num_classes: int = len(EXPRESSION_LABELS), *, pretrained: bool = True):
        super().__init__()
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        base = mobilenet_v3_large(weights=weights)
        self.features = base.features
        self.avgpool = base.avgpool
        self.classifier = nn.Sequential(
            base.classifier[0],
            base.classifier[1],
            base.classifier[2],
            nn.Linear(1280, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        feat = torch.flatten(self.avgpool(feat), 1)
        return self.classifier(feat)


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, np.ndarray]:
    model.eval()
    y_true, y_pred, y_prob, sample_ids = [], [], [], []
    for x, y, sid in loader:
        x = gpu_normalize(x.to(device, non_blocking=True))
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(x)
        probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
        y_true.append(y.numpy())
        y_pred.append(np.argmax(probs, axis=1))
        y_prob.append(np.max(probs, axis=1))
        sample_ids.append(np.asarray(sid, dtype=np.int64))
    return {
        "sample_id": np.concatenate(sample_ids),
        "y_true": np.concatenate(y_true),
        "y_pred": np.concatenate(y_pred),
        "y_prob": np.concatenate(y_prob),
    }


def plot_history(history: list[dict[str, float]], out_path: Path, title: str) -> None:
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    fig.patch.set_facecolor("white")
    for ax in axes:
        ax.set_facecolor("white")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.set_xlabel("Epoch")

    axes[0].plot(epochs, [h["train_loss"] for h in history], marker="o", label="Train loss")
    axes[0].set_title(f"{title} — Training Loss")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(epochs, [h["val_macro_f1"] for h in history], marker="o", color="#ff7f0e", label="Val Macro-F1")
    axes[1].plot(epochs, [h["val_bal_acc"] for h in history], marker="^", color="#2ca02c", label="Val Balanced Acc")
    axes[1].set_title(f"{title} — AffectNet Val Metrics")
    axes[1].set_ylabel("Score")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=180, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=None, help="override cache dir (e.g. border comparison)")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--no-export", action="store_true", help="skip ONNX export (e.g. validation-only ablation)")
    parser.add_argument("--smoke", action="store_true", help="1-epoch small-subset smoke test")
    args = parser.parse_args()

    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    seed_everything(seed)

    cache_dir = args.cache_dir if args.cache_dir is not None else PROJECT_DIR / cfg["cache_dir"]
    if args.output_dir is not None:
        output_dir = args.output_dir
    else:
        output_dir = PROJECT_DIR / (cfg["output_dir"] + ("_smoke" if args.smoke else ""))
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = (output_dir / "smoke.onnx") if args.smoke else (PROJECT_DIR / cfg["onnx_path"])

    use_weights = bool(cfg["use_class_weights"])
    label_smoothing = float(cfg["label_smoothing"])
    epochs = 1 if args.smoke else (args.epochs if args.epochs is not None else int(cfg["epochs"]))
    batch_size = int(cfg["batch_size"])
    num_workers = 0 if args.smoke else int(cfg["num_workers"])
    lr = float(cfg["lr"])
    weight_decay = float(cfg["weight_decay"])

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(output_dir / "train.log", mode="w", encoding="utf-8"), logging.StreamHandler()],
    )
    log = logging.getLogger(cfg["experiment"])
    t_start = perf_counter()

    with (cache_dir / "index.csv").open(newline="", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))

    train_all = [r for r in all_rows if r["split"] == "train"]
    val_all = [r for r in all_rows if r["split"] == "validation"]
    train_rows = [r for r in train_all if r["crop_path"]]
    val_rows = [r for r in val_all if r["crop_path"]]

    if args.smoke:
        # Take up to 40 per class for fast smoke verification
        by_cls: dict[str, list[dict[str, str]]] = {c: [] for c in EXPRESSION_LABELS}
        for r in train_rows:
            if len(by_cls[r["label"]]) < 40:
                by_cls[r["label"]].append(r)
        train_rows = [r for lst in by_cls.values() for r in lst]
        val_rows = val_rows[:140]

    train_counts = Counter(r["label"] for r in train_rows)
    total_tr = sum(train_counts.values())
    raw_weights = np.array([total_tr / (len(EXPRESSION_LABELS) * max(1, train_counts[c])) for c in EXPRESSION_LABELS], dtype=np.float32)
    class_weights = raw_weights / np.mean(raw_weights)
    log.info(
        "Dataset usable: train=%d/%d (fallbacks=%d), val=%d/%d (fallbacks=%d) | class_counts=%s",
        len(train_rows), len(train_all), sum(int(r["fallback"]) for r in train_rows),
        len(val_rows), len(val_all), sum(int(r["fallback"]) for r in val_rows),
        dict(train_counts),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(
        "Training %s on %s (weighted=%s, smooth=%.2f, epochs=%d, batch=%d, lr=%g, cache=%s)",
        cfg["experiment"], device, use_weights, label_smoothing, epochs, batch_size, lr, cache_dir.name,
    )

    fetcher = make_expr_fetcher(cache_dir)
    train_loader = ThreadedBatchLoader(train_rows, batch_size, fetcher, shuffle=True, threads=4, seed=seed)
    val_loader = ThreadedBatchLoader(val_rows, batch_size, fetcher, shuffle=False, threads=4, seed=seed)

    model = MobileNetV3Expression(num_classes=len(EXPRESSION_LABELS), pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device) if use_weights else None
    criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=label_smoothing)

    best_f1 = -1.0
    best_epoch = 0
    best_ckpt = output_dir / "best.pt"
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        t_ep = perf_counter()
        for x, y, _ in train_loader:
            x = gpu_augment_and_normalize(x.to(device, non_blocking=True))
            y = y.to(device, dtype=torch.long, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            bs = x.size(0)
            running_loss += float(loss.item()) * bs
            n_seen += bs
        scheduler.step()

        val_out = evaluate_loader(model, val_loader, device)
        cls_rep = classification_metrics(val_out["y_true"], val_out["y_pred"], EXPRESSION_LABELS)
        val_f1 = float(cls_rep["macro_f1"])
        val_bal = float(cls_rep["balanced_accuracy"])
        val_acc = float(cls_rep["accuracy"])
        ep_s = perf_counter() - t_ep
        rec = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": running_loss / max(1, n_seen),
            "val_accuracy": val_acc,
            "val_bal_acc": val_bal,
            "val_macro_f1": val_f1,
            "elapsed_s": ep_s,
        }
        history.append(rec)
        log.info(
            "Epoch %2d/%2d (%.1fs) | loss=%.4f | val acc=%.4f bal_acc=%.4f macro_f1=%.4f",
            epoch, epochs, ep_s, rec["train_loss"], val_acc, val_bal, val_f1,
        )
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_macro_f1": val_f1}, best_ckpt)

    state = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    val_out = evaluate_loader(model, val_loader, device)
    cls_rep = classification_metrics(val_out["y_true"], val_out["y_pred"], EXPRESSION_LABELS)
    corrects = val_out["y_pred"] == val_out["y_true"]
    tau_e, _, _ = fit_expression_threshold(list(zip(val_out["y_prob"].tolist(), corrects.tolist(), strict=True)), 0.8)
    sel_rep = evaluate_threshold(val_out["y_prob"], corrects, tau_e)

    onnx_meta = None
    if not args.no_export:
        onnx_report = export_and_verify_onnx(model, onnx_path, output_names=("logits",), seed=seed)
        app_model = ExpressionModel(onnx_path, "e1", device="cpu")
        onnx_meta = {
            **onnx_report,
            "sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest(),
            "batch_mode": app_model.batch_mode,
        }
        log.info("Verified ONNX export (%s, batch_mode=%s): %s", onnx_path.name, app_model.batch_mode, onnx_report["parity_max_abs_diff"])

    with (output_dir / "train_history.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)

    with (output_dir / "val_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "y_true", "y_pred", "y_prob"])
        for i in range(len(val_out["sample_id"])):
            w.writerow([int(val_out["sample_id"][i]), int(val_out["y_true"][i]), int(val_out["y_pred"][i]), f"{val_out['y_prob'][i]:.6f}"])

    plot_history(history, output_dir / "curves.png", cfg["experiment"])

    metrics = {
        "experiment": cfg["experiment"],
        "smoke": args.smoke,
        "seed": seed,
        "device": str(device),
        "cache_dir": str(cache_dir),
        "backbone": cfg["backbone"],
        "use_class_weights": use_weights,
        "class_weights": {c: float(w) for c, w in zip(EXPRESSION_LABELS, class_weights, strict=True)} if use_weights else None,
        "label_smoothing": label_smoothing,
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "train_samples": len(train_rows),
        "train_class_counts": {c: int(train_counts[c]) for c in EXPRESSION_LABELS},
        "val_samples": len(val_rows),
        "val_classification": cls_rep,
        "val_selective": sel_rep,
        "tau_expression": tau_e,
        "onnx": onnx_meta,
        "total_elapsed_s": perf_counter() - t_start,
    }
    (output_dir / "val_metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    log.info(
        "Finished %s (%.1fs) | best_ep=%d | val acc=%.4f bal_acc=%.4f macro_f1=%.4f | tau_e=%s (acc_err=%.3f)",
        cfg["experiment"], metrics["total_elapsed_s"], best_epoch, cls_rep["accuracy"], cls_rep["balanced_accuracy"],
        cls_rep["macro_f1"], f"{tau_e:.4f}" if tau_e is not None else "None",
        sel_rep["accepted_error_rate"] if sel_rep["accepted_error_rate"] is not None else -1.0,
    )


if __name__ == "__main__":
    main()
