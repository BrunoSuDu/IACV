"""Train MobileNetV3-Large multi-task apparent age + gender label model (B2 regression or 9-group) and export ONNX."""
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

from src.attributes.models import GENDER_LABELS, AgeGenderModel
from src.eval.attribute_metrics import (
    AGE_GROUP_LABELS,
    age_metrics,
    classification_metrics,
    evaluate_threshold,
    fit_age_quantile,
    fit_gender_threshold,
)
from train.common import (
    ThreadedBatchLoader,
    export_and_verify_onnx,
    gpu_augment_and_normalize,
    gpu_normalize,
    read_rgb_chw_uint8,
    seed_everything,
)

PROJECT_DIR = Path(__file__).resolve().parents[1]


def make_utk_fetcher(cache_dir: Path):
    def fetch(row: dict[str, str]):
        img_chw = read_rgb_chw_uint8(cache_dir / row["crop_path"])
        return (
            img_chw,
            np.float32(row["age"]),
            np.int64(row["age_group"]),
            np.int64(row["gender"]),
            np.int64(row["race"]),
            np.int64(row["sample_id"]),
        )
    return fetch


class MobileNetV3AgeGender(nn.Module):
    def __init__(self, head_type: str = "regression", *, pretrained: bool = True, init_age_bias: float = 33.0):
        super().__init__()
        if head_type not in ("regression", "group"):
            raise ValueError(f"Unsupported head_type: {head_type!r}")
        self.head_type = head_type
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        base = mobilenet_v3_large(weights=weights)
        self.features = base.features
        self.avgpool = base.avgpool
        # Keep pretrained 960 -> 1280 projection + Hardswish + Dropout(0.2)
        self.proj = nn.Sequential(base.classifier[0], base.classifier[1], base.classifier[2])
        self.age_head = nn.Linear(1280, 1 if head_type == "regression" else len(AGE_GROUP_LABELS))
        self.gender_head = nn.Linear(1280, len(GENDER_LABELS))
        if head_type == "regression":
            nn.init.constant_(self.age_head.bias, init_age_bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.features(x)
        feat = torch.flatten(self.avgpool(feat), 1)
        feat = self.proj(feat)
        return self.age_head(feat), self.gender_head(feat)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    head_type: str,
    age_medians: np.ndarray,
) -> dict[str, np.ndarray]:
    model.eval()
    ages_true, ages_pred, groups_true, genders_true, gender_preds, gender_probs, races, sample_ids = (
        [], [], [], [], [], [], [], []
    )
    for x, y_age, y_group, y_gender, race, sid in loader:
        x = gpu_normalize(x.to(device, non_blocking=True))
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            out_age, out_gender = model(x)
        out_age_np = out_age.float().cpu().numpy()
        out_gender_probs = torch.softmax(out_gender.float(), dim=1).cpu().numpy()
        if head_type == "regression":
            pred_age = out_age_np.reshape(-1)
        else:
            pred_grp = np.argmax(out_age_np, axis=1)
            pred_age = age_medians[pred_grp]
        ages_true.append(y_age.numpy())
        ages_pred.append(pred_age)
        groups_true.append(y_group.numpy())
        genders_true.append(y_gender.numpy())
        gender_preds.append(np.argmax(out_gender_probs, axis=1))
        gender_probs.append(np.max(out_gender_probs, axis=1))
        races.append(np.asarray(race, dtype=np.int64))
        sample_ids.append(np.asarray(sid, dtype=np.int64))

    return {
        "sample_id": np.concatenate(sample_ids),
        "age_true": np.concatenate(ages_true),
        "age_pred": np.concatenate(ages_pred),
        "group_true": np.concatenate(groups_true),
        "gender_true": np.concatenate(genders_true),
        "gender_pred": np.concatenate(gender_preds),
        "gender_prob": np.concatenate(gender_probs),
        "race": np.concatenate(races),
    }


def plot_history(history: list[dict[str, float]], out_path: Path, title: str) -> None:
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.0))
    fig.patch.set_facecolor("white")
    for ax in axes:
        ax.set_facecolor("white")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.set_xlabel("Epoch")

    axes[0].plot(epochs, [h["train_loss"] for h in history], marker="o", label="Train loss")
    axes[0].set_title(f"{title} — Training Loss")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(epochs, [h["val_mae"] for h in history], marker="o", color="#ff7f0e", label="Val MAE")
    axes[1].set_title(f"{title} — Validation MAE")
    axes[1].set_ylabel("MAE (years)")
    axes[1].legend()

    axes[2].plot(epochs, [h["val_gender_f1"] for h in history], marker="o", color="#2ca02c", label="Val Gender Macro-F1")
    axes[2].set_title(f"{title} — Validation Gender Macro-F1")
    axes[2].set_ylabel("Macro-F1")
    axes[2].legend()

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=180, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="1-epoch 200-sample smoke test")
    args = parser.parse_args()

    cfg = tomllib.loads(args.config.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    seed_everything(seed)

    cache_dir = PROJECT_DIR / cfg["cache_dir"]
    output_dir = PROJECT_DIR / (cfg["output_dir"] + ("_smoke" if args.smoke else ""))
    output_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = (output_dir / "smoke.onnx") if args.smoke else (PROJECT_DIR / cfg["onnx_path"])
    head_type = str(cfg["head_type"])
    max_epochs = 1 if args.smoke else int(cfg["max_epochs"])
    patience = int(cfg["patience"])
    batch_size = int(cfg["batch_size"])
    num_workers = 0 if args.smoke else int(cfg["num_workers"])
    lr = float(cfg["lr"])
    weight_decay = float(cfg["weight_decay"])
    age_w = float(cfg["age_loss_weight"])
    gender_w = float(cfg["gender_loss_weight"])

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(output_dir / "train.log", mode="w", encoding="utf-8"), logging.StreamHandler()],
    )
    log = logging.getLogger(cfg["experiment"])
    t_start = perf_counter()

    index_path = cache_dir / "index.csv"
    with index_path.open(newline="", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))

    train_all = [r for r in all_rows if r["split"] == "train"]
    val_all = [r for r in all_rows if r["split"] == "validation"]
    train_rows = [r for r in train_all if r["detection_state"] == "matched" and r["crop_path"]]
    val_rows = [r for r in val_all if r["detection_state"] == "matched" and r["crop_path"]]

    if args.smoke:
        train_rows = train_rows[:256]
        val_rows = val_rows[:128]

    # Compute training-set age-group medians (used by group head for continuous point estimates)
    age_medians = np.zeros(len(AGE_GROUP_LABELS), dtype=np.float64)
    for g in range(len(AGE_GROUP_LABELS)):
        vals = [float(r["age"]) for r in train_rows if int(r["age_group"]) == g]
        age_medians[g] = float(np.median(vals)) if vals else float(g * 10 + 5)
    train_mean_age = float(np.mean([float(r["age"]) for r in train_rows]))
    log.info(
        "Dataset matched: train=%d/%d, val=%d/%d | train_mean_age=%.2f | medians=%s",
        len(train_rows), len(train_all), len(val_rows), len(val_all), train_mean_age, np.round(age_medians, 2).tolist(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Training %s on %s (head=%s, epochs=%d, batch=%d, lr=%g)", cfg["experiment"], device, head_type, max_epochs, batch_size, lr)

    fetcher = make_utk_fetcher(cache_dir)
    train_loader = ThreadedBatchLoader(train_rows, batch_size, fetcher, shuffle=True, threads=4, seed=seed)
    val_loader = ThreadedBatchLoader(val_rows, batch_size, fetcher, shuffle=False, threads=4, seed=seed)

    model = MobileNetV3AgeGender(head_type=head_type, pretrained=True, init_age_bias=train_mean_age).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    age_criterion = nn.L1Loss() if head_type == "regression" else nn.CrossEntropyLoss()
    gender_criterion = nn.CrossEntropyLoss()

    best_mae = float("inf")
    best_epoch = 0
    epochs_without_improve = 0
    best_ckpt = output_dir / "best.pt"
    history: list[dict[str, float]] = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        running_loss = running_age = running_gender = 0.0
        n_seen = 0
        t_ep = perf_counter()
        for x, y_age, y_group, y_gender, _, _ in train_loader:
            x = gpu_augment_and_normalize(x.to(device, non_blocking=True))
            y_age = y_age.to(device, dtype=torch.float32, non_blocking=True)
            y_group = y_group.to(device, dtype=torch.long, non_blocking=True)
            y_gender = y_gender.to(device, dtype=torch.long, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                out_age, out_gender = model(x)
                loss_age = age_criterion(out_age.squeeze(1), y_age) if head_type == "regression" else age_criterion(out_age, y_group)
                loss_gender = gender_criterion(out_gender, y_gender)
                loss = age_w * loss_age + gender_w * loss_gender
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = x.size(0)
            running_loss += float(loss.item()) * bs
            running_age += float(loss_age.item()) * bs
            running_gender += float(loss_gender.item()) * bs
            n_seen += bs
        scheduler.step()

        val_out = evaluate_loader(model, val_loader, device, head_type, age_medians)
        val_mae = float(np.mean(np.abs(val_out["age_pred"] - val_out["age_true"])))
        val_rmse = float(np.sqrt(np.mean((val_out["age_pred"] - val_out["age_true"]) ** 2)))
        g_cls = classification_metrics(val_out["gender_true"], val_out["gender_pred"], GENDER_LABELS)
        val_gf1 = float(g_cls["macro_f1"])
        ep_s = perf_counter() - t_ep

        rec = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": running_loss / max(1, n_seen),
            "train_age_loss": running_age / max(1, n_seen),
            "train_gender_loss": running_gender / max(1, n_seen),
            "val_mae": val_mae,
            "val_rmse": val_rmse,
            "val_gender_acc": float(g_cls["accuracy"]),
            "val_gender_f1": val_gf1,
            "elapsed_s": ep_s,
        }
        history.append(rec)
        log.info(
            "Epoch %2d/%2d (%.1fs) | loss=%.4f | val MAE=%.3f RMSE=%.3f | gender F1=%.4f (acc=%.4f)",
            epoch, max_epochs, ep_s, rec["train_loss"], val_mae, val_rmse, val_gf1, rec["val_gender_acc"],
        )

        if val_mae < best_mae:
            best_mae = val_mae
            best_epoch = epoch
            epochs_without_improve = 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_mae": val_mae, "age_medians": age_medians.tolist()}, best_ckpt)
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= patience:
                log.info("Early stopping at epoch %d (best epoch %d, val MAE %.4f)", epoch, best_epoch, best_mae)
                break

    # Reload best checkpoint, evaluate full validation metrics, and export verified ONNX
    state = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    val_out = evaluate_loader(model, val_loader, device, head_type, age_medians)

    q = fit_age_quantile(val_out["age_true"], val_out["age_pred"], 0.8)
    age_rep = age_metrics(val_out["age_true"], val_out["age_pred"], q=q, genders=val_out["gender_true"], races=val_out["race"])
    gender_rep = classification_metrics(val_out["gender_true"], val_out["gender_pred"], GENDER_LABELS)
    gender_correct = val_out["gender_pred"] == val_out["gender_true"]
    tau_g, _, _ = fit_gender_threshold(list(zip(val_out["gender_prob"].tolist(), gender_correct.tolist(), strict=True)))
    gender_sel = evaluate_threshold(val_out["gender_prob"], gender_correct, tau_g)

    onnx_report = export_and_verify_onnx(model, onnx_path, output_names=("age", "gender"), seed=seed)
    # Smoke-check loading via the application's AgeGenderModel wrapper
    profile = "b2_regression" if head_type == "regression" else "b2_groups"
    app_model = AgeGenderModel(
        onnx_path, profile, medians=tuple(float(v) for v in age_medians) if head_type == "group" else (), device="cpu"
    )
    log.info("Verified ONNX export (%s, batch_mode=%s): %s", onnx_path.name, app_model.batch_mode, onnx_report["parity_max_abs_diff"])

    # Save history CSV, val predictions CSV, curves PNG, and val_metrics.json
    with (output_dir / "train_history.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)

    with (output_dir / "val_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "age_true", "age_pred", "group_true", "gender_true", "gender_pred", "gender_prob", "race"])
        for i in range(len(val_out["sample_id"])):
            w.writerow([
                int(val_out["sample_id"][i]), f"{val_out['age_true'][i]:.1f}", f"{val_out['age_pred'][i]:.4f}",
                int(val_out["group_true"][i]), int(val_out["gender_true"][i]), int(val_out["gender_pred"][i]),
                f"{val_out['gender_prob'][i]:.6f}", int(val_out["race"][i]),
            ])

    plot_history(history, output_dir / "curves.png", cfg["experiment"])

    onnx_sha256 = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    metrics = {
        "experiment": cfg["experiment"],
        "smoke": args.smoke,
        "seed": seed,
        "device": str(device),
        "backbone": cfg["backbone"],
        "head_type": head_type,
        "profile": profile,
        "age_loss_weight": age_w,
        "gender_loss_weight": gender_w,
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "train_samples": len(train_rows),
        "train_manifest_total": len(train_all),
        "val_samples": len(val_rows),
        "val_manifest_total": len(val_all),
        "age_group_medians": [float(v) for v in age_medians],
        "val_age": age_rep,
        "val_gender": gender_rep,
        "val_gender_selective": gender_sel,
        "q": q,
        "tau_gender": tau_g,
        "onnx": {**onnx_report, "sha256": onnx_sha256, "batch_mode": app_model.batch_mode},
        "total_elapsed_s": perf_counter() - t_start,
    }
    (output_dir / "val_metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    log.info(
        "Finished %s (%.1fs) | best_ep=%d | val MAE=%.3f RMSE=%.3f q=%.3f | gender F1=%.4f tau_g=%s",
        cfg["experiment"], metrics["total_elapsed_s"], best_epoch, age_rep["mae"], age_rep["rmse"], q,
        gender_rep["macro_f1"], f"{tau_g:.4f}" if tau_g is not None else "None",
    )


if __name__ == "__main__":
    main()
