"""Fine-tune a COCO-pretrained YOLO on the RAIVD training roundabouts (single class "vehicle").

    python experiments/t2_train.py --model yolo26s --imgsz 960 --epochs 30

Weights and the full Ultralytics run go to models/train/<name>/ (not committed); the final
weights are copied to models/<name>.pt and the per-epoch table and training curves to
results/T2/train/<name>/.

Checkpoint selection: fixed schedule, last epoch, no early stopping. RAIVD labels are
incomplete (parked vehicles, a bus and vehicles cut by the border are often unlabelled, see
results/T2/raivd_val_unlabelled_vehicles.jpg), so on the validation roundabout a model that
finds more real vehicles scores more "false positives". In a first run with patience=10 the
validation mAP50 jumped between 0.52 and 0.93 from epoch to epoch while the training losses
fell smoothly (results/T2/train/aborted_patience10_results.csv); selecting on that signal
would favour models that miss parked vehicles. Validation is still run for the curves.

Augmentation beyond the Ultralytics defaults: vertical flips (flipud=0.5). In a nadir drone
view there is no "up", so all four flip combinations are valid images, and the horizontal
flip (already on by default) also turns RAIVD's right-hand traffic into the left-hand
traffic of the UK videos. Rotation is left off because rotating an axis-aligned box
inflates it, which would teach loose boxes.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "datasets" / "raivd_yolo" / "raivd.yaml"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo26s", help="COCO checkpoint name in models/")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8, help="16 at imgsz 960 overflows 8 GB VRAM")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default=None)
    ap.add_argument("--fraction", type=float, default=1.0, help="use part of train set (smoke tests)")
    ap.add_argument("--patience", type=int, default=0, help="0 disables early stopping")
    args = ap.parse_args()

    if not DATA.exists():
        print("run tools/prepare_raivd.py first", file=sys.stderr)
        return 1
    name = args.name or f"{args.model}_{args.imgsz}"
    models = ROOT / "models"
    # Ultralytics' AMP self-check loads yolo26n.pt from the working directory.
    os.chdir(models)

    from ultralytics import YOLO

    model = YOLO(str(models / f"{args.model}.pt"))
    model.train(
        data=str(DATA), imgsz=args.imgsz, epochs=args.epochs, batch=args.batch,
        workers=args.workers, device=0, seed=0, fraction=args.fraction,
        project=str(models / "train"), name=name, exist_ok=True,
        single_cls=True, flipud=0.5, fliplr=0.5, close_mosaic=5, patience=args.patience,
        plots=True, verbose=True,
    )

    run = models / "train" / name
    out = ROOT / "results" / "T2" / "train" / name
    out.mkdir(parents=True, exist_ok=True)
    for f in ("results.csv", "results.png", "args.yaml"):
        if (run / f).exists():
            shutil.copy2(run / f, out / f)
    final = models / f"{name}.pt"
    shutil.copy2(run / "weights" / "last.pt", final)
    print(f"final weights (last epoch): {final}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
