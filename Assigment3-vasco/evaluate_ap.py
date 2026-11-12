
import cv2
import time
import json
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from tqdm import tqdm
from insightface.app import FaceAnalysis


# ============================================================
# CONFIGURACAO
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "datasets" / "WIDER_FACE"
IMAGES_DIR = DATASET_DIR / "WIDER_val" / "images"
ANNOTATIONS_FILE = (
    DATASET_DIR / "wider_face_split" / "wider_face_val_bbx_gt.txt"
)

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

MAX_IMAGES = None
DET_SIZE = (960, 960)
IOU_THRESHOLD = 0.5

# Limiar baixo para obter mais pontos na curva PR
CONF_THRESHOLD = 0.05

# CUDA com CPU como alternativa
PROVIDERS = [
    "CUDAExecutionProvider",
    "CPUExecutionProvider"
]


# ============================================================
# CARREGAR ANOTACOES
# ============================================================

def load_annotations(path):
    annotations = {}

    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    i = 0

    while i < len(lines):
        image_name = lines[i].strip()
        i += 1

        num_faces = int(lines[i].strip())
        i += 1

        boxes = []

        for _ in range(max(num_faces, 1)):
            values = list(map(int, lines[i].split()))
            i += 1

            if num_faces == 0:
                continue

            x, y, w, h = values[:4]

            if w > 0 and h > 0:
                boxes.append([x, y, x + w, y + h])

        annotations[image_name] = np.array(
            boxes, dtype=np.float32
        ).reshape(-1, 4)

    return annotations


# ============================================================
# IOU
# ============================================================

def calculate_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = (
        max(0, x2 - x1) * max(0, y2 - y1)
    )

    area1 = (
        max(0, box1[2] - box1[0])
        * max(0, box1[3] - box1[1])
    )

    area2 = (
        max(0, box2[2] - box2[0])
        * max(0, box2[3] - box2[1])
    )

    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


# ============================================================
# INICIALIZAR MODELO
# ============================================================

print("A inicializar SCRFD...")

app = FaceAnalysis(
    name="buffalo_s",
    allowed_modules=["detection"],
    providers=PROVIDERS
)

app.prepare(
    ctx_id=0,
    det_size=DET_SIZE,
    det_thresh=CONF_THRESHOLD
)

for model in app.models.values():
    print("Providers ativos:", model.session.get_providers())


# ============================================================
# EXECUTAR DETECOES
# ============================================================

annotations = load_annotations(ANNOTATIONS_FILE)

image_items = list(annotations.items())

if MAX_IMAGES is not None:
    image_items = image_items[:MAX_IMAGES]

total_gt = 0
detections = []
inference_times = []
processed = 0

print("A avaliar WIDER FACE...")

for image_name, gt_boxes in tqdm(image_items):
    image_path = IMAGES_DIR / image_name
    image = cv2.imread(str(image_path))

    if image is None:
        print("Imagem nao encontrada:", image_path)
        continue

    total_gt += len(gt_boxes)

    start = time.perf_counter()
    faces = app.get(image)
    inference_times.append(time.perf_counter() - start)

    # Associar cada deteção a uma anotação
    # dentro da mesma imagem.
    matched_gt = set()

    faces = sorted(
        faces,
        key=lambda face: float(face.det_score),
        reverse=True
    )

    for face in faces:
        score = float(face.det_score)
        box = face.bbox.astype(float)

        best_iou = 0.0
        best_idx = -1

        for j, gt_box in enumerate(gt_boxes):
            if j in matched_gt:
                continue

            iou = calculate_iou(box, gt_box)

            if iou > best_iou:
                best_iou = iou
                best_idx = j

        if best_iou >= IOU_THRESHOLD:
            matched_gt.add(best_idx)
            is_tp = 1
        else:
            is_tp = 0

        detections.append((score, is_tp))

    processed += 1


# ============================================================
# CURVA PRECISION-RECALL
# ============================================================

detections.sort(key=lambda item: item[0], reverse=True)

scores = np.array(
    [item[0] for item in detections],
    dtype=float
)

tp_flags = np.array(
    [item[1] for item in detections],
    dtype=int
)

fp_flags = 1 - tp_flags

cumulative_tp = np.cumsum(tp_flags)
cumulative_fp = np.cumsum(fp_flags)

precision = cumulative_tp / np.maximum(
    cumulative_tp + cumulative_fp, 1
)

recall = cumulative_tp / max(total_gt, 1)


# ============================================================
# AVERAGE PRECISION
# ============================================================

# Interpolacao monotónica da precision
mrec = np.concatenate(([0.0], recall, [1.0]))
mpre = np.concatenate(([0.0], precision, [0.0]))

for i in range(len(mpre) - 2, -1, -1):
    mpre[i] = max(mpre[i], mpre[i + 1])

indices = np.where(mrec[1:] != mrec[:-1])[0]

ap = np.sum(
    (mrec[indices + 1] - mrec[indices])
    * mpre[indices + 1]
)

print("\n===== RESULTADOS AP =====")
print("Imagens avaliadas:", processed)
print("Rostos anotados:", total_gt)
print("Deteções produzidas:", len(detections))
print(f"AP simplificado (IoU=0.5): {ap:.4f}")
print(f"Recall máximo: {recall[-1]:.4f}" if len(recall) else "Sem deteções")
print("=========================")


# ============================================================
# GUARDAR GRAFICO
# ============================================================

plt.figure(figsize=(8, 6))

plt.plot(
    recall,
    precision,
    label=f"SCRFD - AP={ap:.4f}"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("SCRFD - Precision-Recall (WIDER FACE)")
plt.xlim(0, 1)
plt.ylim(0, 1.05)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

graph_path = RESULTS_DIR / "scrfd_precision_recall.png"

plt.savefig(graph_path, dpi=300)
plt.close()


# ============================================================
# GUARDAR RESULTADOS
# ============================================================

results = {
    "model": "SCRFD - buffalo_s",
    "dataset": "WIDER FACE Validation",
    "evaluation": "Simplified AP, not official WIDER FACE protocol",
    "resolution": list(DET_SIZE),
    "iou_threshold": IOU_THRESHOLD,
    "detection_threshold": CONF_THRESHOLD,
    "images_evaluated": processed,
    "ground_truth_faces": total_gt,
    "detections": len(detections),
    "ap": float(ap),
    "max_recall": float(recall[-1]) if len(recall) else 0.0,
    "average_inference_time_ms": (
        float(np.mean(inference_times) * 1000)
        if inference_times else None
    )
}

json_path = RESULTS_DIR / "scrfd_ap_results.json"

with open(json_path, "w", encoding="utf-8") as f:
    json.dump(results, f, indent=4)

print("\nGrafico guardado em:", graph_path)
print("Resultados guardados em:", json_path)
