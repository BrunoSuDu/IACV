
import cv2
import time
import json
import numpy as np
import onnxruntime as ort

from pathlib import Path
from insightface.app import FaceAnalysis
from tqdm import tqdm


# ============================================================
# CONFIGURAÇÕES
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

IOU_THRESHOLD = 0.5
CONF_THRESHOLD = 0.5

DETECTION_SIZE = (960, 960)


# ============================================================
# VERIFICAR CUDA
# ============================================================

print("\n===== VERIFICAÇÃO CUDA =====")

available_providers = ort.get_available_providers()

print("Providers disponíveis:", available_providers)

if "CUDAExecutionProvider" not in available_providers:
    raise RuntimeError(
        "CUDAExecutionProvider não está disponível. "
        "Verifica a instalação de onnxruntime-gpu."
    )


# ============================================================
# INICIALIZAR SCRFD COM CUDA
# ============================================================

print("\nA inicializar SCRFD com CUDA...")

app = FaceAnalysis(
    name="buffalo_s",
    allowed_modules=["detection"],
    providers=[
        "CUDAExecutionProvider",
        "CPUExecutionProvider"
    ]
)

app.prepare(
    ctx_id=0,
    det_size=DETECTION_SIZE,
    det_thresh=CONF_THRESHOLD
)

# Confirmar providers usados pelos modelos
for model_name, model in app.models.items():

    active_providers = model.session.get_providers()

    print(
        f"Modelo {model_name}: {active_providers}"
    )

    if "CUDAExecutionProvider" not in active_providers:
        raise RuntimeError(
            "O SCRFD não conseguiu ativar CUDA. "
            "Verifica CUDA, cuDNN e os drivers NVIDIA."
        )

print("CUDA ativado na sessão do SCRFD!")


# ============================================================
# CARREGAR ANOTAÇÕES
# ============================================================

def load_annotations(annotation_file):

    annotations = {}

    with open(
        annotation_file,
        "r",
        encoding="utf-8"
    ) as f:

        lines = f.readlines()

    i = 0

    while i < len(lines):

        image_name = lines[i].strip()
        i += 1

        num_faces = int(lines[i].strip())
        i += 1

        boxes = []

        for _ in range(max(num_faces, 1)):

            values = list(
                map(int, lines[i].split())
            )

            i += 1

            if num_faces == 0:
                continue

            x, y, w, h = values[:4]

            if w > 0 and h > 0:

                boxes.append([
                    x,
                    y,
                    x + w,
                    y + h
                ])

        annotations[image_name] = np.array(
            boxes,
            dtype=np.float32
        ).reshape(-1, 4)

    return annotations


# ============================================================
# CALCULAR IOU
# ============================================================

def calculate_iou(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = (
        max(0, x2 - x1)
        * max(0, y2 - y1)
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

    if union == 0:
        return 0.0

    return intersection / union


# ============================================================
# AVALIAR DETEÇÕES
# ============================================================

def evaluate_image(predictions, ground_truth):

    predictions = sorted(
        predictions,
        key=lambda p: p[1],
        reverse=True
    )

    matched_gt = set()

    tp = 0
    fp = 0

    for box, score in predictions:

        best_iou = 0
        best_idx = -1

        for j, gt_box in enumerate(ground_truth):

            if j in matched_gt:
                continue

            iou = calculate_iou(
                box,
                gt_box
            )

            if iou > best_iou:

                best_iou = iou
                best_idx = j

        if best_iou >= IOU_THRESHOLD:

            tp += 1
            matched_gt.add(best_idx)

        else:

            fp += 1

    fn = len(ground_truth) - len(matched_gt)

    return tp, fp, fn


# ============================================================
# AVALIAÇÃO WIDER FACE
# ============================================================

annotations = load_annotations(
    ANNOTATIONS_FILE
)

total_tp = 0
total_fp = 0
total_fn = 0

inference_times = []

processed = 0

image_items = list(
    annotations.items()
)

if MAX_IMAGES is not None:

    image_items = image_items[:MAX_IMAGES]


print("\nA iniciar avaliação do SCRFD com GPU...\n")

# Pequeno aquecimento da GPU antes da medição
warmup_image = np.zeros(
    (640, 640, 3),
    dtype=np.uint8
)

for _ in range(5):
    app.get(warmup_image)


for image_name, gt_boxes in tqdm(image_items):

    image_path = IMAGES_DIR / image_name

    image = cv2.imread(
        str(image_path)
    )

    if image is None:

        print(
            f"Imagem não encontrada: {image_path}"
        )

        continue

    start = time.perf_counter()

    faces = app.get(image)

    elapsed = (
        time.perf_counter() - start
    )

    inference_times.append(
        elapsed
    )

    predictions = []

    for face in faces:

        score = float(
            face.det_score
        )

        if score >= CONF_THRESHOLD:

            predictions.append((
                face.bbox.astype(float),
                score
            ))

    tp, fp, fn = evaluate_image(
        predictions,
        gt_boxes
    )

    total_tp += tp
    total_fp += fp
    total_fn += fn

    processed += 1


# ============================================================
# MÉTRICAS
# ============================================================

precision = (
    total_tp / max(total_tp + total_fp, 1)
)

recall = (
    total_tp / max(total_tp + total_fn, 1)
)

f1 = (
    2 * precision * recall
    / (precision + recall)
    if precision + recall > 0
    else 0
)

avg_time = (
    np.mean(inference_times)
    if inference_times
    else 0
)

fps = (
    1 / avg_time
    if avg_time > 0
    else 0
)


# ============================================================
# APRESENTAR RESULTADOS
# ============================================================

print("\n===== RESULTADOS SCRFD CUDA =====")

print(f"Imagens avaliadas: {processed}")

print(f"True Positives: {total_tp}")
print(f"False Positives: {total_fp}")
print(f"False Negatives: {total_fn}")

print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-score: {f1:.4f}")

print(
    f"Tempo médio: {avg_time * 1000:.2f} ms"
)

print(
    f"Inferências/s aproximadas: {fps:.2f}"
)

print("===============================")


# ============================================================
# GUARDAR RESULTADOS
# ============================================================

results = {

    "model": "SCRFD - buffalo_s",

    "dataset": "WIDER FACE Validation",

    "device": "CUDA",

    "resolution": list(DETECTION_SIZE),

    "confidence_threshold": CONF_THRESHOLD,

    "iou_threshold": IOU_THRESHOLD,

    "images_evaluated": processed,

    "true_positives": total_tp,

    "false_positives": total_fp,

    "false_negatives": total_fn,

    "precision": float(precision),

    "recall": float(recall),

    "f1_score": float(f1),

    "average_inference_time_ms": float(
        avg_time * 1000
    ),

    "approx_inferences_per_second": float(fps)

}

output_file = (
    RESULTS_DIR / "scrfd_cuda_960_results.json"
)

with open(
    output_file,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        results,
        f,
        indent=4
    )

print(
    f"\nResultados guardados em: {output_file}"
)
