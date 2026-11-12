
import cv2
import time
from insightface.app import FaceAnalysis
from insightface.utils import face_align

# Inicializar o detetor facial SCRFD
app = FaceAnalysis(
    name="buffalo_s",
    allowed_modules=["detection"],
    providers=["CPUExecutionProvider"]
)

app.prepare(ctx_id=-1, det_size=(640, 640))

# Abrir webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Nao foi possivel abrir a webcam.")

previous_time = time.perf_counter()

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Detetar rostos
    faces = app.get(frame)

    for face in faces:

        # Alinhar o rosto usando os 5 landmarks
        if face.kps is not None:
            aligned_face = face_align.norm_crop(
                frame,
                landmark=face.kps,
                image_size=112
            )

            cv2.imshow("Aligned Face", aligned_face)
        # Bounding box
        x1, y1, x2, y2 = face.bbox.astype(int)

        # Confiança da deteção
        confidence = float(face.det_score)

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Face: {confidence:.2f}",
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        # Cinco landmarks faciais
        if face.kps is not None:
            for point in face.kps:
                x, y = point.astype(int)

                cv2.circle(
                    frame,
                    (x, y),
                    3,
                    (0, 0, 255),
                    -1
                )
        
    # Calcular FPS
    current_time = time.perf_counter()
    fps = 1 / max(current_time - previous_time, 1e-6)
    previous_time = current_time

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Faces: {len(faces)}",
        (10, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    cv2.imshow("Assignment 3 - SCRFD Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
