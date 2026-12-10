"""Minimal box annotator for correcting detector pre-labels (OpenCV window, no extra deps).

    python tools/annotate.py annotations/detection

Opens every image listed in <dir>/frames.csv (exported by experiments/t2_video_eval.py
export) together with its label file <dir>/labels/<stem>.txt (YOLO format, one class), and
saves corrections back to the same file.

Mouse
    left-drag              draw a new box
    right-click in a box   delete the smallest box under the cursor
Keys
    space / n   save, mark the image as checked, go to the next one
    p           save and go to the previous image
    u           undo last change                   h   hide/show boxes (to see vehicles under them)
    + / -       zoom in / out                      w a s d   pan when zoomed in
    q / Esc     save and quit
Mark every vehicle whose body is at least half visible, including parked ones; ignore
vehicles cut by the image border by more than half.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WIN = "annotate"
VIEW_W, VIEW_H = 1800, 1000  # largest window; images are fitted into it, then zoomed


def load_boxes(path: Path, w: int, h: int) -> list[list[float]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    a = np.loadtxt(path, ndmin=2)[:, 1:5]
    return [[(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h] for cx, cy, bw, bh in a]


def save_boxes(path: Path, boxes: list[list[float]], w: int, h: int) -> None:
    lines = []
    for x1, y1, x2, y2 in boxes:
        x1, x2 = sorted((max(0, x1), min(w, x2)))
        y1, y2 = sorted((max(0, y1), min(h, y2)))
        if x2 - x1 < 3 or y2 - y1 < 3:
            continue
        lines.append(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


class Annotator:
    def __init__(self, folder: Path):
        self.folder = folder
        self.frames = pd.read_csv(folder / "frames.csv")
        self.i = 0
        self.zoom = 1.0          # user zoom on top of the fit-to-screen scale
        self.ox = self.oy = 0    # viewport offset in displayed pixels
        self.show = True
        self.drag = None
        self.cursor = (0, 0)
        self.status_path = folder / "status.csv"
        self.checked = dict.fromkeys(self.frames.image, 0)
        if self.status_path.exists():
            self.checked.update(pd.read_csv(self.status_path).set_index("image").checked.to_dict())
        todo = [k for k, im in enumerate(self.frames.image) if not self.checked.get(im)]
        self.i = todo[0] if todo else 0  # resume at the first unchecked frame

    def open(self, i: int) -> None:
        row = self.frames.iloc[i]
        self.img = cv2.imread(str(ROOT / row.image))
        if self.img is None:
            raise FileNotFoundError(row.image)
        self.h, self.w = self.img.shape[:2]
        self.label_path = self.folder / "labels" / f"{Path(row.image).stem}.txt"
        self.boxes = load_boxes(self.label_path, self.w, self.h)
        self.history: list[list[list[float]]] = []
        self.fit = min(1.0, VIEW_W / self.w, VIEW_H / self.h)
        self.ox = self.oy = 0
        self.title = f"[{i + 1}/{len(self.frames)}] {row.video} frame {row.frame} ({row.scenario})"

    @property
    def scale(self) -> float:
        return self.fit * self.zoom

    def clamp_view(self) -> None:
        sw, sh = self.w * self.scale, self.h * self.scale
        self.ox = int(min(max(0, self.ox), max(0, sw - VIEW_W)))
        self.oy = int(min(max(0, self.oy), max(0, sh - VIEW_H)))

    def save(self, checked: bool = False) -> None:
        save_boxes(self.label_path, self.boxes, self.w, self.h)
        if checked:
            self.checked[self.frames.image.iloc[self.i]] = 1
        pd.DataFrame({"image": list(self.checked), "checked": list(self.checked.values())}).to_csv(
            self.status_path, index=False)

    def on_mouse(self, ev, x, y, flags, _):
        X, Y = (x + self.ox) / self.scale, (y + self.oy) / self.scale
        self.cursor = (x, y)
        if ev == cv2.EVENT_LBUTTONDOWN:
            self.drag = [X, Y, X, Y]
        elif ev == cv2.EVENT_MOUSEMOVE and self.drag is not None:
            self.drag[2:] = [X, Y]
        elif ev == cv2.EVENT_LBUTTONUP and self.drag is not None:
            x1, y1, x2, y2 = self.drag
            self.drag = None
            if abs(x2 - x1) > 3 and abs(y2 - y1) > 3:
                self.history.append([b[:] for b in self.boxes])
                self.boxes.append([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)])
        elif ev == cv2.EVENT_RBUTTONDOWN:
            hits = [(abs((b[2] - b[0]) * (b[3] - b[1])), k) for k, b in enumerate(self.boxes)
                    if b[0] <= X <= b[2] and b[1] <= Y <= b[3]]
            if hits:
                self.history.append([b[:] for b in self.boxes])
                self.boxes.pop(min(hits)[1])

    def render(self) -> np.ndarray:
        s, ox, oy = self.scale, self.ox, self.oy
        interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
        x0, y0 = int(ox / s), int(oy / s)
        crop = self.img[y0:y0 + int(VIEW_H / s) + 2, x0:x0 + int(VIEW_W / s) + 2]
        vis = cv2.resize(crop, None, fx=s, fy=s, interpolation=interp)
        dx, dy = ox - x0 * s, oy - y0 * s
        vis = vis[int(dy):int(dy) + VIEW_H, int(dx):int(dx) + VIEW_W].copy()

        def P(x, y):
            return int(x * s - ox), int(y * s - oy)

        if self.show:
            for x1, y1, x2, y2 in self.boxes:
                cv2.rectangle(vis, P(x1, y1), P(x2, y2), (0, 255, 0), 1, cv2.LINE_AA)
        if self.drag is not None:
            x1, y1, x2, y2 = self.drag
            cv2.rectangle(vis, P(x1, y1), P(x2, y2), (0, 255, 255), 1)
        mark = "checked" if self.checked.get(self.frames.image.iloc[self.i]) else "unchecked"
        text = f"{self.title}  boxes={len(self.boxes)}  [{mark}]"
        cv2.putText(vis, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(vis, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        return vis

    def run(self) -> None:
        cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WIN, self.on_mouse)
        self.open(self.i)
        while True:
            cv2.imshow(WIN, self.render())
            k = cv2.waitKey(20) & 0xFF
            if k in (ord("q"), 27):
                self.save()
                break
            if k in (ord(" "), ord("n")):
                self.save(checked=True)
                if self.i + 1 < len(self.frames):
                    self.i += 1
                    self.open(self.i)
            elif k == ord("p"):
                self.save()
                if self.i > 0:
                    self.i -= 1
                    self.open(self.i)
            elif k == ord("u") and self.history:
                self.boxes = self.history.pop()
            elif k == ord("h"):
                self.show = not self.show
            elif k in (ord("+"), ord("=")):
                self.zoom = min(4.0, self.zoom * 1.25)
                self.clamp_view()
            elif k == ord("-"):
                self.zoom = max(1.0, self.zoom / 1.25)
                self.clamp_view()
            elif k in (ord("w"), ord("a"), ord("s"), ord("d")):
                step = VIEW_W // 3
                self.ox += {ord("a"): -step, ord("d"): step}.get(k, 0)
                self.oy += {ord("w"): -step, ord("s"): step}.get(k, 0)
                self.clamp_view()
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                self.save()
                break
        cv2.destroyAllWindows()


def main() -> int:
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "annotations" / "detection"
    if not (folder / "frames.csv").exists():
        print(f"{folder / 'frames.csv'} not found; run experiments/t2_video_eval.py export first", file=sys.stderr)
        return 1
    Annotator(folder.resolve()).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
