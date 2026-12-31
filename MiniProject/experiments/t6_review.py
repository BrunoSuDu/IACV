"""Visual audit of selected discrepancies. No manual or system records are changed."""

from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from roundabout.scene import load_scene
from roundabout.stabilize import Stabilizer

OUT = ROOT / "results/T6"


def sheet(rows, path):
    """Align the raw views to the same road markings as the annotation tool."""
    strips = []
    for name, seg, title, frames, centre, gate in rows:
        scene = load_scene(ROOT / f"configs/scenes/{name}.toml")
        stab = Stabilizer(
            scene.load_reference(), **{k: v for k, v in scene.stabilization.items() if k != "enabled"}
        )
        first = scene.segments[seg][0]
        x, y = centre
        cap = cv2.VideoCapture(str(scene.video_path))
        tiles = []
        try:
            for f in frames:
                base = f - (f - first) % stab.interval
                cap.set(cv2.CAP_PROP_POS_FRAMES, base)
                ok, img = cap.read()
                if not ok:
                    raise IOError(base)
                H, _, _ = stab.register(img)
                if H is None:
                    raise ValueError(f"registration failed at {base}")
                for _ in range(f - base):
                    ok, img = cap.read()
                    if not ok:
                        raise IOError(f)
                shift = np.array([[1.0, 0, 180 - x], [0, 1.0, 96 - y], [0, 0, 1.0]])
                tile = cv2.warpPerspective(img, shift @ H, (360, 192))
                if gate:
                    g, kind = gate.split()
                    line = getattr(scene.gate(g), kind + "_line")
                    ends = (line + [180 - x, 96 - y]).astype(np.int32)
                    cv2.line(tile, *ends, (0, 242, 255), 1, cv2.LINE_AA)
                else:
                    # Identical vertical references in each crop help compare displacement.
                    for u in range(20, 360, 40):
                        cv2.line(tile, (u, 34), (u, 190), (235, 220, 40), 1, cv2.LINE_AA)
                cv2.rectangle(tile, (0, 0), (89, 25), (38, 27, 21), -1)
                cv2.putText(tile, f"f{f}", (7, 18), 0, 0.54, (240, 240, 240), 1, cv2.LINE_AA)
                tiles.append(tile)
        finally:
            cap.release()
        header = np.full((36, 1080, 3), (46, 34, 20), np.uint8)
        cv2.putText(
            header, f"{name} / {seg}     {title}", (9, 24), 0, 0.61, (255, 255, 255), 1, cv2.LINE_AA
        )
        strips.extend([header, np.hstack(tiles)])
    if not cv2.imwrite(str(path), np.vstack(strips), [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise IOError(path)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    sheet(
        [
            (
                "video_002",
                0,
                "Manual #58 and #60   |   T entry, two lanes",
                [5969, 5974, 5979],
                (1070, 339),
                "T entry",
            ),
            (
                "video_002",
                0,
                "Track 168   |   T entry, last annotated frame 6595",
                [6593, 6595, 6597],
                (1095, 353),
                "T entry",
            ),
            (
                "video_002",
                2,
                "Manual #52   |   L entry, manual frame 18631",
                [18597, 18631, 18660],
                (692, 450),
                "L entry",
            ),
            (
                "video_002",
                2,
                "Manual #52   |   R exit, track 490 near 18828, manual frame 18858",
                [18828, 18843, 18858],
                (1302, 549),
                "R exit",
            ),
        ],
        OUT / "crossing_review.jpg",
    )
    sheet(
        [
            (
                "video_002",
                2,
                "Manual #61   |   L, manual wait starts at 19855",
                [19840, 19855, 19915],
                (465, 528),
                None,
            ),
            (
                "video_002",
                0,
                "Manual #31   |   B, system wait starts at 4790 near the bottom edge",
                [4775, 4790, 4850],
                (850, 985),
                None,
            ),
            (
                "video_003",
                0,
                "Manual #22   |   T, manual wait starts at 7610",
                [7595, 7610, 7670],
                (340, 96),
                None,
            ),
        ],
        OUT / "wait_review.jpg",
    )
