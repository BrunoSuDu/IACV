# Assignment 4 — Traffic Analytics from Drone Footage of a Roundabout

Detect and track vehicles in drone videos of roundabouts and extract per-gate entry/exit
counts, trajectories with entry/exit gates and travel time, and the average waiting time at
each entry. The pipeline is online (each frame uses only the current and past frames) so it
can run on a live stream.

Planned pipeline:
`Video frame → stabilisation (register to scene reference frame) → vehicle detection → multi-object tracking → gate/zone events in reference coordinates → counts, origin–destination matrix, travel and waiting times → overlays and reports`

Status: Task 1 (scene configuration and stabilisation) and Task 2 (vehicle detection) are
done. Tasks 3–7 follow.

---

## 1. Environment and Installation

- Windows 11, PowerShell, Python 3.11, virtual environment in `.venv`.
- Tested on an NVIDIA GeForce RTX 3070 Ti Laptop GPU (8 GB), PyTorch `2.14.0+cu130`.

From the project root (`MiniProject/`):

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt --index-strategy unsafe-best-match
```

Without `uv`: `python -m venv .venv` then `.venv\Scripts\python.exe -m pip install -r requirements.txt`.
For CPU-only use, follow the comment in [requirements.txt](requirements.txt).

Run the unit tests:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests
```

---

## 2. Data

Nothing under `data/` is committed.

| Data | Source | Local path |
| --- | --- | --- |
| Course drone videos (`video_000` … `video_013`, some with `_crop`/`_flip` variants) | Course SharePoint folder (link in the assignment brief) | `data/videos/` |
| RAIVD — Roundabout Aerial Images for Vehicle Detection | [Zenodo record 6407460](https://zenodo.org/records/6407460): `data.csv`, `roundabouts.csv`, `original.tar.xz` (the `aug_*` archives are not used) | `data/datasets/RAIVD/` |

Extract RAIVD with `tar -xJf original.tar.xz` inside `data/datasets/RAIVD/`; this gives
`original/imgs/` (15,474 images, 1920×1080) and `original/annotations/` (Pascal VOC XML with
a single `vehicle` class). Per-class labels (car, truck, bus, cycle) come from `data.csv`,
which also lists the augmented copies; only rows under `original/` are used.

Derived data (re-created by the scripts, not committed):

| Path | Created by |
| --- | --- |
| `data/datasets/raivd_yolo/` (YOLO-format RAIVD split by roundabout, 3.8 GB) | `tools/prepare_raivd.py` |
| `data/annotation_frames/` (video frames for manual labelling) | `experiments/t2_video_eval.py export` |
| `models/yolo26s.pt`, `yolo26n.pt`, `yolo11s.pt` (COCO checkpoints) | downloaded by Ultralytics from its GitHub release on first use |
| `models/yolo26s_960.pt` (fine-tuned detector), `models/train/` (training runs) | `experiments/t2_train.py` |

---

## 3. Task 1 — Scene Configuration and Stabilisation

A scene is a TOML file in [configs/scenes/](configs/scenes/) plus the reference frame it was
drawn on. All geometry is in reference-frame pixels (x right, y down, origin top-left); time
is `frame_index / fps` (all supplied videos have a constant frame rate).

| Field | Meaning |
| --- | --- |
| `video.segments` | Continuous shots `[start, end)`; intro, transition and end-card frames are excluded |
| `video.reference_frame`, `reference_image` | Frame the geometry was drawn on |
| `video.traffic` | `left` (clockwise circulation) or `right` |
| `stabilization` | Registration settings (see below) |
| `scale.meters_per_pixel` | Metric scale for speeds |
| `ring` | Circulatory carriageway (annulus: centre, inner and outer radius) |
| `roi.polygon` | Roads of the roundabout and its arms; detections outside are discarded |
| `gates[].entry_line` | Give-way line across the entry lanes |
| `gates[].exit_line` | Line across the exit lanes just outside the ring |
| `gates[].queue` | Entry approach upstream of the give-way line (waiting time) |

Crossing directions are not stored: "towards the ring" is the side of each line that
contains the ring centre. Loading a scene checks that every queue zone lies on the other
side of its entry line and inside the ROI.

**Shots.** Several supplied videos are edited compilations: a dark intro, hard cuts between
separate shots, and an end card. Cuts are found from the mean absolute difference between
consecutive 160×90 grey thumbnails (on video_002, drone motion changes them by a median of
0.25 grey levels and cuts by more than 100; threshold 20) and dark frames are dropped. On video_002 this
gives the same cuts as `ffmpeg`'s scene detector. Each shot is processed as an independent
sequence: tracks and timings never span a cut.

**Stabilisation.** The drone drifts during each video, so gate lines fixed in pixel
coordinates would slide over the road. Each frame is registered to the reference frame
(ORB features on a downscaled grey image, ratio-test matching, RANSAC similarity transform)
and all gate logic runs in reference coordinates. Registration uses only the current frame
and the stored reference, so it is causal. It runs every 15th frame and the transform is
held in between; a failed registration is retried on the next frame.

Commands:

```powershell
# Export the reference frame (first run) and draw the scene geometry on it
.venv\Scripts\python.exe tools\render_scene.py configs\scenes\video_002.toml
# Characterise every video: format, lead-in, brightness, camera drift
.venv\Scripts\python.exe experiments\t1_inspect_videos.py
# Drift, stabilisation residual, hold error and latency for one scene
.venv\Scripts\python.exe experiments\t1_stabilization.py configs\scenes\video_002.toml
# Before/after overlay around one gate
.venv\Scripts\python.exe experiments\t1_overlay_check.py configs\scenes\video_002.toml --gate R
```

Outputs go to `results/T1/`.

### Results

**All videos** ([results/T1/videos.csv](results/T1/videos.csv)). The four long videos are the
only ones long enough for traffic statistics; the short clips (11–60 s) cover other
conditions for detection: night (`video_007`, 50 fps), high altitude with tiny vehicles
(`video_004`), dense traffic (`video_005`, `video_009` at 4K), a multi-roundabout junction
(`video_013`). `_crop`/`_Crop`/`_flip` files are trimmed, cropped or rotated copies of the
same footage.

| Video | Resolution, fps | Shots used (length) | Max drift (px) | Rotation range |
| --- | --- | --- | --- | --- |
| video_002 | 1920×1080, 29.97 | 3 (5.3, 4.5, 2.0 min) | 38 | 2.2° |
| video_003 | 1920×1080, 29.97 | 3 (9.1 min, 1.2 s, 1.9 min; the 1.2 s shot is not yet inspected) | 53 | 1.7° |
| video_006 | 1920×1080, 29.97 | 1 (19.7 min) | 110 | 1.3° (scale up to 1.028) |
| video_012 | 1920×1080, 23.976 | 2 (1.5, 3.1 min) | 160 | 9.0° (scale 0.96–1.07) |

Drift is measured against a frame near the start of the first shot, at a 3×3 grid of
points; for videos with several shots it includes any change of viewpoint at the cuts.

**Stabilisation on video_002** ([results/T1/video_002_stabilization.json](results/T1/video_002_stabilization.json),
[figure](results/T1/video_002_drift.png)). Offsets are the largest displacement over the
eight gate-line end points, sampled every 2 s over the three shots (355 frames). The
residual after stabilisation is measured independently, with SIFT between the stabilised
frame and the reference. A car is about 60 px long.

| | median | p95 | max |
| --- | --- | --- | --- |
| No stabilisation | 20.0 px | 32.1 px | 38.0 px |
| Similarity (4 DoF), 960 px | 1.4 px | 2.8 px | 4.3 px |
| Homography (8 DoF), 960 px | 1.2 px | 11.9 px | 51.6 px |

The homography is marginally better on typical frames but occasionally gives a badly wrong
fit (p95 11.9 px, max 51.6 px). The view is nadir and the ground nearly planar, so a
similarity transform has enough freedom and is far more robust.

Cost (CPU, 900 consecutive frames) and registration success (the 355 sampled frames):

| Setting | ms per registration (median) | Registration success |
| --- | --- | --- |
| Similarity, 640 px, 1500 features | 16.5 | 81% |
| Similarity, 960 px, 3000 features (**used**) | 42.4 | 100% |
| Similarity, 1280 px, 4000 features | 68.8 | 100% |

| Interval (frames) | 1 | 5 | 15 | 30 |
| --- | --- | --- | --- | --- |
| Gate error from holding the transform, median / p95 (px) | 0.85 / 1.95 | 0.85 / 1.99 | 1.00 / 2.04 | 1.23 / 2.35 |

Registering every frame would take 42 ms, more than the 33 ms frame period. The camera
moves slowly, so holding the transform for 15 frames (0.5 s) adds only 0.15 px median error
while the average cost falls to about 3 ms per frame.

---

## 4. Task 2 — Vehicle Detection

**Detector.** YOLO26-s (Ultralytics), COCO-pretrained and fine-tuned on RAIVD to one class,
`vehicle`, at 960 px input. Wrapper: [src/roundabout/detect.py](src/roundabout/detect.py)
(returns numpy boxes and per-call timings; a COCO model is reduced to its vehicle classes
with class-agnostic NMS).

Why these choices:

- **One-stage real-time detector.** The pipeline must keep up with 30 fps video on one GPU
  next to stabilisation and tracking. Two-stage detectors (Faster R-CNN) or transformer
  detectors at this resolution cost several times more per frame for no need here: the
  vehicles are well separated, top-down and of nearly constant size within a video.
- **Axis-aligned boxes.** Oriented boxes (DOTA-style OBB) fit diagonal vehicles more tightly,
  but the tracker and the gate logic only use the box centre, and RAIVD is labelled with
  axis-aligned boxes.
- **Fine-tuning is necessary.** COCO contains almost no nadir views; the COCO model finds
  at most 16% of the vehicles at its default threshold (table below) and almost none on
  video_002 (0.2–0.5 boxes per frame against about 20 vehicles).
- **RAIVD as training data** (rather than VisDrone, suggested in the brief): it shows
  roundabouts from a nadir drone at 100–120 m, with vehicles of about 54 px in 1920×1080
  frames, close to the ~63 px of video_002. VisDrone is mostly oblique, low-altitude city
  footage with pedestrians, a larger domain gap for this task.
- **YOLO26 rather than YOLO11.** Zero-shot on the held-out RAIVD roundabouts, YOLO26-s beats
  YOLO11-s at every input size (AP50 0.56 vs 0.42 at 1280 px), and its head is NMS-free, so
  box decoding does not grow with the number of vehicles. Only YOLO26 was fine-tuned.
  The small model was kept over the nano one because on this GPU both take the same time
  per frame (table below).
- **One class.** The analytics only count vehicles; 96% of RAIVD boxes are cars, so
  separate truck/bus/cycle classes would be poorly learnt and would only add class flicker
  to the tracker.

**Data split.** RAIVD frames of one scene are near-duplicates, so the split is by physical
roundabout ([tools/prepare_raivd.py](tools/prepare_raivd.py)): train on roundabouts 1, 3, 4, 5, 6
(5,803 images, every 2nd frame), validate on 8 (672 images), test on 2 and 7 (2,550 images,
7,320 vehicles). Roundabout 7 is a standard 120 m view with cars, vans, trucks and buses;
roundabout 2 is the only zoomed sequence (effective 60 m, vehicles about twice as large, hard
shadows). Test roundabouts were never used for any choice.

**Training** ([experiments/t2_train.py](experiments/t2_train.py)): 30 epochs, batch 8
(16 does not fit in 8 GB at 960 px), Ultralytics defaults plus vertical flips. In a nadir
view all flips are valid, and the horizontal flip turns RAIVD's right-hand traffic into the
left-hand traffic of the UK videos. No rotation augmentation: rotating an axis-aligned box
inflates it. 1.2 h on the RTX 3070 Ti Laptop.

The final weights are those of the last epoch, with no early stopping. RAIVD labels are
incomplete: parked vehicles, vehicles cut by the image border and even a bus are sometimes
unlabelled ([figure](results/T2/raivd_val_unlabelled_vehicles.jpg)). A detector that finds
them scores "false positives". In a first run with early stopping, the validation mAP50
swung between 0.52 and 0.93 from one epoch to the next while the training losses fell
smoothly ([log](results/T2/train/aborted_patience10_results.csv)). Selecting on that signal
would favour models that miss parked vehicles, so validation only draws the curves
([results/T2/train/yolo26s_960/](results/T2/train/yolo26s_960/)).

Commands:

```powershell
.venv\Scripts\python.exe tools\prepare_raivd.py
.venv\Scripts\python.exe experiments\t2_train.py --model yolo26s --imgsz 960 --epochs 30
# Held-out RAIVD roundabouts, overall and per roundabout
.venv\Scripts\python.exe experiments\t2_eval_raivd.py --weights models\yolo26s_960.pt --imgsz 640 960 1280
# Per-frame latency on 1920x1080 video frames (batch 1)
.venv\Scripts\python.exe experiments\t2_speed.py --weights models\yolo26s_960.pt --imgsz 640 960 1280
# One frame per course video, COCO model next to the fine-tuned one
.venv\Scripts\python.exe experiments\t2_scenarios.py --models models\yolo26s.pt@1280 models\yolo26s_960.pt@960
# Detections for every frame of a scene (cache for the tracker) and a rendered clip
.venv\Scripts\python.exe tools\detect_video.py configs\scenes\video_002.toml --weights models\yolo26s_960.pt --render 0:600
```

Metrics ([src/roundabout/det_eval.py](src/roundabout/det_eval.py), unit-tested): COCO-style
AP at IoU 0.5 and averaged over 0.5:0.95 (101-point interpolation, confidence-ordered greedy
matching); precision P and recall R at confidence 0.25 and IoU 0.5; count error per image at
confidence 0.25. Implemented here, not taken from a library, so that RAIVD, the course-video
frames and any subset are scored by the same code.

### Results

**Held-out RAIVD roundabouts** ([results/T2/raivd_eval.csv](results/T2/raivd_eval.csv)),
2,550 images, 7,320 vehicles:

| Model | Input | AP50 | AP50:95 | P | R |
| --- | --- | --- | --- | --- | --- |
| YOLO11-s, COCO | 1280 | 0.425 | 0.233 | 0.842 | 0.178 |
| YOLO26-s, COCO | 1280 | 0.560 | 0.307 | 0.891 | 0.158 |
| YOLO26-s, fine-tuned | 640 | 0.982 | 0.736 | 0.965 | 0.975 |
| YOLO26-s, fine-tuned (**used**) | 960 | 0.982 | 0.757 | 0.923 | 0.982 |
| YOLO26-s, fine-tuned | 1280 | 0.972 | 0.762 | 0.721 | 0.979 |

Per scenario (fine-tuned model):

| Test roundabout | Input | AP50 | AP50:95 | P | R |
| --- | --- | --- | --- | --- | --- |
| 7: standard 120 m view (6,577 vehicles) | 640 / 960 / 1280 | 0.986 / 0.985 / 0.981 | 0.735 / 0.758 / 0.772 | 0.969 / 0.952 / 0.887 | 0.979 / 0.985 / 0.985 |
| 2: zoomed, 60 m, hard shadows (743 vehicles) | 640 / 960 / 1280 | 0.952 / 0.948 / 0.851 | 0.756 / 0.753 / 0.655 | 0.926 / 0.726 / 0.263 | 0.942 / 0.950 / 0.934 |

Because RAIVD leaves some real vehicles unlabelled, P is a lower bound.

The input size should be chosen per video. What matters is the size of a vehicle at the network
input relative to training (about 25–30 px). When the frame is enlarged too much, zebra
crossings and other painted stripes reach that size and become false positives. On the zoomed
roundabout 2, P falls from 0.93 at 640 px to 0.26 at 1280 px
([figure](results/T2/raivd_rb2_scale_640_vs_1280.jpg)). The input size is therefore a
per-scene setting. For video_002 (cars about 63 px in the frame, about 31 px at 960) it is
960: on RAIVD it has the recall of 640 with better localisation, and on the labelled
video_002 frames below it finds more vehicles than 640 with fewer false boxes, for 0.8 ms more per
frame.

**Latency** ([results/T2/speed.csv](results/T2/speed.csv)): 300 consecutive 1920×1080
frames of video_002, batch 1, FP16 on the RTX 3070 Ti Laptop. "pre" is letterbox resize and
upload, "post" is box decoding.

| Model | Input | pre | network | post | total (p95) | FPS |
| --- | --- | --- | --- | --- | --- | --- |
| YOLO26-s fine-tuned | 640 | 1.0 | 6.4 | 1.0 | 8.9 ms (11.3) | 112 |
| YOLO26-s fine-tuned (**used**) | 960 | 1.7 | 6.4 | 1.0 | 9.7 ms (12.1) | 103 |
| YOLO26-s fine-tuned | 1280 | 3.8 | 7.9 | 1.3 | 13.7 ms (18.8) | 73 |
| YOLO26-n (COCO weights, same timing as fine-tuned) | 960 | 1.7 | 6.6 | 0.7 | 9.2 ms (12.5) | 108 |
| YOLO26-s fine-tuned, CPU only | 640 / 960 | | | | 62 / 108 ms | 16 / 9 |

At batch 1 the network time is the same for the nano and small models and for 640 and
960 px inputs. The GPU is limited by kernel-launch overhead, not by arithmetic, so the more
accurate model costs nothing extra. Detection plus stabilisation (about 3 ms per frame)
uses about 13 ms of the 33 ms frame period.

**Course videos, one frame each** ([results/T2/scenarios/](results/T2/scenarios/), COCO model
at 1280 px on the left, fine-tuned model at 960 px on the right):

| Video | Condition | Observation |
| --- | --- | --- |
| 002 | UK, overcast (frame 4954) / sunny with long hard shadows (frame 18500) | COCO: 0 vehicles in both. Fine-tuned, overcast: all moving and most parked vehicles (20 boxes). Sunny: all 10 vehicles on the roads, including the ones inside tree shadows (10 boxes); the cars parked in the driveways at the bottom are missed, and the truck's box covers only the cab, not its flatbed trailer |
| 004 | high altitude, cars about 20 px | 12 boxes: all moving vehicles and most parked ones; one parked car missed, one box in an empty car park |
| 009 | 4K portrait, cars about 600 px | 10 of 11 found after the 4× downscale; the one missed is cut by the border |
| 013 | multi-roundabout junction | 29 boxes for both models: the COCO model also works on this footage; the fine-tuned model misses a red van that the COCO model finds |
| 012 | close-up, no vehicles in the frame | one zebra crossing detected (enlarged painted stripes, see above) |
| 007 | night | fails: the four cars with headlights are missed, and the 6 boxes are on zebra crossings and painted triangles. Gamma correction, CLAHE and grey-scale input do not help. RAIVD has no night images; fixing this needs night training data (e.g. the night sequences of VisDrone or UAVDT) |

**Course videos, quantitative.** Fourteen frames from ten conditions (002 overcast and sunny,
003, 006, 012, 004, 005, 007 night, 009, 013) were exported with pre-labels from the
fine-tuned detector and corrected by hand with [tools/annotate.py](tools/annotate.py);
the labels are in [annotations/detection/](annotations/detection/). Scoring:

```powershell
.venv\Scripts\python.exe experiments\t2_video_eval.py score --models models\yolo26s.pt@1280 models\yolo26s_960.pt@640 models\yolo26s_960.pt@960 models\yolo26s_960.pt@1280
```

Results ([results/T2/video_eval.csv](results/T2/video_eval.csv)): 182 labelled vehicles,
179 of them in the 12 daytime frames and 3 in the 2 night frames. P, R and the count error
are at confidence 0.25 and IoU 0.5; the count error is the mean absolute difference per
frame between the number of boxes and the number of labelled vehicles (about 15 per frame).

| Model | Input | Day AP50 | Day P | Day R | Day false boxes | Day count error | video_002: found / 65 (false boxes) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| YOLO26-s, COCO | 1280 | 0.736 | 0.965 | 0.464 | 3 | 7.8 | 2 (0) |
| YOLO26-s, fine-tuned | 640 | 0.937 | 0.925 | 0.894 | 13 | 1.0 | 55 (10) |
| YOLO26-s, fine-tuned (**used**) | 960 | 0.963 | 0.954 | 0.933 | 8 | 1.0 | 58 (3) |
| YOLO26-s, fine-tuned | 1280 | 0.981 | 0.896 | 0.967 | 20 | 1.7 | 62 (5) |

- The COCO model finds 2 of the 65 vehicles in video_002 and none in 004; its 46% daytime
  recall comes from 003, 005, 006, 009 and 013.
- At 960 px all 7 misses on video_002 are vehicles parked off the carriageway (one car in a
  garden, missed in all four frames, and cars in yards and a car park); every vehicle on the
  roads is found. Such vehicles never cross a gate. The other daytime misses are a car on a
  road in 003, a car parked in a driveway in 004, a car cut by the image border in 009, and a
  red van and a grey car in 013.
- The 8 daytime false boxes at 960 px are painted markings (two zebra crossings, a painted
  island, a kerb island in a car park), a pedestrian, a grey box in a field (two frames) and
  the trailer of a camper van, detected apart from the van. The label covers van and
  trailer as one vehicle; the tracker and counter must not count the trailer twice.
- 1280 px finds 4 more of the parked vehicles on video_002 but makes 12 more false boxes on
  the daytime frames (mostly zebra crossings and other road marks, plus a manhole cover,
  wheelie bins, part of a roof and a duplicate box) and costs 4 ms more
  per frame. 640 px misses more and makes more false boxes. 960 px stays.
- Night: the 960 px model finds 1 of the 3 cars and makes 6 false boxes on road studs and
  zebra crossings, which confirms the failure described above.
- Pre-label bias: 167 of the 182 final boxes are pre-labels of the 960 px model left
  unchanged, so its true positives match the labels with a median IoU of 1.0. AP at IoU
  0.75 and above would compare the other models against the 960 px model's own boxes, so
  it is not used (daytime AP50:95 in the CSV is 0.95 for 960 px against 0.78 and 0.87 for 640
  and 1280 px for this reason). At IoU 0.5 the effect is small, but borderline objects kept from
  the pre-labels may still favour the 960 px model slightly.

---

## 5. Project Layout

```
configs/scenes/       scene configurations and their reference frames
src/roundabout/       library code (video I/O, stabilisation, scene geometry, detection, metrics, drawing)
tools/                dataset preparation, detection over a video, annotation, rendering
experiments/          scripts that produce the numbers and figures in the report
annotations/          manual labels (committed)
tests/                unit tests
results/              metrics, tables and figures (large outputs are not committed)
models/               checkpoints and training runs (not committed)
data/                 videos and datasets (not committed)
```
