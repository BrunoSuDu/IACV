# Assignment 4 — Traffic Analytics from Drone Footage of a Roundabout

Detect and track vehicles in drone videos of roundabouts and extract per-gate entry/exit
counts, trajectories with entry/exit gates and travel time, and the average waiting time at
each entry. The integrated pipeline processes frames in order and uses a static scene reference.

Pipeline:
`Video frame → stabilisation (register to scene reference frame) → vehicle detection → multi-object tracking → gate/zone events in reference coordinates → counts, origin–destination matrix, travel and waiting times → overlays and reports`

Status: Tasks 1–5 and the integrated pipeline are implemented and were run on two
roundabouts. Section 8 evaluates 223 manually logged passages in three clips. The
largest discrepancies concern whether slow-moving vehicles had started waiting.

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
while the average cost falls to about 3 ms per frame. These times need the OpenCV threads,
which importing Ultralytics switches off (Section 9).

---

## 4. Task 2 — Vehicle Detection

**Detector.** YOLO26-s (Ultralytics), COCO-pretrained and fine-tuned on RAIVD to one class,
`vehicle`. It was trained at 960 px; video_002 is processed at 1280 px. Wrapper: [src/roundabout/detect.py](src/roundabout/detect.py)
(returns numpy boxes and per-call timings; a COCO model is reduced to its vehicle classes
with class-agnostic NMS).

Why these choices:

- **One-stage real-time detector.** The pipeline must keep up with 30 fps video on one GPU
  next to stabilisation and tracking. Two-stage detectors (Faster R-CNN) or transformer
  detectors at this resolution cost several times more per frame for no need here: the
  vehicles are well separated, top-down and of nearly constant size within a video.
- **Axis-aligned boxes.** The tracker uses box overlap and gate crossings use centres.
  RAIVD provides horizontal labels. The oriented-box comparison below tests whether
  aerial pretraining can reduce misses without fine-tuning.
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
.venv\Scripts\python.exe tools\detect_video.py configs\scenes\video_002.toml --render 0:600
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
per-scene setting (`[detection] imgsz` in the scene file). For video_002 it is 1280. RAIVD and the
labelled frames below favour 960, but tracking the whole video showed that 960 px loses cars
waiting at the give-way lines for seconds, and those are the vehicles the waiting time depends on
(Section 5). False boxes outside the ROI are removed before tracking.

**Latency** ([results/T2/speed.csv](results/T2/speed.csv)): 300 consecutive 1920×1080
frames of video_002, batch 1, FP16 on the RTX 3070 Ti Laptop. "pre" is letterbox resize and
upload, "post" is box decoding.

| Model | Input | pre | network | post | total (p95) | FPS |
| --- | --- | --- | --- | --- | --- | --- |
| YOLO26-s fine-tuned | 640 | 1.0 | 6.4 | 1.0 | 8.9 ms (11.3) | 112 |
| YOLO26-s fine-tuned | 960 | 1.7 | 6.4 | 1.0 | 9.7 ms (12.1) | 103 |
| YOLO26-s fine-tuned (**used for video_002**) | 1280 | 3.8 | 7.9 | 1.3 | 13.7 ms (18.8) | 73 |
| YOLO26-n (COCO weights, same timing as fine-tuned) | 960 | 1.7 | 6.6 | 0.7 | 9.2 ms (12.5) | 108 |
| YOLO26-s fine-tuned, CPU only | 640 / 960 | | | | 62 / 108 ms | 16 / 9 |

At batch 1 the network time is the same for the nano and small models and for 640 and
960 px inputs. The GPU is limited by kernel-launch overhead, not by arithmetic, so the more
accurate model costs nothing extra. At 1280 px, detection plus stabilisation (about 3 ms per
frame) adds up to about 17 ms of the 33 ms frame period, each measured on its own.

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
| YOLO26-s, fine-tuned | 960 | 0.963 | 0.954 | 0.933 | 8 | 1.0 | 58 (3) |
| YOLO26-s, fine-tuned (**used for video_002**) | 1280 | 0.981 | 0.896 | 0.967 | 20 | 1.7 | 62 (5) |

- The COCO model finds 2 of the 65 vehicles in video_002 and none in 004; its 46% daytime
  recall comes from 003, 005, 006, 009 and 013.
- At 960 px all 7 misses on video_002 are vehicles parked off the carriageway (one car in a
  garden, missed in all four frames, and cars in yards and a car park); in these four
  frames every vehicle on the roads is found. Such parked vehicles never cross a gate. The other daytime misses are a car on a
  road in 003, a car parked in a driveway in 004, a car cut by the image border in 009, and a
  red van and a grey car in 013.
- The 8 daytime false boxes at 960 px are painted markings (two zebra crossings, a painted
  island, a kerb island in a car park), a pedestrian, a grey box in a field (two frames) and
  the trailer of a camper van, detected apart from the van. The label covers van and
  trailer as one vehicle; the tracker and counter must not count the trailer twice.
- 1280 px finds 4 more of the parked vehicles on video_002 but makes 12 more false boxes on
  the daytime frames (mostly zebra crossings and other road marks, plus a manhole cover,
  wheelie bins, part of a roof and a duplicate box) and costs 4 ms more
  per frame. 640 px misses more and makes more false boxes.
- These frames alone would favour 960 px. They are too few to show its main weakness, which
  only appeared when the whole video was tracked: cars standing at a give-way line are missed for
  seconds (Section 5). Inside the ROI of video_002 both sizes find all 48 labelled vehicles of the
  four frames, with 1 false box at 960 px and 2 at 1280 px.
- Night: the 960 px model finds 1 of the 3 cars and makes 6 false boxes on road studs and
  zebra crossings, which confirms the failure described above.
- Pre-label bias: 167 of the 182 final boxes are pre-labels of the 960 px model left
  unchanged, so its true positives match the labels with a median IoU of 1.0. AP at IoU
  0.75 and above would compare the other models against the 960 px model's own boxes, so
  it is not used (daytime AP50:95 in the CSV is 0.95 for 960 px against 0.78 and 0.87 for 640
  and 1280 px for this reason). At IoU 0.5 the effect is small, but borderline objects kept from
  the pre-labels may still favour the 960 px model slightly.

---

### Oriented-box comparison (DOTAv1)

An aerial detector might transfer better than COCO without roundabout-specific training.
We tested [YOLO26s-OBB](https://docs.ultralytics.com/tasks/obb/) using the official
[DOTAv1 checkpoint](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-obb.pt).
The loader keeps only large and small vehicles (9 and 10 in this checkpoint), preserves
the four corners for drawing and clips their horizontal envelope to the image for scoring.
An oriented rectangle identifies an axis with a 180-degree ambiguity. Displacement still
determines the direction of travel. RAIVD and the manual frames provide only horizontal
boxes, so these results measure horizontal localization. They cannot establish rotated
IoU, heading quality or the effect of orientation alone. Pretraining and class definitions
also differ. The OBB model received no RAIVD fine-tuning.

Run from MiniProject after preparing the test data and frame images above. Put the official
checkpoint in `models/`. All four commands write separate [OBB results](results/T2/obb/).

```powershell
.venv\Scripts\python.exe experiments/t2_video_eval.py score --models models/yolo26s-obb.pt@640 models/yolo26s-obb.pt@960 models/yolo26s-obb.pt@1280 models/yolo26s.pt@1280 models/yolo26s_960.pt@1280 --out results/T2/obb/video_eval.csv
.venv\Scripts\python.exe experiments/t2_scenarios.py --models models/yolo26s-obb.pt@1280 models/yolo26s_960.pt@1280 --out results/T2/obb/scenarios
.venv\Scripts\python.exe experiments/t2_speed.py --weights models/yolo26s-obb.pt models/yolo26s_960.pt --imgsz 640 960 1280 --out results/T2/obb/speed.csv
.venv\Scripts\python.exe experiments/t2_eval_raivd.py --weights models/yolo26s-obb.pt --imgsz 640 960 1280 --batch 8 --out results/T2/obb/raivd_eval.csv
```

[Course frames](results/T2/obb/video_eval.csv), all 14 frames including night, 182 vehicles.
The same scorer uses confidence 0.001 for AP and 0.25 for operating-point metrics, IoU 0.5.
Count MAE measures the absolute count difference per image and can hide cancelling errors.

| Model | Input | AP50 | P | R | Count MAE | video_002 TP / 65 | video_002 FP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| COCO | 1280 | .728 | .965 | .456 | 6.86 | 2 | 0 |
| OBB | 640 | .904 | .958 | .753 | 2.93 | 57 | 5 |
| OBB | 960 | .962 | .975 | .846 | 1.71 | 59 | 3 |
| OBB | 1280 | .921 | 1.000 | .824 | 2.29 | 60 | 0 |
| RAIVD fine-tuned | 1280 | .968 | .837 | .956 | 2.29 | 62 | 5 |

[RAIVD test](results/T2/obb/raivd_eval.csv), 2,550 images, 7,320 labelled vehicles.
The comparison rows come from the [original runs](results/T2/raivd_eval.csv).

| Model | Input | AP50 | AP50:95 | P | R | Count MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| COCO | 1280 | .560 | .307 | .891 | .158 | 2.379 |
| OBB | 640 | .949 | .632 | .894 | .900 | .477 |
| OBB | 960 | .949 | .642 | .980 | .903 | .292 |
| OBB | 1280 | .927 | .616 | .981 | .853 | .419 |
| RAIVD fine-tuned | 960 | .983 | .757 | .923 | .982 | .247 |
| RAIVD fine-tuned | 1280 | .972 | .763 | .721 | .979 | 1.061 |

In the [sunny example](results/T2/obb/scenarios/video_002_sunny.jpg), both detectors
produce 11 boxes. The left panel fits diagonal cars tightly but misses the long flatbed
on the L approach. The right panel detects its cab. See also the
[overcast example](results/T2/obb/scenarios/video_002.jpg) and
[13 example counts](results/T2/obb/scenarios/summary.csv).
At 1280, OBB finds one of three labelled night vehicles. The fine-tuned model retains the
highest recall on both test sets. We keep it for tracking because missed stationary
vehicles can truncate a wait. No OBB tracking comparison has been made.

[Detector-only timings](results/T2/obb/speed.csv) use the same 300 predecoded frames,
batch 1 and FP16. At 1280 the first run took 16.19 ms/frame for OBB and 13.43 ms/frame
for the fine-tuned model. The OBB 640 and 960 runs took 36.95 and 32.34 ms/frame with
p95 of 87.75 and 61.17 ms. These timings are sensitive to runtime conditions.
Repeating in [reverse input-size order](results/T2/obb/speed_reverse.csv) gave 39.95,
32.95 and 30.58 ms/frame for OBB at 1280, 960 and 640. The fine-tuned detector took
32.63, 28.53 and 28.44 ms/frame. At 1280 the OBB model was slower in both runs.
The large shifts between runs make a precise speed ratio unreliable.

```powershell
.venv\Scripts\python.exe experiments/t2_speed.py --weights models/yolo26s-obb.pt models/yolo26s_960.pt --imgsz 1280 960 640 --out results/T2/obb/speed_reverse.csv
```


---

## 5. Task 3 — Multi-Object Tracking

**Tracker.** Online, causal ByteTrack implemented from scratch in
[src/roundabout/track.py](src/roundabout/track.py): motion-only tracking-by-detection, no
appearance model, with one change to the paper (lost tracks may also use low-score boxes, see
below). The same class provides a SORT baseline (`mode="sort"`), and an adapter around
Ultralytics `BYTETracker` is used only as a cross-check. Drawing helpers are in
[src/roundabout/track_viz.py](src/roundabout/track_viz.py).

**Why these choices**

- **Motion-only, two-stage IoU association (ByteTrack).** At 30 fps the box of a moving vehicle
  overlaps its own box of the previous frame with a median IoU of 0.875 (1st percentile 0.77;
  [motion_stats.json](results/T3/motion_stats.json)), so IoU alone identifies it almost always.
  The low-score stage keeps vehicles whose confidence drops in shadows or on lane arrows:
  7,625 boxes below 0.5 were used, in 331 of the 559 tracks.
- **Why not SORT.** It ignores boxes below 0.5. On the same detections it gives 653 tracks
  instead of 559 and 39 fragmentation candidates instead of 3.
- **Why not DeepSORT (ReID).** From above, vehicles are about 60 px long and many look alike, so
  appearance is a weak cue, and it costs one more network per frame. The breaks that remain are
  missing detections of 5–12 s, not confusions between vehicles.
- **Why not FairMOT, CenterTrack, MOTR or YOLO11-JDE.** They learn detection and association
  together and need sequences with track identities. RAIVD has boxes only, and VisDrone is
  mostly oblique city footage. They would also replace the detector fine-tuned in Task 2.

**Details**

- **Kalman state** `(cx, cy, w, h)` plus velocities, not the aspect ratio of the original
  papers: a car turning on the ring goes from wide to tall, so its aspect ratio is not constant.
  Size velocities are set to zero while a track is lost, so the box does not grow or collapse.
- **Parameters.** `high = 0.5`, `low = 0.1`, `new = 0.6` (high + 0.1, as in ByteTrack),
  stage 1 IoU ≥ 0.2, stage 2 IoU ≥ 0.5, 2 hits to confirm, lost tracks kept for 1 s. Lost
  tracks whose predicted centre leaves the image are removed. The tracker is reset at every shot
  cut and IDs stay unique over the whole video.
- **Lost tracks may use low-score boxes** (`rescue_lost`). In the paper only active tracks enter
  stage 2. One frame without a box makes a track lost, and it then ignores every box below 0.5
  until it expires. A car waiting at a give-way line often shows exactly that pattern.
- **Association in image coordinates.** The camera moves 0.04 px per frame (median) and a moving
  vehicle 3.0 px, so camera motion does not matter for association. The transform is refreshed
  every 15 frames with a 0.6 px step, which would add false velocity in reference coordinates.
  Each output centre is mapped to the reference frame for Task 4.
- **ROI.** Boxes whose centre is more than 5 px outside the ROI (the maximum stabilisation
  residual is 4.3 px) are discarded before tracking: 25.7% of all boxes, and 559 tracks instead
  of 627.

**Track table (input of Task 4).** `save_tracks()` writes
`results/T3/tracks/<scene>__<tag>.npz`; `roundabout.track.load_tracks(path)` returns a
`pandas.DataFrame` with one row per `(track_id, frame)`:

| Column | Type | Meaning |
| --- | --- | --- |
| `segment` | `int32` | Shot index in `scene.segments` (tracks never span cuts) |
| `frame` | `int32` | 0-based video frame index |
| `t_s` | `float64` | Timestamp in seconds (`frame / fps`) |
| `track_id` | `int32` | Vehicle ID, unique across all shots of the video |
| `x1, y1, x2, y2` | `float32` | Bounding box in raw image pixels |
| `cx_ref, cy_ref` | `float32` | Box centre in reference-frame pixels |
| `score` | `float32` | Confidence of the matched detection (last one while coasting) |
| `matched` | `bool` | `True` = matched to a detection; `False` = predicted (coasting) |

Commands:

```powershell
# 1) Detections at the input size of the scene (about 15 min), and at 960 px for the comparison
.venv\Scripts\python.exe tools\detect_video.py configs\scenes\video_002.toml
.venv\Scripts\python.exe tools\detect_video.py configs\scenes\video_002.toml --imgsz 960
# 2) Cache the per-frame stabilisation transforms (reset at each shot cut)
.venv\Scripts\python.exe tools\stabilize_video.py configs\scenes\video_002.toml
# 3) Track; save the table, the trajectory map, snapshots and a 30 s clip
.venv\Scripts\python.exe tools\track_video.py configs\scenes\video_002.toml --gates --render 0:900 --snapshots 4954,12000,19620 --overview results\T3\video_002_trajectories.jpg
# 4) All tracker variants, input sizes, proxy metrics and inspection figures
.venv\Scripts\python.exe experiments\t3_track.py configs\scenes\video_002.toml
```

### Results

There is no tracking ground truth yet, so these are proxy metrics on the whole of video_002
(21,272 frames, 3 shots, 11.8 min). *Arm-to-arm* is the share of moving tracks, not cut by a
shot boundary, that start and end at the frame border. *Interior ends* are moving tracks that
stop inside the frame. *Fragmentation candidates* are interior ends with a new track nearby
within 2 s. *ID-switch candidates* are sudden jumps in position or size.

**Detector input size and stage-2 rule**
([input_size_comparison.csv](results/T3/input_size_comparison.csv)):

| Input | Lost tracks in stage 2 | Arm-to-arm, all shots | Shot 1 / 2 / 3 | Interior ends | of these in an entry queue |
| --- | --- | --- | --- | --- | --- |
| 960 | no (paper) | 420 / 457 = 91.9% | 96.2 / 93.0 / 77.6% | 22 | 14 |
| 960 | yes | 422 / 452 = 93.4% | 96.2 / 94.7 / 82.2% | 18 | 13 |
| 1280 | no (paper) | 429 / 449 = 95.5% | 96.7 / 95.9 / 91.4% | 14 | 7 |
| 1280 (**used**) | yes (**used**) | 431 / 451 = 95.6% | 97.1 / 94.8 / 92.8% | 14 | 7 |

- **The input size is what fixes the broken tracks.** At 960 px, cars standing at the give-way
  lines, mostly on lane arrows or in shadow, score 0.0–0.2 for seconds; at 1280 px most of the
  same boxes score 0.7–0.9. All interior ends were checked on images: at 960 px with the paper's
  rule, 16 of 22 are real vehicles losing their track (14 vehicles); in the final setting,
  3 of 14 ([figure](results/T3/inspect_incomplete_causes.jpg)).
- **The stage-2 change is a smaller gain.** At 1280 px the number of complete tracks hardly
  changes (429 and 431), but the same object is split less often: 12 fragmentation candidates
  become 3 and stationary tracks fall from 72 to 39.
- Shot 3 (sunny, long shadows) remains the hardest, but rises from 77.6% to 92.8%.

**Tracker variants on the 1280 px detections**
([tracker_comparison.csv](results/T3/tracker_comparison.csv), per shot in
[per_shot_metrics.csv](results/T3/per_shot_metrics.csv)):

| Variant | Tracks (moving / stationary) | Arm-to-arm | Coasting inside tracks | Frag. cand. | ID-switch cand. |
| --- | --- | --- | --- | --- | --- |
| **ByteTrack, lost tracks in stage 2 (used)** | 559 (520 / 39) | 431 / 451 = 95.6% | 0.83% | 3 | 4 |
| ByteTrack as in the paper | 590 (518 / 72) | 429 / 449 = 95.5% | 0.52% | 12 | 4 |
| + score fusion | 559 (519 / 40) | 431 / 450 = 95.8% | 0.82% | 3 | 4 |
| `high = 0.25`, `new = 0.35` | 735 (547 / 188) | 430 / 478 = 90.0% | 1.74% | 42 | 3 |
| `high = 0.6`, `new = 0.7` | 542 (513 / 29) | 430 / 444 = 96.8% | 0.62% | 2 | 4 |
| buffer 0.5 s | 595 (521 / 74) | 430 / 452 = 95.1% | 0.32% | 24 | 4 |
| buffer 2 s | 552 (519 / 33) | 431 / 450 = 95.8% | 1.19% | 2 | 4 |
| stage 1 IoU ≥ 0.3 / ≥ 0.1 | 559 / 559 | 95.8% / 95.4% | 0.82 / 0.83% | 3 / 3 | 4 / 4 |
| ROI without margin | 558 (516 / 42) | 430 / 447 = 96.2% | 0.82% | 3 | 4 |
| no ROI | 627 (532 / 95) | 439 / 462 = 95.0% | 0.94% | 3 | 8 |
| **SORT** | 653 (519 / 134) | 426 / 450 = 94.7% | 1.20% | 39 | 4 |
| SORT, `high = 0.25` | 823 (537 / 286) | 430 / 468 = 91.9% | 2.18% | 100 | 2 |
| Ultralytics ByteTrack, same thresholds | 602 (518 / 84) | 428 / 449 = 95.3% | n/a | 13 | 4 |
| Ultralytics ByteTrack, default thresholds | 883 (530 / 353) | 428 / 461 = 92.8% | n/a | 159 | 3 |

- **Cross-check.** Our implementation with the paper's rule and Ultralytics' with the same
  thresholds agree: 518 moving tracks each, 429 and 428 complete, 12 and 13 fragmentation
  candidates. (Ultralytics does not output predicted boxes, hence no coasting value.)
- **Sensitivity.** Complete tracks stay between 428 and 431 for every ByteTrack variant with the
  ROI. The differences in percentage come from how many short extra tracks (cyclists, duplicate
  boxes, false detections) are created, so the defaults of the paper are kept rather than tuned
  on proxy metrics. A 2 s buffer gives nearly the same result but relies on longer predictions.

**Runtime.** The tracker alone takes 0.66 ms per frame on the CPU. Measured one by one, detection at
1280 px (13.7 ms), stabilisation (about 3 ms) and tracking add up to about 17 ms. A first trial of
the whole chain took about 60 ms per frame instead. Section 9 explains the difference and gives
the speed of the integrated pipeline.

### Visual inspection and limitations

Trajectories in reference coordinates: [figure](results/T3/video_002_trajectories.jpg).
Annotated frames: [4954](results/T3/video_002_bytetrack_f004954.jpg) (overcast),
[12000](results/T3/video_002_bytetrack_f012000.jpg) (queue),
[19620](results/T3/video_002_bytetrack_f019620.jpg) (sunny, camper van with trailer).

- **Interior ends (14)** ([figure](results/T3/inspect_incomplete_causes.jpg)): 3 vehicles really
  lose their track at the L entry, a black taxi (`#10 → #32`, 5.4 s), a green tipper truck
  (`#414 → #435`, 12.0 s, waiting at the give-way line) and a long flatbed lorry (`#477 → #490`,
  5.8 s). The others are cyclists and pedestrians beside the road (6), a second box around the
  same van (2), the trailer of the camper van (2) and a car that turns into a car park (1).
- **Bridged gaps.** Moving tracks survive 21 gaps of 20 frames or more without a confident box.
  All 21 were checked: the same object is on both sides of each gap.
- **ID-switch candidates (4)** ([figure](results/T3/inspect_id_switches.jpg)): all are the flatbed
  lorry, whose box alternates between the cab and the whole vehicle. The identity does not
  change. Only flagged cases were inspected. Ruling out ID switches would require
  frame-level identity annotations beyond the passage logs in Section 8.
- **Stationary tracks (39)** ([figure](results/T3/inspect_stationary.jpg)): 21 are the same
  pedestrian refuge on arm R, at (1559, 636), detected as a vehicle for 366 s in total. It lies on
  the edge of the R queue zone, so Task 4 must count a wait only for tracks that move and cross
  the entry line.
- **One vehicle, two tracks** ([figure](results/T3/inspect_trailer_19620.jpg)): the camper van
  (`#506`) and its trailer (`#508`, `#520`) have separate IDs, and long vehicles sometimes get a
  second, larger box. Task 4 must not count these twice.
- **Remaining limitation.** A vehicle that the detector misses for more than 1 s gets a new ID.
  Its entry gate and waiting time are then unknown or too short, and Task 4 must mark such
  journeys as incomplete. Two of the three remaining cases are trucks, which are rare in the
  training data (96% of the RAIVD boxes are cars).

**Original Task 6 proposal (see Section 8 for the selected protocol).** To evaluate both tracking (Task 3)
and traffic analytics (Tasks 4–5) quantitatively in Task 6:
1. *Traffic-analytics passage list (primary, ~45–60 min manual effort):* select two 2-minute
   clips from `video_002` — one overcast (e.g. shot 0, ~90 vehicles) and one sunny with hard
   shadows (shot 2, ~80 vehicles) — and log `(vehicle_idx, entry_gate, exit_gate, t_queue_join,
   t_entry_cross, t_exit_cross)` by stepping through an overlay video with frame numbers shown.
   This directly scores gate counts, origin–destination matrix accuracy, travel-time MAE, and
   waiting-time MAE.
2. *Box-level MOT clip (optional, ~60–90 min using CVAT or a lightweight ID-correction script
   bootstrapped from `video_002__bytetrack.npz`):* correct bounding-box IDs on a 25–30 s
   challenging segment (e.g. shot 2 around frames 18700–19650, covering ~25 vehicles, shadows,
   the flatbed lorry, and the camper-van trailer) sampled at 5 fps (~150 frames) to compute
   MOTA, IDF1 and HOTA.

---

## 6. Task 4 — Vehicle journeys

```powershell
.venv\Scripts\python.exe tools/analyse_journeys.py configs/scenes/video_002.toml
.venv\Scripts\python.exe experiments/t4_gate_review.py
.venv\Scripts\python.exe tools/render_scene.py configs/scenes/video_002.toml --out results/T4/scene.jpg
```

The command reads the Task 3 ByteTrack table, creates T4 and T5 and reads the original
video for [association review](results/T4/review.jpg). Use `--tables-only` to skip figures.
Use `--tracks` and `--out` together for a different tracker or scene to preserve this run.

[GateState](src/roundabout/journeys.py) receives chronological matched centres through
`update(frame, x, y)` for one vehicle in one shot. The line normal points toward the
ring centre for entries and away for exits, independent of endpoint order. We arm 5 px
upstream, interpolate the zero crossing between observations, check the intersection
against the finite segment and confirm 5 px downstream. The margin covers the 4.3 px
registration residual measured in Task 1. This avoids counting jitter, a crossing of a
line extension or a Kalman prediction by itself. A new fragment or more than one second
without observations breaks interpolation. An upstream resumption retains arming.
The first entry and following exit define the journey even for a U-turn or extra laps.

The [current geometry](results/T4/scene.jpg) differs from the original Task 1 illustration.
The [gate review](experiments/t4_gate_review.py) uses the Task 3 registration cache to
show [four edge cases](results/T4/edge_cases.jpg). Red marks the centre, blue the box
and yellow the gate. The [L comparison](results/T4/extended_L.jpg) highlights the
[affected tracks](results/T4/extended_L.csv) in green.

The L entry originally ended at (697, 405), inside the outer turning lane. Eleven L-to-T
paths passed just beyond that endpoint. Extending it to the kerb at (699, 386) and moving
the matching queue vertex includes that lane. This geometry revision used visual
inspection across shots. Only the waiting-speed threshold was selected on shot 1 alone.

[Associations](results/T4/associations.csv) contain four links for three vehicles and
six suppressed tracks. The review image uses yellow for the first ID and blue for the
second. Each pair was visually inspected.

- A unique forward match within the same shot can reconnect a vehicle lost on an
  approach (up to 13 s) or the ring (3 s). Displacement must fit the time gap and stay
  within 250 px. These limits cover the long stationary losses seen in Task 3. A wide
  nearest-neighbour search alone could absorb a different queuing vehicle.
- L links are #10 to #32, #414 to #435 and #477 to #483 to #490. The last case includes
  a short cab track. #32 resumes 0.9 px upstream, then crosses. The flatbed resumes
  downstream, so its entry time remains unknown.
- Concurrent short tracks with weaker scores and high containment of the smaller box
  are suppressed (#90, #346, #348, #479). A persistently small trailing box with a stable
  gap of 40 to 85 px and standard deviation below 2 px identifies the camper trailer
  (#508, #520). Close following alone is insufficient. These pixel rules are scene
  dependent and could confuse a small vehicle with a trailer.
- [Journeys](results/T4/journeys.csv) retain all 559 source IDs in 555 rows. The
  pipe-separated `track_ids` index the original trajectory samples by segment and ID.
  Times are absolute seconds from video frame zero. Travel is the difference of the
  interpolated crossing frames and is also given in seconds. `coast_share` is the
  fraction of source rows without matches, excluding gaps between fragments.
  A blank time denotes an unobserved event. The 78 `not_a_passage` rows include
  stationary objects, duplicates and tracks without a confirmed gate crossing.

There are 454 complete journeys, 11 missing entries and 12 missing exits. Task 3's 431
border-to-border tracks used a different criterion. A car already visible on an approach
at a cut can still cross both gates. Section 8 evaluates a subset of these system estimates.

[Flow check](results/T4/balance.csv) uses the polygon joining gate endpoints around
the centre. This covers the road between the circular lane and the exit lines. It counts
moving non-duplicate tracks within two frames of each cut to allow track confirmation.

| Shot | In | Out | Initial | Final | In minus out minus occupancy change |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 218 | 215 | 2 | 6 | -1 |
| 1 | 170 | 174 | 5 | 1 | 0 |
| 2 | 78 | 76 | 2 | 4 | 0 |

Nine missing entries occur at shot starts. #24 first appears downstream of L, explaining
the shot 0 residual. Shot 2 includes the flatbed's missing entry and an unconfirmed exit.
#547 reaches only 3.7 px past B at the cut. The two discrepancies cancel. Conservation
alone cannot verify individual crossings.

---

## 7. Task 5 — Traffic statistics

[Traffic statistics](src/roundabout/analytics.py) count each confirmed crossing even if
the opposite gate is unknown. The [OD matrix](results/T5/od.csv) and
[travel distribution](results/T5/travel.csv) use complete journeys only, with sample
size, mean, median and p90 in seconds per pair and shot. Two B-to-B U-turns are retained.

A wait starts at the first speed below 0.5 m/s inside the relevant approach polygon and
ends when the centre crosses the entry line. This excludes normal approach travel.
Speed uses displacement over the preceding half second, smoothing the small registration
steps without using future frames. Windows bridging more than 0.2 s between observations
are ignored. The scale of 0.070 m/px is provisional. The threshold is about 3.6 px over
half a second. A moving approach with no qualifying slowdown records zero. A missing
approach is unknown. `wait_quality` flags a fragmented approach, long observation gaps
or an already slow first measured position. Inclusive means retain flagged estimates.
The final two columns of [gates.csv](results/T5/gates.csv) also give counts and means
after excluding them.

[Threshold sensitivity](results/T5/sensitivity.csv) on shot 1 only, 170 entrants.
At 0.25, 0.50, 0.75, 1.00 and 1.25 m/s, 55, 60, 66, 69 and 75 vehicles qualified.
Mean delays were 2.64, 2.95, 3.19, 3.39 and 3.61 s. We chose the lower end of the
0.5–1 m/s range to target near-stops while allowing small centre fluctuations.
Section 8 compares this operational definition with the manual assessments.

| Gate | Entries with wait | Exits | Mean wait (s) | Stopped | Mean if stopped (s) | Unflagged | Unflagged mean (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T | 92 | 98 | 4.19 | 41 | 9.40 | 90 | 4.08 |
| L | 108 | 115 | 3.80 | 41 | 10.01 | 100 | 3.68 |
| R | 116 | 114 | 2.83 | 43 | 7.64 | 115 | 2.84 |
| B | 150 | 138 | 2.33 | 43 | 8.13 | 148 | 2.26 |

[Four unresolved queue episodes](results/T5/censored.csv) ended at a cut before entry.
The table reports observed lower bounds and whether the vehicle was still slow.
Stationary detections at the pedestrian refuge contribute no waits. The
[trajectory panels](results/T5/trajectories.jpg) color complete paths by origin and
destination. The [OD and delay plots](results/T5/traffic.png) separate zero waits.
The [heat map](results/T5/dwell.jpg) sums one frame period per matched centre in a
41 by 41 px window, including approaches for vehicles with a confirmed crossing.
Its logarithmic scale shows both busy lanes and long stops. Missing boxes reduce dwell.

---

## 8. Task 6 — Blind evaluation protocol

**Manual reference.** One annotator recorded [three passage lists](annotations/journeys/)
using the video and the same gate geometry as the system. The files are preserved as
received. To reproduce the results, run only the scoring and analysis commands below.
Use a separate copy for new annotations because the annotation tool autosaves edits.

```powershell
# Optional re-annotation in a separate copy
.venv\Scripts\python.exe tools\annotate_journeys.py 0
.venv\Scripts\python.exe tools\annotate_journeys.py 2
.venv\Scripts\python.exe tools\annotate_journeys.py 0 --scene video_003
# Score them against the saved system journeys
.venv\Scripts\python.exe tools\score_journeys.py
.venv\Scripts\python.exe tools\score_journeys.py --scene video_003
.venv\Scripts\python.exe experiments\t6_summary.py
.venv\Scripts\python.exe experiments\t6_review.py
```

| Clip | Frames | Length | Why it was chosen |
| --- | --- | --- | --- |
| video_002, shot 0 | [3000, 6596) | 120 s | Overcast, ordinary traffic with queues |
| video_002, shot 2 | [17816, 21412) | 120 s | Sunny, long hard shadows, long vehicles |
| video_003, shot 0 | [4500, 8096) | 120 s | A different roundabout and road layout |

The waiting-speed threshold was selected on shot 1 of video_002, which is not annotated.
video_003 tests transfer to another scene: only its geometry, scale and segment were
configured, and every detector, tracker and journey parameter was kept from video_002. The
system journeys of all three clips were produced before any label was available.

In the [annotation tool](tools/annotate_journeys.py) only video, frame number, time,
scene geometry and your own annotations are visible. Registration
uses the first frame of each 15-frame block for repeatable seeking. Model boxes,
IDs and inferred events remain hidden. Use one row per physical vehicle. Include
one-sided crossings at clip boundaries and treat a vehicle and its trailer as one.

| Key | Action |
| --- | --- |
| Space, minus, plus | Play or pause and adjust target speed from 0.125x to 4x |
| Comma, period | Back or forward one frame |
| j, k | Back or forward 15 frames (half a second), the window of the waiting-speed test |
| Less than, greater than | Back or forward about one second |
| n, [ or ] | Start a new vehicle or select a previous or next row |
| t, l, r, b | Mark the first frame with the vehicle centre across the entry line |
| Shift with t, l, r or b | Mark the exit in the same row |
| q | Mark the first near-stop in the entry queue, using the preceding half second as a guide |
| 0, ? | Mark a fully observed non-stop or an unknown wait, respectively |
| x, Esc | Clear the selected record or quit |

Use `?` for a queue already in progress at clip start. Marks autosave to
`annotations/journeys/<scene>_<segment>.csv`. Repeating a mark replaces that field.
On reopening, select saved rows with the bracket keys. Review any queue-only rows before
scoring. When the wait is unknown, the crossing can still be scored.

[Scoring](tools/score_journeys.py) clips both sources to the same event windows.
Signed errors are system counts minus manual counts. OD error sums absolute
differences over all cells. For gate agreement and timing, one-to-one assignment
minimizes absolute time differences averaged over shared crossings within 0.75 s.
A single shared event incurs an extra 0.1 s in the assignment cost, and a different gate
0.25 s. Only times decide whether a pair is allowed, so a vehicle with the wrong gate is
still paired and counted as an error. The gate term prevents swaps between vehicles that
cross different gates at almost the same moment. It was set before any label was available,
on synthetic labels made from the system journeys with 0.05 to 0.2 s of timing noise.
Matching on time alone produced up to 0.8 false entry errors per clip there. With the gate
term there were none, and all four wrong gates injected per clip were still found. Inspect ambiguous
simultaneous events in `results/T6/matches_*.csv` (`results/video_003/T6/` for video_003). The output includes denominators
and matched-only travel and wait MAE. Compare single-ID complete matches with all
complete manual passages as a continuity proxy. This cannot identify every ID switch.
Box-level MOT labelling and IDF1, MOTA and HOTA are deferred.

### Results against the manual reference

The [summary](results/T6/summary.csv) pools individual observations. Counts include
one-sided journeys. Travel requires both crossings in both records. Waiting requires
a known manual wait and a matched entry with a system estimate.

| Clip | Manual rows | System rows | Matched | Entries manual / system | Exits manual / system | Travel MAE, s (n) | Wait MAE, s (n) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| video_002, shot 0 | 88 | 89 | 88 | 83 / 84 | 85 / 85 | 0.038 (80) | 0.885 (81) |
| video_002, shot 2 | 81 | 81 | 80 | 79 / 78 | 76 / 76 | 0.052 (73) | 0.725 (78) |
| video_003, shot 0 | 54 | 54 | 54 | 51 / 51 | 52 / 52 | 0.037 (49) | 0.424 (51) |
| Total | 223 | 224 | 222 | 213 / 213 | 213 / 213 | 0.043 (202) | 0.714 (210) |

**Counts and routes.** Two opposite entry errors cancel in the totals. Of the 24
clip-by-gate counts (four gates, two directions, three clips), 22 agree exactly.
Mean absolute count error is 2/24 = 0.083 vehicles per cell. All 12 exit counts agree.
The OD absolute errors sum to one vehicle, a missing L to R passage in shot 2.
See the per-cell comparisons for [shot 0](results/T6/errors_0.csv),
[shot 2](results/T6/errors_2.csv) and [the second roundabout](results/video_003/T6/errors_0.csv).

**Gate assignment and tracking.** The 212 comparable entries and 212 comparable
exits all have the correct gate among matched pairs. Of 203 complete manual journeys,
202 have a complete single-ID system match (99.5%). This proxy cannot detect a change
of identity within an ID. For 52 matched pairs at least one side had multiple eligible
partners. [Removing the gate term](results/T6/pairing_sensitivity.csv) leaves all
pairings unchanged at 0.75 s, 0.50 s and 0.25 s. This check addresses possible bias
from using gate agreement to rank candidates. It does not supply independent MOT labels.

**Visual checks.** The [crossing examples](results/T6/crossing_review.jpg) show the
following cases in the original footage registered to the scene reference.

- Shot 0, manual vehicles 58 and 60 are distinct cars entering T side by side at
  approximately frame 5974. Both records were retained.
- Shot 0, the system places track 168 at T at frame 6594.32, just before the last
  annotated frame (6595). The car is close to the line at the clip boundary.
  Full-shot processing can confirm a crossing using subsequent frames.
- Shot 2, vehicle 52 is a flatbed lorry. The system loses its L entry during a gap.
  The R exit for track 490 follows the cab around frame 18828. The manual record
  follows the whole vehicle at frame 18858, about 1.01 s later. This exceeds the
  matching tolerance. It accounts for one unmatched row on each side in shot 2.
  A 1.25 s tolerance pairs the exits but cannot recover the entry. The primary scores
  retain the original tolerance and both original files.

**Waiting.** Two manual entries have unknown waits and one has no matched entry.
For the remaining 210 entries the manual mean is 3.773 s and the system mean is
3.361 s (signed bias −0.412 s). The absolute error at the 90th percentile is 2.408 s.
Of 93 manually waiting vehicles, 72 were also classified as waiting and 21 received
zero. Two more received a positive estimate despite a manual zero. Both sources
recorded zero for 115 vehicles. Restricting the comparison to all 93 manual waits,
including missed waits, raises MAE to 1.460 s. The system underestimates delay on
average, especially for the sunny L approach (−1.067 s over 24 comparable entries).

The [wait comparison](results/T6/wait_comparison.png), [gate means](results/T6/gate_waits.csv)
and [individual errors](results/T6/wait_pairs.csv) use the same paired sample.
The [wait examples](results/T6/wait_review.jpg) show creeping vehicles and a car near
the image edge. A human judging movement visually may mark the start of queuing
differently from the fixed speed threshold. Partial boxes can also shift the measured
centre. One annotator, a provisional scale and only two roundabouts limit generalisation.
No labels were adjusted and the speed threshold was kept fixed after evaluation.

---

## 9. Task 7 — Integrated prototype

```powershell
.venv\Scripts\python.exe -u tools/run_pipeline.py configs/scenes/video_002.toml --demos
.venv\Scripts\python.exe experiments/t7_verify.py
# Interactive use, with a separate output directory
.venv\Scripts\python.exe tools/run_pipeline.py configs/scenes/video_002.toml --show --out results/preview
# Optional full video export
.venv\Scripts\python.exe tools/run_pipeline.py configs/scenes/video_002.toml --mp4 results/full.mp4 --out results/full
```

[The pipeline](tools/run_pipeline.py) reads raw video and a static reference. It runs
registration, 1280 px detection at confidence 0.1, ROI filtering and ByteTrack on each
shot. A background thread decodes up to four frames ahead, and registration runs beside
detection because both need only the current frame. Tracking and counting stay in order. It does not read predictions or registration caches. All live state resets at cuts.
The [online counters](src/roundabout/live.py) use the same gate state as Task 4,
reconsider a fragment when 30 px of displacement supports a link and test for duplicates
using observations available at crossing confirmation. Queue size is the number of
currently observed moving tracks that have joined a queue and have yet to enter.
A stationary object needs evidence of approach motion before it appears in the queue.
This can omit a car already stopped at the first frame. The displayed mean includes
observed zero waits. The counters and averages shown are per shot.

`--demos` saves [overcast](results/T7/overcast.mp4) frames [10800,11700) and
[sunny](results/T7/sunny.mp4) frames [18300,20100) with boxes, IDs, trajectories, gates
and statistics. Dashed boxes are predictions. `--limit N` profiles a short prefix.
Use a separate `--out` for partial runs. Escape or q exits the window.

[Live events](results/T7/live.csv) are emitted during processing. After the last frame
the command writes a trajectory table and final T4/T5 summaries from that run.
[Verification](experiments/t7_verify.py) compares live events to both the original T4
reference and this run's final analysis using one-to-one time matching within 15 frames
per shot, gate and event type. This checks implementation consistency independently of
the manual evaluation. The [profile](results/T7/profile.csv) reports mean stage times
in ms by 1,000-frame block, shot and rendering mode. Detector warmup and final table
generation are excluded.

### Full-run check on video_002

The integrated command processed all 21,272 shot frames, including export of 2,700 frames.
The [verification table](results/T7/consistency.csv) pairs all 931 live crossings with
the offline reference, with a maximum difference below 0.000016 frame from timestamp
rounding. All 466 waits agree at CSV precision. The final journeys, associations,
balance, gate counts, OD travel statistics and censored waits are identical to the
offline CSVs. This establishes reproducibility on this input. Section 8 separately
assesses performance against manual labels. See the [overcast](results/T7/overcast.jpg) and
[sunny](results/T7/sunny.jpg) preview frames.

### Speed

The first full run reached 13.99 FPS, less than half the source rate of 29.97 FPS. Its
per-frame log showed a median of 228 ms per registration, against 42 ms in Task 1.

- **Cause.** Importing Ultralytics calls `cv2.setNumThreads(0)`, which limits OpenCV to one
  thread in the whole process. Task 1 never imported it, so the separate benchmark missed it.
  [Detector](src/roundabout/detect.py) now restores the previous setting.
- **Parallel stages.** Decoding, registration and detection used to wait for each other.
  They release the Python lock, so threads are enough and no result is delayed or reordered.

The [paired comparison](results/T7/latency.csv) runs the three variants on the same 180
frames, forward and then in reverse order. All return identical transforms and boxes.

| Front end (decode, register, detect) | Registration (ms) | Mean (ms/frame) | p95 (ms) | FPS |
| --- | ---: | ---: | ---: | ---: |
| Serial, one OpenCV thread (before) | 113 / 107 | 37.1 / 35.8 | 132.6 / 124.6 | 26.9 / 28.0 |
| Serial, OpenCV threads restored | 26 / 25 | 29.4 / 29.7 | 44.7 / 49.4 | 34.0 / 33.7 |
| Parallel (**used**) | 27 / 26 | 26.5 / 27.7 | 31.0 / 33.8 | 37.8 / 36.1 |

Repeating the full run changed none of the 303,809 rows of the track table and took 940 s
(22.63 FPS) instead of 1,521 s. The [profile](results/T7/profile.csv), in ms per frame:

| Frame group | Frames | Wait for frame | Detect | Wait for registration | ROI and track | Analytics | Draw and encode | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Without rendering | 18,572 | 0.07 | 37.30 | 0.44 | 3.30 | 0.61 | 0.01 | 41.73 |
| With MP4 export | 2,700 | 0.03 | 33.75 | 0.22 | 2.37 | 0.47 | 23.97 | 60.82 |

Detection is now the only large stage, and its time depends on what else uses the GPU. The
laptop was running a 3D game and other GPU programs during this run. Up to frame 20,109 the
pipeline took 43.2 ms per frame (23 FPS). From there detection fell from about 37 to 20 ms,
at about the time the game's memory use dropped. The last 1,115 frames took 22.6 ms (44 FPS,
p95 30.6 ms), and 98% of them stayed within the 33.4 ms frame period. The pipeline therefore
keeps up with 30 FPS video on this laptop when the GPU is free, but not when it is shared. A
full run on an idle machine has not been measured. Exporting MP4 costs a further 24 ms per
frame and is not real-time.

```powershell
.venv\Scripts\python.exe experiments/t7_latency.py
```

### Second roundabout: video_003

The same pipeline ran on frames [4200, 8396) of video_003 (140 s). Only the scene file
[video_003.toml](configs/scenes/video_003.toml) is new ([geometry](results/video_003/scene.jpg)).

```powershell
.venv\Scripts\python.exe tools/run_pipeline.py configs/scenes/video_003.toml --out results/video_003/T7
.venv\Scripts\python.exe tools/analyse_journeys.py configs/scenes/video_003.toml --tracks results/video_003/T7/tracks.npz --out results/video_003
.venv\Scripts\python.exe experiments/t7_verify.py --out results/video_003/T7 --reference results/video_003
```

There are 60 [complete journeys](results/video_003/T4/journeys.csv), 2 without an entry
(already on the ring at the start) and 3 without an exit (still on the ring at the end). The
[flow check](results/video_003/T4/balance.csv) has a residual of 0. All 125 live crossings
and 63 waits match the final analysis. One [duplicate box](results/video_003/T4/review.jpg)
around a van was suppressed and no track needed stitching. Two work vans parked on the L arm
are tracked but never counted ([preview](results/video_003/T7/preview.jpg)).

| Gate | Entries | Exits | Mean wait (s) | Stopped | Mean if stopped (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| T | 19 | 8 | 2.86 | 4 | 13.58 |
| R | 10 | 9 | 2.31 | 4 | 5.76 |
| B | 12 | 25 | 0.55 | 2 | 3.27 |
| L | 22 | 20 | 0.00 | 0 | – |

Only 10 vehicles stop, so this clip tests counts and gate assignment better than waiting
time. Section 8 scores the central 120 s of this run. See also the
[trajectories](results/video_003/T5/trajectories.jpg) and the
[heat map](results/video_003/T5/dwell.jpg).

---

## 10. Project Layout

```
configs/scenes/       scene configurations and their reference frames
src/roundabout/       library code (video I/O, stabilisation, scene geometry, detection, tracking, metrics, drawing)
tools/                dataset preparation, stabilisation cache, detection/tracking over a video, annotation, rendering
experiments/          scripts that produce the numbers and figures in the report
annotations/          manual labels (committed)
tests/                unit tests
results/              metrics, tables and figures (T1–T7, large outputs .mp4/.npz/.log are not committed)
models/               checkpoints and training runs (not committed)
data/                 videos and datasets (not committed)
```
