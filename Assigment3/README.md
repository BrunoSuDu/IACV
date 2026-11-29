# Assignment 3 — Real-Time Facial Analysis and Identity Recognition

## 1. Project Overview and Pipeline

This project is a laptop-local real-time facial analysis and small-scale identity recognition application (Assignment #3). It uses no cloud APIs and performs no face tracking or cross-frame identity association. It supports live camera input and local video replay, provides a Tkinter GUI and a CLI, and includes reproducible offline evaluation, training, and system profiling scripts.

Processing pipeline:
`Camera / Local video → Face detection (SCRFD / YuNet) → 5-point similarity alignment → Apparent age & gender label (dataset-defined) (B2_regression) + Facial expression (E1) + Identity match or Unknown (ArcFace) → Real-time overlay, resource monitoring, and JSONL logging`

---

## 2. Environment and Installation

- **OS and Python**: Windows 11, PowerShell, Python 3.11 (virtual environment in `.venv`).
- **Verified GPU environment**: NVIDIA GeForce RTX 3070 Ti Laptop GPU (8 GB VRAM, driver 610.47), CUDA 13.0, PyTorch `2.14.0+cu130`, `onnxruntime-gpu==1.31.1`. `src/ort_utils.py` automatically preloads CUDA/cuDNN dynamic libraries from the installed `torch/lib`.

### GPU Installation

Run in the project root (`D:\Desktop\IACV\Assigment3`):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### CPU-Only Fallback Installation and Usage

Without an NVIDIA GPU, follow the comments in [requirements.txt](requirements.txt): replace `torch==2.14.0+cu130` and `torchvision==0.29.0+cu130` with `torch==2.14.0` and `torchvision==0.29.0` (remove `--extra-index-url`), and replace `onnxruntime-gpu==1.31.1` with `onnxruntime==1.31.1` before installing.

Pass `--device cpu` to the `live`, `enroll`, or `calibrate` subcommands to force CPU inference. The GUI entry point (`python app.py`) has no `--device` flag; set `device = "cpu"` in [configs/app.toml](configs/app.toml) for CPU-only use. On CPU alone, `SCRFD-10G@640` has a median latency of 47.93 ms (~21 FPS) and cannot run in real time once the other modules are enabled. Switch `[detection]` to `model = "scrfd_500m"` (median 8.97 ms at 640 input, Medium AP 0.8810). `yunet` has similar speed (median 9.56 ms at 640 input) but lower AP (see `results/D4/metrics.json` and `results/D2/metrics.json`).

---

## 3. Model Acquisition and Licenses

Model weights are stored locally under `models/` (excluded by `.gitignore` and not committed with the code).

| Model / Purpose | Source | Local Path | License and Distribution Status |
| --- | --- | --- | --- |
| SCRFD-10G (face detection + 5-point landmarks) | InsightFace `buffalo_l` (`det_10g.onnx`) | `models/scrfd_10g_kps.onnx` | InsightFace models are for non-commercial research only; not distributed with submission |
| SCRFD-0.5G (lightweight detection + 5-point landmarks) | InsightFace `buffalo_s` (`det_500m.onnx`) | `models/scrfd_500m_kps.onnx` | Same as above; non-commercial research only; not distributed with submission |
| YuNet (CPU lightweight detection + 5-point landmarks) | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | `models/face_detection_yunet_2023mar.onnx` | MIT License; not distributed with submission |
| ArcFace (512-D identity embedding) | InsightFace `buffalo_s` (`w600k_mbf.onnx`) | `models/downloads/buffalo_s/w600k_mbf.onnx` | InsightFace non-commercial research only; not distributed with submission |
| `genderage` (pretrained age/gender baseline B0) | InsightFace `buffalo_s` (`genderage.onnx`) | `models/downloads/buffalo_s/genderage.onnx` | InsightFace non-commercial research only; not distributed with submission |
| FERPlus (pretrained expression baseline E0) | [ONNX Model Zoo](https://github.com/onnx/models/tree/main/validated/vision/body_analysis/emotion_ferplus) | `models/emotion-ferplus-8.onnx` | MIT License; not distributed with submission |
| Self-trained `B2_regression`, `B2_groups` (apparent age & gender label (dataset-defined)) | Fine-tuned and exported from torchvision `MobileNetV3-Large` (ImageNet pretrained) on UTKFace | `models/b2_regression.onnx`, `models/b2_groups.onnx` | torchvision weights: BSD-3; UTKFace: non-commercial research license; derived weights subject to dataset license, not distributed by default (reproducible locally via training commands below) |
| Self-trained `E1` (facial expression) | Fine-tuned and exported from torchvision `MobileNetV3-Large` (ImageNet pretrained) on AffectNet Aligned | `models/e1_mobilenetv3.onnx` | torchvision weights: BSD-3; AffectNet: research license; derived weights subject to dataset license, not distributed by default (reproducible locally via training commands below) |

### Downloading Pretrained Weights

Download the two InsightFace packs from the [InsightFace v0.7 release page](https://github.com/deepinsight/insightface/releases/tag/v0.7) ([buffalo_l.zip](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip), [buffalo_s.zip](https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip)) and review their non-commercial research license before use. Download YuNet from [OpenCV Zoo](https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx) and FERPlus from [ONNX Model Zoo](https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx). Place all four files in `models/downloads/` and run from the project root:

```powershell
Expand-Archive models\downloads\buffalo_l.zip -DestinationPath models\downloads\buffalo_l
Expand-Archive models\downloads\buffalo_s.zip -DestinationPath models\downloads\buffalo_s
Copy-Item models\downloads\buffalo_l\det_10g.onnx models\scrfd_10g_kps.onnx
Copy-Item models\downloads\buffalo_s\det_500m.onnx models\scrfd_500m_kps.onnx
Move-Item models\downloads\face_detection_yunet_2023mar.onnx models\
Move-Item models\downloads\emotion-ferplus-8.onnx models\
```

After extraction, `models/downloads/buffalo_s/` should contain `w600k_mbf.onnx` and `genderage.onnx`. If a zip extracts into an extra nested subdirectory of the same name, move the `.onnx` files up one level.

**Running without self-trained weights**: the default [configs/app.toml](configs/app.toml) references the undistributed `B2_regression` and `E1` weights. If those files are absent, the age, gender label, and expression modules display `unavailable`, while the rest of the application continues to run. To run using only the pretrained weights above, use [configs/app_pretrained.toml](configs/app_pretrained.toml) (`genderage` + `FERPlus`, with thresholds calibrated on the same validation sets; see Section 6).

---

## 4. Data Acquisition and Local Directory Layout

Download the datasets locally and place them under `data/` (excluded by `.gitignore`). Links are from Section 12 of the assignment specification:

- **WIDER FACE** (detection evaluation): <http://shuoyang1213.me/WIDERFACE/>
- **UTKFace** (apparent age and gender label (dataset-defined); prefer original In-the-Wild images): project homepage <https://susanqq.github.io/UTKFace/>, original images on Google Drive <https://drive.google.com/drive/folders/1HROmgviy4jUUUaCdvvrQ8PcqtNg2jn3G?usp=sharing>
- **AffectNet Aligned** (facial expression training, validation, and in-domain testing): <https://www.kaggle.com/datasets/yakhyokhuja/affectnetaligned>
- **BTFER** (zero-fine-tuning cross-dataset facial expression testing): <https://www.kaggle.com/datasets/gipinze/btfer7>

Expected local directory layout:

```text
data/
  widerface/
    WIDER_val/images/
    wider_face_split/wider_face_val.mat
    ground_truth/wider_{easy,medium,hard}_val.mat
  utkface/
    part1/  part2/  part3/
  affectnet/
    train/  val/  test/          # contains class folders 0..7
  btfer/
    Angry/ Disgust/ Fear/ Happy/ Neutral/ Sad/ Surprise/
  samples/
    t1.jpg                       # local sample still image
  identity/                      # volunteer data (local only; see Sections 7 and 10)
    photos/                      # phone photos for identity recognition evaluation
    eval/                        # system scenario sessions recorded via Evaluation recording
```

---

## 5. Running the Application (GUI and CLI)

### Launching the Tkinter GUI (Default Entry Point)

```powershell
.\.venv\Scripts\python.exe app.py
```

With pretrained weights only (see Section 3):

```powershell
.\.venv\Scripts\python.exe app.py --config configs\app_pretrained.toml
```

Interface overview:
- **Top toolbar**: enter a camera index (e.g., `0`) in `CAMERA` or click `Open video…` to pick a local video; click `Use camera` to switch back to the camera. `Start` / `Stop` controls playback. `Save replay log` writes the run to a JSONL log under `results/v3/`.
- **MODULES card**: toggle `Identity`, `Apparent age & gender label`, `Facial expression`, `Mirror`, `Show aligned faces`, and `Frame step` (`1` / `2` / `3`; skipped frames retain the previous complete image and boxes).
- **IDENTITY GALLERY card**:
  - `Enroll`: enter a name or alias and confirm volunteer consent to sample 5 frames and build a local mean template (camera mode uses a 2 s countdown followed by ~1 s intervals with pose prompts, skipping multi-face or small-face frames; video mode samples at ≥0.5 s intervals). Intended for quick trials; the formal evaluation gallery is built from phone photos (see "Identity Recognition Evaluation" in Section 7).
  - `Calibrate`: supports `From recorded videos` (select separately recorded enrolled and unenrolled clips without a single continuous session) and `Record live now` (record each participant in turn and save to local `data/identity/`). Fits `τ = (b + c) / 2` and writes it to `configs/app.toml`. Also intended for quick trials; the formal τ is written by the photo evaluation script.
  - `Delete` / `Clear gallery`: remove one template or clear the local gallery after confirmation.
  - `Evaluation recording`: record the five required system scenarios from a fixed script and export replay and scoring commands (see "System Scenario Recording and Evaluation" in Section 7). `Session…` selects or switches the evaluation session directory.
- **Bottom status bar**: shows actual window FPS, frame-to-window latency, process CPU and memory, GPU utilization and VRAM (`N/A` if NVML is unavailable), recent median/p95 stage timings, the four display threshold statuses, and the active execution device of each model.

### Which Faces Are Analyzed

Every detected face (detection score ≥ `score_thresh`, default 0.5) gets a bounding box, detection score, and gallery comparison. Apparent age, gender label (dataset-defined), and facial expression are estimated only for **sufficiently visible** faces whose shorter bounding-box side is ≥ `[analysis] min_face_px` (default 32 px). Smaller faces display `unavailable (small face)` for all three attributes, and the log records `state = "unavailable"` and `reason = "small_face"`. The 32 px boundary matches a WIDER FACE face-height bin edge where SCRFD-10G recall jumps from 0.63 to 0.86 (`results/D3/metrics.json`). The attribute validation and test sets run through the offline detection chain and are unaffected by this gate.

### Identity Threshold States and Display Differences

- **`Validated threshold`**: τ is valid only for the exact recognition configuration **and gallery** used during threshold calibration. When both match calibration, similarity ≥ τ shows the name on a green `confirmed` background; similarity < τ shows `Unknown`.
- **`Default threshold 0.400`**: when no calibration exists, or after changing detection/alignment/embedding settings, or after enrolling, replacing, or deleting anyone (changing the gallery version), the app falls back to the conservative development default `0.40`. Matches show `<name> (default τ)` on an amber `provisional` background and are **for development preview only**. Formal demonstration and system evaluation use the threshold fitted on validation photos and written alongside the installed gallery by `experiments.identity_photos --apply`.
- Rationale: in 1:N open-set recognition, adding or removing a person changes false-accept behavior, and anyone enrolled after calibration never appeared as a validation probe. Any gallery change therefore reverts to `provisional` until recalibrated.

### CLI Subcommands

```powershell
# Live run (camera or video; supports --device cpu, --no-gui, --frame-step 1/2/3, --log, etc.)
.\.venv\Scripts\python.exe app.py live --source 0
.\.venv\Scripts\python.exe app.py live --source data\samples\t1.jpg --no-gui --device cpu --log results\v3\sample.jsonl

# Enroll, delete, and clear gallery
.\.venv\Scripts\python.exe app.py enroll --name PersonA --source 0
.\.venv\Scripts\python.exe app.py delete --name PersonA
.\.venv\Scripts\python.exe app.py clear

# Identity threshold calibration (file mode / camera mode)
.\.venv\Scripts\python.exe app.py calibrate --known PersonA clip_a.mp4 --unknown clip_u.mp4 --log results\v1\calibration.jsonl
.\.venv\Scripts\python.exe app.py calibrate --source 0 --capture-known PersonA --capture-unknown 1 --log results\v1\calibration.jsonl
```

CLI live window hotkeys: `I` / `G` / `E` toggle identity / age & gender / expression, `A` toggles the aligned-face inset, `M` toggles mirror mode, `Q` / `Esc` quits.

---

## 6. Current Application Configuration and Threshold Sources

Default settings in [configs/app.toml](configs/app.toml) and their validation sources:

| Module | Settings (`configs/app.toml`) | Bound Thresholds and Status | Validation Source |
| --- | --- | --- | --- |
| Detection | `model = "scrfd_10g"`, `input_size = 640`, `score_thresh = 0.5`, `nms_thresh = 0.4` | Highest Medium AP among D2 GPU candidates; Scene 4 (two people) headless replay median 48.5 frames/s over 3 runs (≥ 25), keeping 640 | `results/D1/metrics.json`, `results/D2/selection.md`, `results/system_tests/20261128_222758/profile_scene4/metrics.json` |
| Attribute visibility gate | `[analysis] min_face_px = 32` | Faces with box short side < 32 px skip attribute estimation (display `unavailable (small face)`) | `results/D3/metrics.json` (face-height bin recall) |
| Identity recognition | `model = "models/downloads/buffalo_s/w600k_mbf.onnx"` | `[identity_calibration] tau = 0.3978` (fitted on validation photos via `τ = (b + c) / 2`, bound to gallery version); gallery changes revert to `default_tau = 0.40` (`provisional`) | `results/identity/photos/fit_threshold/metrics.json`, `configs/frozen/identity_photos.toml` |
| Apparent age & gender label (dataset-defined) | `profile = "b2_regression"`, `model = "models/b2_regression.onnx"` | `q = 7.7503` years (lower bound clamped at 0), `tau_gender = 0.9891` (validation accepted error rate ≤ 3%) | `results/v2/utkface_b2/metrics.json` (UTKFace val 3,210/3,430), `results/threshold_sensitivity/metrics.json` |
| Facial expression | `profile = "e1"`, `model = "models/e1_mobilenetv3.onnx"` | `tau_expression = 0.4812` | `results/v2/affectnet_e1/metrics.json` (AffectNet val 691/691, 50% padding) |

### Pretrained Baseline Configuration (`genderage` / `ferplus`)

[configs/app_pretrained.toml](configs/app_pretrained.toml) is a complete configuration using only pretrained weights. Pass `--config configs\app_pretrained.toml` to `app.py` (GUI or CLI subcommands). Its validation signatures and thresholds come from the same validation sets:
- `[age_gender]`: `profile = "genderage"`, with `validation_id`, `q` (`15.3229`), and `tau_gender` (`0.9521`, accepted error rate ≤ 5%) from `results/v2/utkface/metrics.json`.
- `[expression]`: `profile = "ferplus"`, with `validation_id` and `tau_expression` (`0.6195`) from `results/v2/affectnet_pad_selected/metrics.json`.

The identity threshold is stored inside each config file separately. To run formal identity evaluation against this config, pass `--config configs\app_pretrained.toml` to `identity_photos`.

For all supported ONNX interface specifications and internal details, see [docs/how_it_works.md](docs/how_it_works.md).

---

## 7. Experiment Reproduction Commands

Run all commands below in PowerShell from the project root. Aggregated metrics are in [docs/results_summary.md](docs/results_summary.md), and method rationales are in [docs/method_notes.md](docs/method_notes.md).

### Detection Evaluation (D0–D5)

```powershell
# D0: SCRFD decode and NMS parity check -> results/D0/metrics.json
.\.venv\Scripts\python.exe -B -m experiments.check_scrfd

# D1: 640x640 WIDER val AP and upstream evaluator parity check -> results/D1/
.\.venv\Scripts\python.exe -B -m experiments.d1_wider_eval --config configs\d1.toml

# D4: GPU/CPU latency on 200 fixed images -> results/D4/
.\.venv\Scripts\python.exe -B -m experiments.d4_latency --config configs\d4.toml

# D2: 320/480/640 resolution sweep (reuses D1 and D4) -> results/D2/
.\.venv\Scripts\python.exe -B -m experiments.d2_resolution_sweep --config configs\d2.toml

# D3: Attribute-binned recall and crowd-size breakdown -> results/D3/
.\.venv\Scripts\python.exe -B -m experiments.d3_attribute_breakdown --config configs\d3.toml

# D5: Typical failure case visualizations -> results/D5/
.\.venv\Scripts\python.exe -B -m experiments.d5_failure_cases --config configs\d5.toml
```

### Attribute Data Preparation and Offline Caches

```powershell
# Generate deduplicated fixed split manifests -> results/splits/
.\.venv\Scripts\python.exe -B -m experiments.prep_utkface
.\.venv\Scripts\python.exe -B -m experiments.prep_expression_data

# Select tight-crop padding ratio on AffectNet val -> results/C_pad_select/
.\.venv\Scripts\python.exe -B -m experiments.select_expression_padding --device cuda

# Build 224x224 aligned caches with the fixed offline detector (SCRFD-10G@640) -> data/cache/
.\.venv\Scripts\python.exe -B -m experiments.build_attribute_caches --datasets utkface affectnet btfer --device cuda
```

### Self-Trained Model Training and ONNX Export (B2 / E1)

```powershell
# B2 continuous age regression + gender label (exports models/b2_regression.onnx -> results/B2_regression/)
.\.venv\Scripts\python.exe -B -m train.train_age_gender --config configs\b2_regression.toml

# B2 9-group age classification + gender label (exports models/b2_groups.onnx -> results/B2_groups/)
.\.venv\Scripts\python.exe -B -m train.train_age_gender --config configs\b2_groups.toml

# E1 inverse-frequency-weighted facial expression (exports models/e1_mobilenetv3.onnx -> results/E1_weighted/)
.\.venv\Scripts\python.exe -B -m train.train_expression --config configs\e1_weighted.toml

# E1 unweighted ablation (validation set comparison only -> results/E1_unweighted/)
.\.venv\Scripts\python.exe -B -m train.train_expression --config configs\e1_unweighted.toml --no-export

# E1 border-fill comparison: build replicate-padded cache data/cache/affectnet_224_rep from cached landmarks,
# then compare with the same config on the validation set only (-> results/E1_weighted_rep/)
.\.venv\Scripts\python.exe -B -m experiments.make_replicate_cache
.\.venv\Scripts\python.exe -B -m train.train_expression --config configs\e1_weighted.toml --cache-dir data\cache\affectnet_224_rep --output-dir results\E1_weighted_rep --no-export
```

### Application Config Validation and Formal Frozen Tests (P2 / P3)

```powershell
# Calibrate display thresholds on validation sets for current configs/app.toml models -> results/v2/utkface_b2, results/v2/affectnet_e1
.\.venv\Scripts\python.exe -B -m experiments.calibrate_v2 utkface --device cuda --output results\v2\utkface_b2
.\.venv\Scripts\python.exe -B -m experiments.calibrate_v2 affectnet --device cuda --output results\v2\affectnet_e1

# Threshold sensitivity (reads existing predictions only): compares q quantiles, tau_g error targets (1%-5%), and tau_e acceptance rates on val;
# configs/app.toml picks <=3% for tau_gender. Test-set rows are descriptive only and not used for selection -> results/threshold_sensitivity/
.\.venv\Scripts\python.exe -B -m experiments.threshold_sensitivity

# P2 frozen test (UTKFace test: B0 vs B2_regression vs B2_groups -> results/P2_test/)
.\.venv\Scripts\python.exe -B -m experiments.eval_age_gender --config configs\frozen\p2_age_gender.toml

# P3 frozen test (AffectNet test in-domain + BTFER cross-dataset: E0 vs E1 -> results/P3_test/)
.\.venv\Scripts\python.exe -B -m experiments.eval_expression --config configs\frozen\p3_expression.toml
```

### Results Summary, Replay Consistency, and System Evaluation Scripts

```powershell
# Automatically generate docs/results_summary.md from local results/
.\.venv\Scripts\python.exe -B -m experiments.make_results_summary

# Check replay consistency across two runs on the same source video
.\.venv\Scripts\python.exe -B -m experiments.replay_consistency results\v3\first.jsonl results\v3\second.jsonl

# Performance profiling summary (requires JSONL from app.py live --log -> output dir)
.\.venv\Scripts\python.exe -B -m experiments.system_profile --logs results\v3\run.jsonl --output results\system_profile --warmup-frames 30

# Same-session A/B performance comparison (requires AC power and idle machine -> results/perf_ab/)
.\.venv\Scripts\python.exe -B -m experiments.perf_ab

# Output stability metrics (frame-step 1 replay JSONL of a steady single-person clip; formal run uses first 10 s of scene1)
.\.venv\Scripts\python.exe -B -m experiments.output_stability results\v3\steady.jsonl --start 0 --end 10 --output results\stability

# Score the five required system scenarios. Manifest is exported by Evaluation recording into the session directory (format in configs\scenarios_template.toml);
# exact commands are written to run_commands.txt in the same directory, see below
.\.venv\Scripts\python.exe -B -m experiments.scenario_score --config data\identity\eval\<session>\scenarios_manifest.toml --output results\system_tests\<session>\scenarios
```

### Identity Recognition Evaluation (Phone Photos)

After signing the consent form, volunteers take photos on their own phones; no in-app video recording is needed. Each person gets one folder whose name is their gallery name or alias (cannot be `Unknown`). People with an `enroll/` folder are enrolled; people without `enroll/` serve as unenrolled subjects.

```text
data/identity/photos/
  <enrolled_person>/
    enroll/frontal/     frontal photos, 5 recommended
    enroll/yaw/         left/right head turns, 2 recommended (left/, right/ also accepted)
    enroll/smile/       smiling photos, 2 recommended (expression/ also accepted)
    val/                arbitrary photos, used only for threshold calibration (tau)
    test/frontal/  test/yaw/  test/far/  test/dark/  test/occluded/
  <unenrolled_person>/
    val/  and/or  test/...
```

- `enroll/` must contain at least 5 usable photos with exactly one face and shorter face side ≥ 56 px, matching the app's `Enroll` rule. When all three pose folders are present, the main template draws 5 photos round-robin across frontal, yaw, and smile. Comparing frontal-only against mixed-pose templates requires 5 usable frontal photos.
- `val/` must contain at least 1 enrolled person and 1 unenrolled person. Take `val/` and `test/` at a different time or location from `enroll/`. Identical file copies cannot appear in two folders: the script checks file SHA1 and raises an error on exact duplicates. Near-duplicate burst shots are not caught automatically and should still be taken separately.
- Subfolder names under `test/` define the evaluation conditions; photos placed directly in `test/` are tagged `unspecified`. The face-size experiment uses only `test/frontal/` (or `unspecified`) photos with face width ≥ 112 px.
- Convert iPhone HEIC/HEIF photos to JPG first; EXIF orientation is handled automatically.

```powershell
# Dry run: outputs all results without modifying the app gallery or tau
.\.venv\Scripts\python.exe -B -m experiments.identity_photos data\identity\photos
```

```powershell
# Formal run: also writes the gallery and tau into the app (--replace-gallery clears other templates in gallery/ first)
.\.venv\Scripts\python.exe -B -m experiments.identity_photos data\identity\photos --apply --replace-gallery
```

A single run produces all six analyses under `results/identity/photos/`, using pseudonyms (`ID_k` / `UNK_k`) only:

1. `enroll/`: usable photo counts per enrolled person, skip reasons, and the 5 poses used in the main template.
2. `fit_threshold/`: fits `τ = (b + c) / 2` on `val/` only.
3. `evaluate/`: fixed-τ closed-set Rank-1, correct identification rate, FAR/FRR, breakdowns by condition and person, and FAR/FRR curves on `test/`.
4. `enroll_count/`: enrollment counts k = 1/3/5 (seed 42, up to 20 subsets) and frontal-only vs. mixed-pose comparison at k = 5.
5. `face_size/`: scales large-face test photos to target face widths of 112/64/32/24 px, centers them on a 1280×720 black canvas, and re-runs detection and recognition.
6. `align_ablation/`: A1 ablation on `val/`, comparing 5-point alignment against an unaligned square box crop from the same detection boxes.

The name-to-pseudonym map stays locally in `data/identity/photos_eval/pseudonyms.json`. Passing `--apply` also writes `configs/frozen/identity_photos.toml` recording τ, gallery version, and configuration. Any subsequent enrollment, replacement, or deletion (including clicking `Enroll` in the GUI) changes the gallery version and reverts the app to default τ (`provisional`), requiring this command to be re-run. [experiments/identity_eval.py](experiments/identity_eval.py) is the video-manifest version of the same evaluation; the photo workflow reuses its metric functions.

### System Scenario Recording and Evaluation (Evaluation recording)

1. Run `identity_photos --apply --replace-gallery` first so the app gallery matches the evaluated volunteers exactly. The names in the recording dialog then match the photo folder names, and the `ID_k` pseudonyms in scenario results match the identity evaluation.
2. Launch the GUI, click `Evaluation recording`, select two enrolled people (`P1`, `P2`) under `ENROLLED VOLUNTEERS`, and enter one **unenrolled** Scene 5 volunteer. Leave `Test duration` empty for formal recording; entering seconds runs a shortened test recording stored separately under `data/identity/eval/_test/`.
3. Click `Start recording` and follow the on-screen prompts to record the five scenarios (30 fps, saved to `data/identity/eval/<timestamp>/scene/`). GUI replay is paced to the video frame rate, so 30 fps is needed to verify the 25 FPS target. If the camera falls behind, the recorder warns and Scene 4 should be re-recorded:

| Scenario | Duration | Content | Automated Pass Criterion |
| --- | --- | --- | --- |
| scene1 | 20 s | First 10 s: P1 sitting still alone (also used for output stability); then P2 enters | Frames with exact face count ≥ 85% |
| scene2 | 20 s | Empty frame → P1 enters and stays → leaves | 0 empty frames with false boxes; also counts extra boxes while present |
| scene3 | 24 s | P1 turns head, walks away and returns, dims lights or uses side lighting | Overall detection coverage ≥ 70%; also reports coverage and uncertain/unavailable rates by condition |
| scene4 | 15 s | P1 and P2 move naturally in frame together | Each person confirmed with the correct identity on ≥ 80% of frames |
| scene5 | 15 s | Unenrolled volunteer moves naturally | Rejected as Unknown on ≥ 90% of frames, and 0 confirmed false accepts |

These pass criteria were fixed before recording and were not adjusted afterward:
- **scene1 (85%)**: while P2 walks into frame, several frames show only half a face and the count is temporarily off; 15% covers that transition.
- **scene2 (0 frames)**: any box in an empty frame is a false positive; no margin is allowed.
- **scene3 (70%)**: intentionally includes profile poses, distance, and dim light where D3 shows sharp recall drops, so the threshold is lower than scene1; per-condition coverage is reported separately.
- **scene4 (80%)**: requires detection, embedding, and validated τ to succeed together; the validated τ prioritizes zero false accepts and rejects some genuine matches, so the threshold is lower than pure detection.
- **scene5 (90% and 0 confirmed false accepts)**: unenrolled people must display Unknown rather than forced matches. The 10% margin covers only missed detections and embedding failures (kept in the denominator); a single confirmed false accept fails the scenario.

Scoring requires no manual bounding-box annotation, with three approximations: scene3 coverage counts any box in the frame as the target; scene4 checks whether both names appear in each frame and cannot catch a name swap between the two people; scene5 takes the highest-scoring box as the target in the single-person clip, while any enrolled name on any other box counts as a false accept. Scene 2 also reports frames missing a face while present, and scene4 fails if the same name appears on two faces in one frame. Use `experiments/annotate_boxes.py` to add target boxes if stricter scoring is needed.

4. After recording, reopen `Evaluation recording` and click `Export evaluation manifests`. The session directory receives `identity_manifest.toml`, `scenarios_manifest.toml`, `stability_segment.json`, and `run_commands.txt`.
5. Run the commands in `run_commands.txt` in order from the project root: reinstall the photo gallery and τ, replay all five scenes with `app.py live --no-gui --frame-step 1`, score with `scenario_score` (no manual boxes required; `--pseudonyms` reuses the photo evaluation pseudonyms), and run `output_stability` on the first 10 s of scene1. Results are written to `results/system_tests/<timestamp>/`.
6. Scene 2 enter/leave boundaries: when scored from prompt timestamps, the volunteer takes a few seconds to physically exit after the prompt appears, causing those frames to be miscounted as empty-frame false boxes. Formal results use frame-by-frame visual annotation of the video: frames with no visible part of the face are marked empty (body may remain), frames with the full face inside the frame are marked present, and boundary-clipped transition frames are excluded from scoring. The annotations are documented in `scenarios_manifest.toml` in the session directory; the original prompt-time manifest is preserved as `scenarios_manifest.prompt_times.toml` with its comparison results in `results/system_tests/<timestamp>/scenarios_prompt_times/`.
7. Performance: on AC power with other GPU-using apps closed, replay `scene4.mp4` (two people) three more times using the same `app.py live --no-gui --frame-step 1` command, saving logs to `logs/scene4_perf_r<k>.jsonl` without overwriting the scoring log. Summarize with `experiments.system_profile --logs <three logs> --output results/system_tests/<timestamp>/profile_scene4`. This measures headless throughput, which is an upper bound on window FPS. The demonstration is given live in the GUI without recording a demo video.

---

## 8. Unit Tests

The project uses Python's standard library `unittest` (no `pytest` dependency):

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests
```

---

## 9. Known Limitations

- **Missed detections on tiny, heavily occluded, and heavily blurred faces**: on WIDER FACE val (`score=0.5`), even the most accurate detector `SCRFD-10G@640` reaches only 0.1170 recall on `<16 px` tiny faces, 0.2041 on heavy occlusion, and 0.2947 on heavy blur (source: `results/D3/metrics.json`).
- **Gender label (dataset-defined) scope and demographic disparities**: outputs are UTKFace binary appearance labels and do not represent personal gender identity. On the UTKFace test set, `B2_regression` has lower accuracy on the `Asian` group (0.9067) than on other groups (0.9609–0.9731), and only 0.7500 on ages 0–2 (`Asian` test samples are 21.9% aged 0–2; sources: `results/P2_test/metrics.json`, `results/splits/utkface.csv`). In addition, `B2_regression` already reaches 95.05% validation accuracy, so calibrating at ≤5% error collapses `τ_g` to 0.5035 with almost no abstention. After comparing 1%–5% targets on the validation set, the target was tightened to ≤3% (`τ_g=0.9891`, accepting 2,972/3,210 on validation), causing ~7.4% of validation faces to display `uncertain` (source: `results/threshold_sensitivity/metrics.json`). This change happened after the P2 frozen test: `results/P2_test/` retains the original 5% rule (`τ_g=0.5049`), test-set numbers at 3% are descriptive only, and selection relied solely on the validation set.
- **Age uses only regression and group classification**: the optional extensions suggested in the assignment (ordinal regression or label distribution learning such as DLDL) were not implemented; the comparison of `B2_regression` vs. `B2_groups` is in `results/P2_test/`.
- **Small faces skip attribute estimation**: faces with box short side < 32 px (`[analysis] min_face_px`) still receive bounding boxes and identity matching, but display `unavailable (small face)` for age, gender label, and expression; distant crowd faces therefore produce no attribute outputs.
- **Within-split duplicates in expression test sets**: deduplication ran across splits only, keeping each release package intact internally. By file SHA1, BTFER (2,100 images) contains 162 exact-duplicate groups (341 files, i.e., 179 duplicates, 5 groups with conflicting labels), and AffectNet test has 5 groups (10 files, 2 with conflicting labels). These files are kept as released in the P3 metrics (sources: `results/splits/btfer.csv`, `results/splits/affectnet.csv`).
- **Facial expression class confusions and lower `neutral` recall**: `E1` frequently confuses `fear ↔ surprise` (71+66 cases on AffectNet test, 58+38 on BTFER) and `anger ↔ disgust` (57+56 on AffectNet test, 55+20 on BTFER), and `neutral` recall drops from 0.9675 / 0.9433 (`E0`) to 0.5675 / 0.5733 (source: `results/P3_test/metrics.json`). Expression labels describe visible facial configurations only and do not reflect internal emotional state.
- **AffectNet release split provenance**: images in Kaggle `affectnetaligned` are renamed and cannot be verified as official splits; in-domain numbers are comparable only under this project's split (source: `docs/method_notes.md`).
- **Small identity evaluation sample**: only 2 enrolled people and 1 unenrolled person, with 45 test photos. Zero test errors (Rank-1 30/30, FAR 0/15, FRR 0/30) only show that these individuals separate cleanly; true error rates may still be several percentage points. Comparisons for k = 1/3/5 and frontal vs. mixed enrollment showed no difference on this set. In the face-width scaling experiment (on a 1280×720 canvas), there were 0 errors at ≥32 px and 1/9 missed detection at 24 px with 8/8 detected faces classified correctly; the sample is too small to estimate failure rates reliably (source: `results/identity/photos/`). In scene4, `ID_1` fell below τ and displayed Unknown on 84/450 frames (81.3% confirmed, close to the 80% threshold; source: `results/system_tests/20261128_222758/scenarios/metrics.json`).
- **Only headless throughput was measured**: Scene 4 headless throughput (48.5 frames/s) is an upper bound on window FPS; GUI drawing and display overhead was not measured separately. With another program using the GPU in the background, the same video dropped to 21.0 frames/s (sources: `results/system_tests/20261128_222758/profile_scene4/`, `profile_all/`), so run demonstrations on AC power with other GPU programs closed.
- **Gap between photo evaluation and live video**: identity evaluation uses phone photos, which are usually sharper and better lit than webcam frames, so photo accuracy can exceed live camera performance. Live behavior is validated separately by the five system scenarios (especially scene3–scene5).
- **Frame-to-frame flicker without tracking**: face tracking and cross-frame identity association are prohibited by the assignment, so labels and age interval endpoints can still flicker across frames near decision boundaries (source: `docs/implementation_design.md`).
- **Heavy detection is not real-time on CPU alone**: `SCRFD-10G@640` alone has a median latency of 47.93 ms (20.9 FPS) on CPU, and adding attribute and identity modules slows it further. On CPU-only hardware, switch to `SCRFD-0.5G` or increase `frame_step` (source: `results/D4/metrics.json`).

---

## 10. Privacy, Consent, and Deletion

- Volunteers participating in enrollment or recording must first read and confirm the informed consent form: [docs/consent_form.md](docs/consent_form.md).
- **Local storage locations**: enrolled aliases and mean templates are stored locally in `gallery/templates.sqlite3` (SQLite `secure_delete` enabled; raw enrollment images are not saved); volunteer photos are in `data/identity/photos/`, and the name-to-pseudonym map is in `data/identity/photos_eval/`; scenario recordings, session manifests, and replay logs are in `data/identity/eval/`; calibration videos are in `data/identity/`; GUI replay and calibration logs are in `results/v1/` and `results/v3/`. All of these paths are excluded by `.gitignore` and are not committed with the code or results.
- **De-identification of evaluation outputs**: results under `results/identity/photos/` and `results/system_tests/` use only pseudonyms (`ID_k` / `UNK_k`) and check for leaked real names before writing `metrics.json`. No face images appear in the report.
- **Deletion procedure**: click `Delete` or `Clear gallery` in the GUI, or run `app.py delete --name <ALIAS>` / `app.py clear` to delete templates. After the course demonstration and assessment, manually delete volunteer photos, pseudonym maps, and recording session folders under `data/identity/`, along with logs under `results/v1/` and `results/v3/` containing aliases or personal replay data. The demonstration is conducted live without recording a demo video; if any recording is made separately, use it strictly within the consented scope and delete it afterward.
- **Intended-use boundary**: this application is strictly for controlled course demonstration and experimental evaluation. **It must not be used for surveillance, attendance tracking, access control, or any consequential automated decision-making.**

## Related Documentation

- [docs/implementation_design.md](docs/implementation_design.md): finalized development and experimental design
- [docs/method_notes.md](docs/method_notes.md): method selection rationales, ablations, and failure-case analysis
- [docs/results_summary.md](docs/results_summary.md): automatically generated summary of experimental results
- [docs/how_it_works.md](docs/how_it_works.md): pipeline and interface implementation guide
- [docs/design_changes.md](docs/design_changes.md): log of design revisions
- [docs/consent_form.md](docs/consent_form.md): volunteer informed consent template
