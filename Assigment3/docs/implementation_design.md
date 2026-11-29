# Assignment 3 Development and Experimental Design (Final Merged Specification)

This document is the single design reference for Assignment 3, merging the earlier `experiment_design.md` (experimental specification) and the Codex development plan. Earlier drafts are archived under `docs/archive/` and no longer used. Deadline: 2026-11-29.

**Deliver a working camera application that enrolls and recognizes identities first, then add apparent age, gender label (dataset-defined), and facial expression to the same application.** Data preparation and model training run in parallel. Select the submission configuration using validation sets and live replay, freeze it, and run formal tests according to the pre-specified protocol.

Each item is marked `[Required]` or `[Optional]`. Optional items are scheduled after the main pipeline and required workflows pass. Comparisons involving formal test sets are decided and frozen before first test evaluation; afterward only validation experiments or analyses of existing results may be added. If behind schedule, trim scope according to Section 11.

---

## 0. Current Status

| Item | Status |
|---|---|
| Application implementation (V1 identity enrollment/recognition/threshold calibration, V2 attributes, V3 Tkinter GUI/replay logs/resource monitoring) | Completed |
| Detection benchmarks and analysis (D0 SCRFD parity, D1–D5 WIDER FACE val) | Completed |
| Attribute data splits, deduplication, tight-crop padding selection, and 224×224 aligned caches | Completed |
| B2 (`B2_regression`, `B2_groups`) and E1 (weighted/unweighted/replicate fill) training and ONNX export | Completed |
| P2 (UTKFace test) and P3 (AffectNet test in-domain + BTFER cross-dataset) frozen tests | Completed |
| Display threshold calibration for current app config (`B2_regression` + `E1`) on validation sets (`results/v2/utkface_b2`, `results/v2/affectnet_e1`) | Completed |
| Unit tests (alignment, NMS, WIDER evaluation, attribute metrics, app config, identity, replay) | Covered and all passing |
| Formal identity recognition evaluation (phone photos: A1 alignment ablation, enrollment-count and face-size comparisons), script `experiments/identity_photos.py` | Completed (`results/identity/photos/`) |
| Five system scenarios (`Evaluation recording`, replay, automated scoring), 25 FPS detector confirmation, output stability | Completed (`results/system_tests/20261128_222758/`); frame rate verified via headless throughput, window FPS not measured separately |
| Technical report and demonstration | Report completed; demonstration switched to live GUI demo without recorded video |
| FG-NET; LFW (optional use TBD) | `[Optional]` datasets |

---

## 1. Global Rules (Must Hold at Every Stage)

1. **Split once.** Record sample paths, labels, split assignment, and SHA1 in `results/splits/<dataset>.csv`. Preserve official split provenance where available. After deduplication rules are finalized, generate the active manifest shared by all scripts.
2. **Select only on validation data.** Early stopping, model selection, hyperparameter tuning, and threshold calibration all use validation data. UTKFace test, AffectNet in-domain test, BTFER, identity test photos, and the five system scenarios are reserved for independent evaluation. Before testing, record the config, splits, thresholds, and planned comparisons in `configs/frozen/<id>.toml` and run once under that frozen protocol. WIDER official val serves as development benchmark and detector selection set (see Section 4).
   - Reruns are allowed in only two cases: (a) a confirmed bug in evaluation code; (b) an actual run deviated from the frozen config (e.g., mistyped threshold or wrong path), in which case restore the frozen values. Rerun only affected outputs.
   - Changing models, thresholds, or hyperparameters constitutes re-selection: run the new selection on validation data, while keeping the original frozen test report tied to the prior frozen protocol.
   - Before any rerun, notify the user of the bug, the governing frozen config, and which outputs will be rerun, then log the bug, fix, and updated results in `results/<id>/rerun.md`.
   - `metrics.json` records the effective config, weight versions, split manifests, and threshold sources. Identity metrics also record the active gallery version.
3. **Fix the offline detection config for attribute components.** Lock local `scrfd_10g_kps.onnx`, 640×640, score threshold 0.5, and NMS 0.4 in `configs/attribute_crop.toml`, following the resize, coordinate mapping, and `+1` convention verified in D0. Training, tuning, threshold calibration, in-domain testing, and cross-dataset testing share this config. Build caches after D0. Self-trained models use 224×224 5-point alignment with margin 0.25; pretrained baselines use their own crops and normalization. Self-trained models share BGR→RGB and ImageNet normalization across training, ONNX verification, and the app. Caches record the mapping among source images, target boxes, 5 landmarks, and crop status.
   - **Dataset input adaptation.** For confirmed tightly cropped single-face images, pad black borders before detection: `p` times original width on left and right, `p` times original height on top and bottom. Select `p` solely on the deduplicated AffectNet tuning set (package val) among 25%, 50%, 75%, and 100%, holding detector, score threshold, and NMS fixed. Pick the `p` with the highest single-face match rate (smallest `p` on ties). The mapped box center must fall inside the original image; otherwise count as match failure. Test sets do not participate in selection. Record the chosen `p` with the input version and config, and apply the same rule across offline training, tuning, formal testing, and app config validation for AffectNet and BTFER. Subtract left/top padding from boxes and landmarks to recover original image coordinates before matching and cropping. Raw scene images and camera frames run per-frame detection directly. Fallback to dataset-provided crops is restricted to offline components.
   - **Application config validation.** After Section 8 selects the app detector config, run one pass over the original attribute validation sets using the actual app pipeline. Both detector configs receive the same adapted inputs and run detection once each. Annotations are used only for post-hoc target matching. Report detection coverage under the given input adaptation, and compare age MAE, gender label macro-F1, and expression macro-F1 on samples matched with valid outputs by both pipelines. Calibrate `q`, `τ_g`, and `τ_e` on samples validly detected and predicted by the app config, and write them to `configs/app.toml` together with the weights, crop, and detector config. Existing predictions may be reused when input adaptation, models, and detector config are identical.
4. **Deduplication.** Check cross-split duplicates via perceptual hash (pHash). When a sample duplicates a formal test image, keep the test copy and drop it from train or tuning. When train and tuning overlap, drop from train. Handle overlap between the two expression test sets per Section 6. Save deduplication rules and exclusion counts.
5. **Count detection failures.** Use the full split manifest as the denominator; report target match successes, failures, fallbacks, and evaluable predictions. Samples falling back to dataset crops still count as detection failures, though they may enter valid attribute prediction metrics.
6. **No face tracking or cross-frame association** (explicitly excluded by the assignment). Frame rate reduction operates only at whole-frame granularity.
7. **Run locally only.** Call no cloud services.
8. **Do not commit** model weights, datasets, face images, embeddings, or galleries (`.gitignore` excludes `models/`, `data/`, `gallery/`; `results/` commits only de-identified summaries such as `metrics.json`, `summary.csv`, and plots).
9. **Fixed seed 42.** `[Optional]` Run main models on seeds 43 and 44 and report mean ± std.
10. **Report exact numerators and denominators.** Express small-sample identity and system test metrics as `k/n`, together with volunteer and session counts.

---

## 2. Final Application

```mermaid
flowchart LR
    V["Camera or video"] --> D["Detect face boxes, scores, and 5 landmarks"]
    D --> I["112×112 alignment → ArcFace → Identity"]
    D --> A["Model-specific crop → Apparent age & gender label"]
    D --> E["Model-specific crop → Facial expression"]
    I --> U["Boxes and labels per face"]
    A --> U
    E --> U
    U --> P["Live video, performance stats, and JSONL log"]
```

- Run detection once per processed frame. All three modules receive the same frame's detections, extract their own crops, and write outputs back to the matching `FaceResult`.
- When a model supports batching, infer all faces in the same processed frame in one batch. Fixed `batch=1` models run per face and are noted in performance records.
- Overlay display:
  - Every face shows a bounding box and detection confidence. Identity displays the name or `Unknown`.
  - Secondary labels show apparent age interval `[max(0, round(pred−q)), max(low, round(pred+q))]` (lower bound clamped to 0), expression and probability, and `gender label (dataset): …`. When `q` is uncalibrated, display a non-negative approximate point estimate.
  - Low-confidence classifications show `uncertain`; missing predictions show `unavailable`. UI and logs distinguish the two states.

---

## 3. Development Order and Acceptance

### Version 1 | Camera Identity Recognition `[Required]`

- Use existing SCRFD and `models/downloads/buffalo_s/w600k_mbf.onnx`. Align 5 landmarks to 112×112, RGB FP32 `(pixel−127.5)/127.5`, L2-normalize output embeddings. D0 can run in parallel with Version 1. [InsightFace ArcFace wrapper](https://github.com/deepinsight/insightface/blob/master/python-package/insightface/model_zoo/arcface_onnx.py#L28-L42)
- **Enrollment** follows the unified rule in Section 7. After explanation and consent, capture the first 5 qualifying frames in source-time order from camera or local video: exactly one detected face with a valid embedding, spaced ≥0.5 s apart. Average the 5 unit embeddings and re-normalize. Save name and mean template under `gallery/` (fewer than 20 people).
- **Recognition** uses cosine similarity and displays top-1 similarity when the gallery is non-empty. V1 local replay logs gallery version, top-1 candidate, and top similarity. During development, use `calibrate` on clips separate from enrollment to write a demo threshold to `configs/app.toml`, and verify on an independent clip. Formal thresholds come from validation photos per Section 7.
  - **Threshold.** When top similarity ≥ τ: display the name (`confirmed`) if τ came from validated calibration, or `<name> (default τ)` (`provisional`, development preview only) if using default τ. When < τ, display `Unknown`. Because τ depends on detection, alignment, and embedding settings—and in 1:N open-set recognition also on the gallery, where adding/removing anyone shifts false-accept behavior and newly enrolled people never appeared as validation probes—validated τ applies only when both recognition config and gallery version match calibration. Otherwise fall back to `recognition.default_tau` (default 0.40, a conservative rejection-biased development default; replaceable via `calibrate` in development or written by `experiments.identity_photos --apply` for formal evaluation). Status UI distinguishes default vs. validated thresholds; logs record current gallery version, calibrated gallery version, threshold source, and per-face state. Identity testing and the five formal system scenarios share the Section 7 gallery and paired validated threshold.
- **Deletion** via `python app.py delete --name X` or `python app.py clear`.
- **Acceptance**: enroll person A, restart the app, verify on frames separate from enrollment and calibration that A displays their name, unenrolled B displays `Unknown`, and when both appear together each label attaches to the right box. Repeat once with a local video.

```powershell
python app.py enroll --name PersonA --source 0
python app.py live --source 0
```

### Version 2 | Add Apparent Age, Gender Label (Dataset-Defined), and Facial Expression `[Required]`

- Integrate `genderage.onnx` and FERPlus first using the inputs, label ordering, and score definitions in Sections 5 and 6.
- Once B/E self-trained models are exported to ONNX, swap baselines via config. The app remains runnable with pretrained weights only. Before performance-based detector confirmation, fix active attribute models using their offline validation sets and document per-head validation metrics and rationale. Shared age/gender models prioritize age MAE alongside gender macro-F1; expression prioritizes macro-F1.
- Calibrate `q`, `τ_g`, and `τ_e` for the active models and detector config via Sections 1, 5, and 6. If models or detector config change before freezing, rerun affected measurements and calibrations.
- **Acceptance**: with two people in frame, verify attributes match each box, toggle every module switch once, and check interval, `uncertain`, and `unavailable` states.

### Version 3 | GUI, Replay, and Performance `[Required]`

- **Tkinter window** (standard library): start/stop, input source selection, module toggles, enrollment, deletion, and gallery clear. Status bar shows FPS, per-stage latency, CPU/memory, and GPU utilization/VRAM (when NVML is available; `N/A` otherwise).
- Replay via `python app.py live --source video.mp4 --no-gui --log out.jsonl`. Every source frame logs frame index, source time, and `processed`; processed frames additionally log stage timings, boxes, detection scores, model outputs, and displayed states. Identity display and gallery validation state follow Version 1. Videos use media time; timings use a monotonic clock.
- **Whole-frame step reduction** defaults to frame step 1. When a frame is processed, update the full image and its boxes together. When skipped, retain the last complete processed frame and boxes and log `processed=false`.
- **Acceptance**: complete enroll, recognize, and delete in the same app. Replay the same video twice with identical config and gallery, comparing boxes and displayed labels by frame index.

---

## 4. Detection Evaluation (WIDER FACE val)

**Candidates and rationale**: SCRFD-10G, SCRFD-0.5G, YuNet.
- SCRFD is the assignment-recommended detector family with multiple compute budgets for studying speed–accuracy trade-offs.
- YuNet is tiny and CPU-only, representing laptops without a discrete GPU.
- WIDER official val serves as the public detection benchmark and D2 detector candidate selector. Record models, input sizes, thresholds, and evaluation rules before the first full run, and state in the report that WIDER val participated in selection. Final app behavior is checked on independent footage in Sections 7 and 8.

| ID | Description | Priority |
|---|---|---|
| D0 | **SCRFD inference parity check (gate before D1)**; see below | Required |
| D1 | 640×640 letterbox, candidate score threshold 0.02, NMS 0.4 for all three models, keeping native NMS conventions (YuNet `top_k=5000`). Compute Easy/Medium/Hard AP and PR, verified against the Python reference below. Published figures are diagnostic only; investigate and document causes if deviation reaches ~1 AP point | Required |
| D2 | 320/480/640 × three models; 960 `[Optional]`. AP follows D1; latency follows D4; reuse D1 640 predictions. Screen 2–3 SCRFD candidates on the AP–latency curve; measure app FPS per Section 8 | Required |
| D3 | Report recall grouped by face height, pose, occlusion, etc. Group images by valid face count (1, 2–5, 6–20, >20), treating all valid faces in each group as GT positives and invalid boxes as ignore regions. Use raw score 0.5 for P/R and grouped recall, and 0.02 candidates for grouped AP PR sweeps | Required |
| D4 | Raw score 0.5, NMS 0.4. Preload 200 fixed images and cycle in identical order. 50 warmups, 500 timed runs; report median and p95 per-frame detection latency. Report CPU for all three and GPU for SCRFD. Run separately from training | Required |
| D4+ | Break SCRFD latency into preprocess, inference, and postprocess | Optional |
| D5 | Pick 1 typical failure image each for small faces, large pose, and heavy occlusion (green GT, red predictions) and explain causes; expand to 4 per category if time permits | Required |

**D0 SCRFD inference parity check**. Reference InsightFace's ONNX example `detection/scrfd/tools/scrfd.py`. Place a pinned copy at `tests/third_party/scrfd_ref.py`, recording the upstream commit and retaining the header and Apache-2.0 license; note removal of unused `import onnx`. [ONNX inference example](https://github.com/deepinsight/insightface/blob/master/detection/scrfd/tools/scrfd.py) · [Directory license](https://github.com/deepinsight/insightface/blob/master/detection/scrfd/LICENSE)
1. **Unify ONNX inference conventions.** Truncate SCRFD resized dimensions with `int()` and rescale coordinates by `det_scale = new_height / orig_height`. SCRFD NMS area and intersection width/height use `+1` and default threshold 0.4, matching InsightFace's ONNX example. YuNet may share the padded canvas, maps coordinates by its own x/y scales, and uses OpenCV's built-in NMS. Verify boxes and 5-point alignment in the demo after updates.
2. **Mandatory decode check.** Pin ~20 WIDER val images (landscape, portrait, varied face sizes) in a manifest. Run 10G and 0.5G on CPU with the same local ONNX model and identical 640×640 letterboxed canvas. Verify normalized input tensors first, then feed identical raw ONNX outputs into both the reference and project decode paths. Compare pre-NMS candidates (score ≥ 0.02) in stride/anchor order: counts and scores must match, and box/5-point max abs error must be < 1e-3 px. Isolate any discrepancy along input tensor, raw output, filtering, or decode order.
3. **Mandatory NMS unit test.** Verify retained indices on synthetic overlapping boxes with distinct scores, including few-pixel boxes, checking against hand-computed `+1` expectations and the reference implementation.
4. **End-to-end check.** Run both paths directly on the same raw images and record final box counts and 1-to-1 differences (reference tolerance: IoU > 0.99, score diff < 1e-4). Document any differences from scaling, coordinate mapping, or tie ordering. Items 2 and 3 gate D1.

InsightFace's published evaluation uses `test_widerface.py`, PyTorch `.pth`, and mmdet; public `test_cfg` for 10G KPS and 500M KPS uses NMS IoU 0.45 via MMCV, whereas our D1 uses the ONNX example's `+1` and 0.4. Document this inference-chain and NMS difference when interpreting gaps from published AP. [WIDER eval entry](https://github.com/deepinsight/insightface/tree/master/detection/scrfd#widerface-evaluation) · [10G KPS config](https://github.com/deepinsight/insightface/blob/master/detection/scrfd/configs/scrfd/scrfd_10g_bnkps.py#L217-L233) · [500M KPS config](https://github.com/deepinsight/insightface/blob/master/detection/scrfd/configs/scrfd/scrfd_500m_bnkps.py#L200-L216)

**D1 evaluator parity check**. Place the same upstream commit's `mmdet/core/evaluation/widerface.py` at `tests/third_party/widerface_ref.py`, preserving attribution, Apache-2.0 license, and compatibility notes (replacing deprecated `np.int`/`np.float` for NumPy 2). Both implementations assign precision 0 when a PR point has zero valid predictions, avoiding 0/0. Invoke `wider_evaluation(pred, gt_path, iou_thresh=0.5)` inside a `__main__` guard on Windows.
Using saved full 10G raw predictions from D1 grouped by event and image basename as score-descending `(x,y,w,h,score)` arrays (empty arrays for no-detection images), run the reference on the four MAT files in a temporary directory. Both sides read independent prediction copies for global min-max normalization. Unrounded Easy/Medium/Hard APs must be finite with absolute difference < 1e-6 on the 0–1 scale. Record both outputs in `metrics.json` and retain raw scores for D3. [Python reference evaluator](https://github.com/deepinsight/insightface/blob/master/detection/scrfd/mmdet/core/evaluation/widerface.py#L322-L450)

The base WIDER MAT lists boxes and attributes by event and image. D1 reads 1-based positive indices from the difficulty MATs and matches using reference `+1` IoU at 0.5. Predictions match highest-IoU GT in descending score order; annotations outside the difficulty subset act as ignore regions; duplicate hits on valid GT count as false positives; missed GTs stay in the recall denominator. D3 reads base MAT attributes and `invalid` flags, reporting valid GT counts per group. Crowd-size grouping counts images with at least one valid GT and reports zero-GT image count separately. Face-height bins are `<16`, `[16,32)`, `[32,64)`, `[64,128)`, and `≥128` px. [WIDER reference matching](https://github.com/deepinsight/insightface/blob/master/detection/scrfd/mmdet/core/evaluation/widerface.py#L235-L296)

**A1 alignment ablation** `[Required]`. Using the main gallery's 5 enrollment photos and all validation photos, build both crops from the same detection results. The unaligned baseline takes a square centered on the detection box with side `max(w,h)` and bilinearly resamples from the raw image to 112×112 (black border outside bounds). Hold samples, embedding model, and template rules fixed; compare closed-set Rank-1 and genuine match similarity. Compare recognition both at the app threshold (fitted on aligned validation probes, favoring the aligned branch) and at each branch's own validation-calibrated τ. Use validation photos only, keeping test photos for final evaluation. Output to `align_ablation/` via `experiments/identity_photos.py`. `[Optional]` Expression alignment ablation on AffectNet tuning set.

---

## 5. Apparent Age and Gender Label (Dataset-Defined)

### Data `[Required]`
- Prefer **UTKFace original in-the-wild images** to evaluate raw-image detection coverage and imaging conditions. If unavailable, use the aligned release listed in the assignment consistently across splitting, training, and evaluation, labeling coverage as pre-cropped input.
- The official 68-landmark download link is dead (verified 2026-11-18); neither 68 landmarks nor unverified third-party mirrors are used. Detect on raw images with the fixed offline config; accept as target only when exactly one face is detected, counting zero or multiple detections as match failure in the coverage denominator. Single-face matching is an approximation that could pick the wrong person if another face is missed; note this in limitations. For tightly cropped aligned inputs, apply Section 1 padding before detection and map boxes/landmarks back; offline components may fall back to known single-face original crops, counted per Section 1. [UTKFace official notes](https://susanqq.github.io/UTKFace/#parse-landmarks)
- Deduplicate using SHA1 and pHash (Hamming distance ≤ 4). Exclude duplicate groups with conflicting age, gender, or race labels and log exclusions. Stratify 70/15/15 by age group and gender label with seed 42. Write split manifests before detection and cropping; keep detection failures in the manifest for coverage calculation.
- UTKFace has no identity labels, so the same person can appear in both train and test; document in limitations.
- Age groups: 0–2, 3–9, 10–19, 20–29, 30–39, 40–49, 50–59, 60–69, 70+.

### Models
| ID | Description | Priority |
|---|---|---|
| B0 | Local InsightFace `genderage.onnx`. Square crop of side `1.5 × max(w,h)` centered on box, bilinearly resized to 96×96 with black border, RGB FP32 0–255 (in-graph normalization). Multiply age output by 100 and keep float for metrics. Permute the first two gender logits to UTKFace order `0=male, 1=female` before softmax. Pretraining data may overlap with UTKFace. [Wrapper](https://github.com/deepinsight/insightface/blob/master/python-package/insightface/model_zoo/attribute.py#L23-L87) · [Label mapping](https://github.com/deepinsight/insightface/blob/master/python-package/insightface/app/common.py#L41-L45) | Required |
| B2 | ImageNet-pretrained MobileNetV3-Large, multi-task: shared backbone + gender head + age head. Compare two age heads: **L1 regression** and **age-group classification**. For classification, point estimate equals each group's training median age (70+ is open-ended with no midpoint). AdamW, cosine LR, up to 30 epochs, early stopping on val MAE, mixed precision; augmentations: horizontal flip, mild color jitter, ±5% shift/scale | Required |
| B2-DLDL | Output range covering UTKFace 0–116 yr, Gaussian label distribution σ=2, KL loss + L1 on expected value | Optional |
| B2-ConvNeXt | Swap backbone to ConvNeXt-Tiny on the best age head to compare accuracy and latency | Optional |
| B1 | Frozen ArcFace embedding + linear head | Optional |
| FG-NET | All 1,002 images used solely for cross-dataset testing, no training or tuning (not comparable to leave-one-person-out literature scores) | Optional |

MobileNetV3-Large is a compact CNN with torchvision pretrained weights; multi-face real-time speed is governed by full-application benchmarks.

### Metrics `[Required]`
- **Age**: MAE, RMSE, per-group MAE, age-group confusion matrix; MAE broken down by gender label and UTKFace race label (for demographic disparity analysis).
- **Gender label**: per-class precision/recall/F1, confusion matrix; recall broken down by race and age group.
- **Coverage**: denominator is all split manifest samples; report matched and failed counts. Compute MAE and classification metrics on valid crops.
- **Imaging conditions**: define bins on validation for face size, crop brightness, Laplacian variance, and 5-point yaw proxy, then report test MAE and counts per bin (separating missing-landmark samples for yaw proxy).
- `[Optional]` Changes under synthetic perturbations (downscale to 32 px, darken, blur, lower-face occlusion); bootstrap confidence intervals.

### Uncertainty `[Required]`
- **Age interval**: set `q` to the 80th percentile of validation absolute error. For predicted age `a`, both UI and test coverage use `[low, high]` with `low = max(0, round(a−q))` and `high = max(low, round(a+q))` (clamped at 0); test also reports mean interval width. `[Optional]` DLDL computes `q` on normalized residuals with half-width `q × predicted std`, rounded identically.
- **Gender label**: use max softmax probability. On validation, choose the smallest `τ_g` (with non-empty accepted set) keeping accepted error rate ≤ 3% (originally ≤ 5%; because `B2_regression` reaches ~95% val accuracy, 5% collapsed `τ_g` to ~0.50 with almost no abstention, so after comparing 1%–5% on val it was set to 3%, `τ_g ≈ 0.9891`; see `results/threshold_sensitivity/`). Display `uncertain` below `τ_g`, or on all faces if no threshold exists. Test reports acceptance rate, accepted accuracy, and risk–coverage curve, with detection coverage reported separately.

---

## 6. Facial Expression

### Data `[Required]`
1. After downloading, inspect and report AffectNet (Kaggle aligned release) and BTFER: folder layout, class IDs, per-split per-class counts, image sizes, alignment status, and a 16-image contact sheet per dataset before proceeding.
2. **Use the seven classes shared by both test sets** (`neutral`, `happy`, `sad`, `surprise`, `fear`, `disgust`, `anger`). Verify raw label mappings, drop `contempt` and any other classes, and apply one label order across training and both tests.
3. **Splits**:
   - Use the assigned Kaggle release `yakhyokhuja/affectnetaligned`. As documented on its page, it is a renamed subset without official split manifests, so keep its train/val/test as-is: train for training, val (~100/class) as **tuning set**, test as in-domain test. Note release provenance in the report and do not compare in-domain scores directly against literature benchmarks.
   - Package classes are numbered 0–7; manually inspect 16 images per class to verify the mapping before writing config.
   - Deduplicate train and tuning against both test sets and against each other via pHash. If AffectNet test and BTFER share images, keep them in AffectNet test and exclude overlaps from independent BTFER scoring, recording per-class exclusion counts.
   - Use BTFER's official test split if present, or the entire release if single-partition; evaluate only. Verify class coverage before freezing. Both test sets share E1 weights, fixed offline config, and `τ_e` calibrated on AffectNet tuning set.
4. **Preprocessing**. Run the fixed detector per Section 1 with uniform padding for confirmed tight-cropped AffectNet/BTFER faces. If padded detection still fails to match a target, offline components may fall back to the dataset crop resized to model input and count it as fallback. Report target matches, detection failures, fallbacks, and unavailables by padding setting.

### Models
| ID | Description | Priority |
|---|---|---|
| E0 | Pretrained FERPlus ONNX. Unaligned box crop per A1 resized to 64×64 grayscale FP32 (0–255; dataset crop on fallback). Drop `contempt` logit, permute to the unified 7 classes, then apply softmax. Both AffectNet and BTFER are external data for this zero-training baseline. [FERPlus model card](https://github.com/onnx/models/blob/main/validated/vision/body_analysis/emotion_ferplus/README.md#inference) | Required |
| E1 | ImageNet-pretrained MobileNetV3-Large fine-tuned on 7 classes at 224 input. **Inverse-frequency-weighted cross-entropy** + label smoothing 0.1; select checkpoint by tuning-set macro-F1 | Required |
| E1-ablation | Remove class weights while keeping smoothing, split, seed, and training settings identical; compare on tuning set only | Required |
| E1-ConvNeXt | Swap backbone to ConvNeXt-Tiny | Optional |
| Calibration | Temperature scaling on tuning set; report ECE before and after | Optional |
| E2 | Frozen ArcFace embedding + logistic regression | Optional |

Count actual class frequencies in the release first. Inverse-frequency weighting targets minority-class contribution; judge effectiveness by validation balanced accuracy and macro-F1 against the unweighted ablation.

### Metrics `[Required]`
Report per test set: accuracy, balanced accuracy, macro precision/recall/F1, per-class recall, row-normalized confusion matrix, and top-5 confusion pairs. For each model, calibrate `τ_e` on all valid AffectNet tuning predictions as the `ceil(0.8 × n)`-th largest max probability (accepting `>= τ_e`, ties included; mark unavailable if zero valid predictions). Report acceptance rate and accepted error rate within valid predictions, plus detection coverage separately. Recalibrate app display thresholds under the active app config per Section 1.

---

## 7. Identity Recognition and Unknown Rejection

### Capture `[Required]`
- Identity data comes from volunteers' own phone photos rather than in-app video recordings. Each volunteer signs the consent form first and gets a folder `data/identity/photos/<name>/`, where the folder name is the gallery name. People with `enroll/` are enrolled; people without it serve as unenrolled subjects.
  - **Enrollment photos** `enroll/frontal|yaw|smile/`: recommended 5 frontal, 2 left/right yaw, 2 smiling. Only photos with exactly one face and shorter face side ≥ 56 px qualify, matching the app's `Enroll` rule. At least 5 usable photos are required. With all three pose folders present, the main template draws 5 photos round-robin across frontal, yaw, and smile; 5 usable frontal photos are required for the frontal-only vs. mixed comparison.
  - **Validation photos** `val/`: used only to calibrate `τ`; must include at least 1 enrolled person and 1 unenrolled person.
  - **Test photos** `test/frontal|yaw|far|dark|occluded/`: subfolder names define conditions; files directly in `test/` are tagged `unspecified`. Unenrolled volunteers also provide test photos.
  - Capture validation and test photos at a different time or location from enrollment to avoid near-duplicates across sets. Convert HEIC/HEIF to JPG first; EXIF orientation is applied on load.
- **Why photos**: the assignment requests multiple images per person across expressions, poses, and lighting. Volunteers can take photos independently without scheduling multiple recording sessions, and folder layout cleanly separates splits. The trade-off is sharper image quality than a laptop webcam, so live recognition is verified separately in Section 8 Scenarios 4 and 5.
- The script logs per-photo detection and extraction status (no face, multiple faces, small face, extraction failed). The face-size experiment uses only `test/frontal` (or `unspecified`) photos with original face width ≥ 112 px. Photos stay local and are deleted per the consent form.

### Unknown Probes `[Required]`

1. Prefer distinct unenrolled individuals for validation and test, both outside the gallery. With 4 people, assign 2 enrolled, 1 validation-only unenrolled, and 1 test-only unenrolled. Validation, test, and formal system scenarios share the main gallery, with threshold recorded alongside gallery version, detection, alignment, and embedding settings.
2. With fewer volunteers, the same unenrolled person may appear in both validation and test using separately taken photos, documented in the report. A single-person gallery focuses on recognition and rejection; if material is missing for two-enrolled or unseen-unenrolled scenarios, document the limitation and unverified requirement separately.
3. `[TBD]` Public research datasets (e.g., LFW) may only supply unenrolled probes with disjoint validation/test identities. Formal system unenrolled scenarios must use consenting live volunteers.

### Methods
- `[Required]` `w600k_mbf` (MobileFaceNet trained with ArcFace loss) + mean template + cosine similarity.
- `[Optional]` `w600k_r50` comparison and multi-embedding template comparison. Calibrate each embedding/template scheme separately on validation photos and freeze before testing.

### Thresholds and Metrics `[Required]`
- Component recognition metrics use probes with successful feature extraction as the denominator. An enrolled probe scoring `< τ` is a false reject; `>= τ` splits into correct identification and wrong identity. Each unenrolled probe queries the full gallery once, counting as a false accept if top similarity `>= τ`. FAR = false accepts / valid unenrolled probes; FRR = false rejects / valid enrolled probes. Report detection/extraction failures separately along with valid probe coverage over all photos.
- **Select `τ` on validation photos only.** Let `b` be the highest similarity among valid unenrolled probes and wrong-identity top-1 enrolled probes; let `c` be the lowest similarity among correct top-1 enrolled probes strictly above `b`. Set `τ = (b+c)/2` to prioritize zero validation false accepts and wrong identities while keeping maximum genuine margin. Record `b`, `c`, and `τ`.
- If validation lacks usable unenrolled probes or has no correct match above `b`, report threshold unavailable with the reason, refuse to write app config, and mark formal identity acceptance unverified.
- **Evaluate test photos with the formal gallery and fixed `τ`.** Report closed-set Rank-1, correct identification, FRR, FAR, wrong identity, and valid probe coverage as `k/n`, plus breakdowns by condition and person. Record volunteer count, gallery size/version, model, and threshold. FAR/FRR–τ curves describe sensitivity only; the operating point stays at the validation value.
- With `--apply`, the script writes the gallery to `gallery/` (`--replace-gallery` clears other templates first), writes `τ` to `configs/app.toml`, and saves `configs/frozen/identity_photos.toml`. After writing, it verifies every stored template against the evaluated template (cosine ≥ 0.9999). All outputs use `ID_k` / `UNK_k` pseudonyms; the name map stays in `data/identity/photos_eval/pseudonyms.json`.

### Sensitivity Factors (On Test Photos Using Main Gallery and Validation `τ`)

- `[Required]` Breakdown by condition (frontal / yaw / far / dark / occluded).
- `[Required]` Enrollment count sensitivity anchored at formal k=5, comparing k=1 and k=3 (k=10 `[Optional]`). Draw up to 20 distinct subsets per feasible k from all usable enrollment photos with seed 42, recording actual draw counts and mean ± std. Log substituted templates separately and interpret results as sensitivity of the fixed operating point to enrollment inputs.
- `[Required]` At k=5, compare frontal-only vs. mixed (frontal + yaw + expression) templates under the same fixed operating point and test photos.
- `[Required]` Take `test/frontal` (or `unspecified`) photos with raw face width ≥ 112 px, proportionally rescale the whole image to target face widths ~112/64/32/24 px, center on a 1280×720 black canvas (matching webcam size so the detector scales it identically to 640 px), and re-run detection and recognition. Use the same photo set across sizes and report detection coverage and correct-identification/rejection rate over all photos.
- `[Optional]` Synthetic darkening and synthetic occlusion.

---

## 8. System Evaluation `[Required]`

### Five Required Scenarios (Assignment Section 6.2)
- Run `identity_photos --apply --replace-gallery` first so the app gallery matches the evaluated volunteers, then record all five scenarios via GUI `Evaluation recording` (`data/identity/eval/<timestamp>/scene/`). Select two enrolled volunteers (`P1`, `P2`) from the gallery list and enter one unenrolled Scene 5 volunteer. Recordings are independent of identity photos. If the Scene 5 volunteer appeared only in validation photos, independent rejection still holds and is noted in the report.
- Expected behavior and pass criteria are fixed in the recording script: segment start/end times, expected face counts, present identities, and conditions are saved with the session and exported to `scenarios_manifest.toml`. The exported `run_commands.txt` reinstalls the photo gallery and `τ`, replays all five clips headless at frame step 1, scores them (`scenario_score --pseudonyms` reusing photo pseudonyms), and computes stability. Scoring uses actual JSONL display states.
- No manual target boxes. When target boxes are provided, match 1-to-1 by descending IoU (≥ 0.5). Without boxes: single-person scenes use the sole box; Scene 1 compares box count to expected count; Scene 2 counts boxes on empty frames and extra boxes while present; Scene 4 checks per frame whether both names appear and fails if a third confirmed name appears (cannot detect a name swap between P1 and P2; use `experiments/annotate_boxes.py` if boxes are needed). Manual per-frame boxing was omitted as overly time-consuming and unnecessary for single-person and count scenarios.

| Scenario | Metric |
|---|---|
| Single / multiple faces | Fraction of frames where detected face count equals annotated count |
| Enter / leave frame | Count of frames with boxes after everyone has left; extra boxes on position-annotated frames while someone is present |
| Pose, distance, illumination | Per-condition detection coverage, `uncertain` rates within valid gender and expression outputs, and `unavailable` counts |
| Two enrolled people simultaneously | Per-person correct-name display `k/n` over annotated target faces (missed detections stay in denominator) |
| Unenrolled person appears | Correct rejection `k/n` over annotated target faces (numerator requires matched target, valid embedding, and `Unknown` due to score < validated `τ`; misses stay in denominator) |

Both formal identity scenarios require the validation-photo threshold paired with the active gallery and recognition config; without it, both are marked unverified. Report results as an Expected / Actual / Pass table with exact counts. The demonstration was originally planned as a GUI screen recording of Scenes 4 and 5, but changed to a live GUI demo covering multiple people, attribute overlays, identity matching, and Unknown with consenting volunteers only.

### Performance Profiling
- Assignment Section 6.1 requires FPS, end-to-end latency, memory, CPU/GPU utilization, and qualitative stability. Measured in two parts:
  - **Headless throughput** (completed, `results/perf_ab/`): 6 configurations alternated in one session (baseline vs. self-trained, shared vs. unshared attribute crop, ORT memory arena, 10G@480, CPU-only) on a 6-face synthetic video, reporting throughput, latency, and per-stage timings.
  - **Two-person scenario measurement**: originally planned as GUI replay of Scene 4 (two enrolled people, 15 s) for window FPS; changed to three headless replays of Scene 4 (all modules enabled, frame step 1, AC power, other GPU apps closed) aggregated by `experiments.system_profile`, giving an upper bound on window FPS. Reusing Scene 4 avoids extra volunteer recordings and keeps two enrolled people in frame throughout.
- Report actual window update FPS, frame-read-to-window-commit latency, capture read time, and per-stage timings (median and p95), along with execution provider per model, CPU%, memory, GPU utilization, and VRAM (recording actual device if CUDA is unavailable). Run separately from training.
- Window FPS replays at source frame rate and counts unique committed frames; because GUI replay is paced to source FPS, scenarios are recorded at 30 fps so the 25 FPS target is testable. The recorder warns if the camera drops behind, and Scene 4 must be re-recorded. Record source resolution and FPS.
- **Detector confirmation**: start with `SCRFD-10G@640` (highest WIDER Medium AP among D2 candidates). Keep it if Scene 4 reaches 25 FPS; otherwise retest `SCRFD-10G@480` and pick the higher FPS if both fall below 25. Measured headless throughput is 48.5 frames/s, so `SCRFD-10G@640` is kept. Switching detectors invalidates attribute signatures (requiring `q`, `τ_g`, `τ_e` recalibration per Section 1) and requires re-running photo identity evaluation for `τ`.
- `[Optional]` Compare detection-only vs. full pipeline and frame step 1/2/3 on the same replay.

### Output Stability

Measured on the first 10 s of Scene 1 (scripted as P1 sitting still alone) using frame-step 1 replay logs, without recording an extra clip. Only valid outputs on the target face enter calculations. For identity, facial expression, and gender label (including `Unknown` and `uncertain`), divide label transitions across consecutive valid frame pairs by the sum of source-time deltas across those pairs. For apparent age, report point-estimate standard deviation (`ddof=0`) and the fraction of adjacent interval-displaying frame pairs where either endpoint changed (`N/A` if no valid pairs). Missed detections and missing outputs are counted separately; non-adjacent valid segments are not bridged. Document Stage 2 stability requirements, fixed preprocessing and per-frame confidence choices, and the no-tracking constraint in `method_notes`.

---

## 9. Privacy, Consent, and Terminology `[Required]`

- `docs/consent_form.md` specifies what enrollment stores (name and template) and what formal experiments store separately (identity photos, scene videos, name-to-pseudonym map, and evaluation logs), including purpose, retention, and deletion, restricted to course demonstration and assessment. Photos, enrollment, scene recordings, and demo videos have separate consent checkboxes.
- Gallery stays in local `gallery/`, with per-person deletion and clear-gallery support. Raw captures and per-frame identity logs stay local; the submission package includes only code, de-identified summary results, and documentation. Handle demonstrations per Section 8.
- Use consistent terms across the report, README, and UI: `apparent age`, `dataset-defined gender label`, `facial expression` (not emotion). Do not frame the app for surveillance, attendance, or access control.
- InsightFace models are non-commercial research only and not redistributed; README documents every model's source and license.

---

## 10. Files and Deliverables

| Path | Responsibility |
|---|---|
| `app.py` | `enroll` / `live` / `delete` / `clear` subcommands; launches Tkinter GUI when run without a subcommand |
| `src/recognition.py`, `src/gallery.py` | Embeddings, templates, gallery storage, matching |
| `src/pipeline.py`, `src/attributes/`, `src/monitor.py` | Per-frame processing (batched model calls); timing and resource stats |
| `src/data/`, `src/eval/` | Dataset loaders and split manifests; WIDER evaluator and metrics |
| `train/` | Attribute training and ONNX export; checks ONNX vs. PyTorch on identical FP32 inputs at batch=1 and batch=2 (max abs diff < 1e-3) |
| `experiments/` | One script per experiment, reusing app model wrappers |
| `tests/` | Checks for alignment, D0 decode and NMS, WIDER evaluation, metrics, thresholds, and intervals |
| `configs/*.toml`, `configs/app.toml`, `configs/frozen/` | Experiment configs, app config, formal frozen configs; runnable sample configs with relative local paths and no volunteer data |
| `results/<id>/` | `metrics.json` with effective config, weights, manifests, seeds, versions, and devices, plus per-sample CSVs, plots, and logs |
| `docs/method_notes.md` | Method and selection rationales, Stage 2 stability evaluation, annotation/demographic limitations, and typical failures |
| `docs/results_summary.md` | Report tables auto-generated from `metrics.json` files |
| `README.md` | Setup (including CPU fallback), model/data acquisition and licenses, pretrained run commands, self-trained export/switching, photo identity evaluation, scenario recording/scoring, limitations, consent and deletion |

---

## 11. Schedule

| Dates | Main Track (Application) | Parallel Track (Data & Experiments) |
|---|---|---|
| 11-18 – 11-19 | Version 1: obtain consent and complete dev acceptance with existing detector | Prepare UTKFace / AffectNet / BTFER / FERPlus; run D0 and WIDER eval smoke checks |
| 11-19 – 11-20 | Version 2: integrate pretrained baselines | Lock WIDER benchmark config; run D2–D5 after D1 parity passes. Start UTKFace crops, B0 validation, and B2 smoke training after D0 |
| 11-20 – 11-22 | Validate and wire available self-trained models | Audit expression sources/splits; complete E0, E1 tuning, and offline model selection. Prepare consent form and scenario sheets |
| 11-22 – 11-23 | Version 3: GUI, replay, timings; freeze active attribute models | Benchmark and pick detector on independent two-person validation video; run app validation and display threshold calibration |
| 11-23 – 11-24 | Record S1 with chosen config to build formal gallery; calibrate `τ` on S2 | Save A1 raw frames; record and annotate S3 and five independent system scenarios |
| 11-25 | Freeze formal experiment configs; run system with S1 gallery and S2 threshold | Run UTKFace, AffectNet, BTFER, S3, and five system scenarios; complete performance and stability summaries |
| 11-25 – 11-26 | Optional validation experiments or deeper analysis if time allows | Compile tables and failure cases |
| 11-26 – 11-28 | README, method_notes, demonstration prep | Report |
| 11-29 | Submission | |

The two-person selection video and S1/S2/S3 video sessions in rows 11-22 – 11-25 represent the original plan, later replaced by phone photos and scenario recordings as noted below.

Progress note: by 11-25, D0–D5, P2, P3, and app V1–V3 were complete, while identity and system evaluation waited on volunteer capture. Starting 11-27, identity capture switched to volunteer phone photos (Section 7), system evaluation recorded only the five scenarios, window FPS / detector confirmation used Scene 4 replay, and output stability used the first 10 s of Scene 1 (Section 8); separate S1/S2/S3 video sessions and standalone performance/selection videos were dropped. Rationale is in `design_changes.md`.

If behind schedule, first drop 960 input, k=10, extra seeds, and timing breakdowns, and keep 1 failure image per D5 category. Prioritize a runnable pretrained build, in-domain and cross-dataset expression tests, and the five system scenarios. If full E1 training cannot finish in time, switch before viewing test results to a fixed class-stratified subset of AffectNet package train and record its size and seed.

---

## 12. Open Items (Closed)

All items open at project start are now resolved: volunteer pool is 2 enrolled and 1 unenrolled; no public face dataset was used for unenrolled probes; tests use `unittest` (`python -B -m unittest discover -s tests`) without adding pytest. Original list kept below for record.

1. Number of volunteers, and whether anyone is willing to participate solely as an unenrolled volunteer (validation/test photos or Scene 5 only).
2. Whether to use a public research face dataset (e.g., LFW) solely for unenrolled probes.
3. Additional dependencies confirmed per stage: SciPy for D1 MAT loading, `onnx` and `onnxscript` for exporting trained models, optional pytest for tests, plus any dependencies needed by optional extensions or profiling.
