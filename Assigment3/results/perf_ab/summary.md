# Same-Session A/B Performance Comparison (`results/perf_ab`)

## Test Conditions and Pre-Run Checks

- Time: `2026-11-25T16:11:38+00:00`; Python `3.11.9`; ONNX Runtime `1.31.1`.
- GPU: `NVIDIA GeForce RTX 3070 Ti Laptop GPU` (driver `610.47`); GPU utilisation before the run `1.0%`, other compute processes `0`.
- Power: plugged in=`True` (battery `99%`); system CPU load over the 5 s before the run `6.3%` (threshold ≤ `15%`).
- Test input: `data/samples/t1.jpg` (`1280×886`) scaled with preserved aspect ratio and black padding to a `1280×720`, 30 fps, 150-frame MP4 (6 faces per frame); identity (synthetic gallery `PersonA`), apparent age and gender label, and facial expression enabled, `frame_step=1`, headless at full speed.
- Schedule and warm-up: each variant is repeated 3 times in separate subprocesses, alternating in the order `A B C D E F / F E D C B A / A B C D E F`; the first 30 frames of each run are dropped and the steady-state 120 frames are measured.

> **Important**: this table reports **headless full-speed throughput on a 6-face still image**, which is not real-time window FPS; the application detector is still selected with the separately recorded two-person video of system Scene 4.

## Variant Comparison (median of 3 repeats; stage times are median / p95 in ms)

| Variant | Configuration | Device (det/emb/age/expr) | Mean faces | Throughput median [range] (frames/s) | Pipeline total (ms) | Detection (ms) | Alignment+embedding (ms) | Age & gender (ms) | Expression (ms) | Process CPU / memory | GPU / VRAM |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **A** | genderage+ferplus (scrfd_10g@640, lean) | `cuda/cuda/cuda/cuda` | 6.0 | 40.70 [40.63–40.83] | 23.41 / 24.57 | 10.80 / 11.29 | 4.03 / 4.34 | 1.60 / 2.04 | 5.33 / 5.84 | 216% / 1165 MiB | 51% / 1399 MiB |
| **B** | B2+E1 unshared crop (scrfd_10g@640, lean) | `cuda/cuda/cuda/cuda` | 6.0 | 31.39 [31.35–31.64] | 30.88 / 31.73 | 10.65 / 11.10 | 3.98 / 4.32 | 7.30 / 7.70 | 7.32 / 7.85 | 344% / 1211 MiB | 46% / 1513 MiB |
| **C** | B2+E1 shared crop (scrfd_10g@640, lean) | `cuda/cuda/cuda/cuda` | 6.0 | 34.86 [34.49–34.86] | 27.92 / 28.80 | 10.67 / 11.07 | 3.91 / 4.25 | 7.29 / 7.74 | 4.39 / 4.72 | 273% / 1212 MiB | 48% / 1511 MiB |
| **D** | B2+E1 shared crop (scrfd_10g@640, default arena) | `cuda/cuda/cuda/cuda` | 6.0 | 34.49 [34.30–34.59] | 28.08 / 29.03 | 10.74 / 11.19 | 3.97 / 4.35 | 7.26 / 7.96 | 4.44 / 4.73 | 248% / 1212 MiB | 49% / 1465 MiB |
| **E** | B2+E1 shared crop (scrfd_10g@480, lean) | `cuda/cuda/cuda/cuda` | 6.0 | 39.50 [39.16–39.61] | 24.21 / 25.47 | 6.88 / 7.27 | 3.96 / 4.39 | 7.40 / 8.37 | 4.38 / 4.70 | 337% / 1142 MiB | 48% / 1465 MiB |
| **F** | CPU fallback (scrfd_500m@640, B2+E1 shared, lean) | `cpu/cpu/cpu/cpu` | 6.0 | 1.88 [1.87–2.02] | 490.45 / 747.37 | 69.52 / 161.91 | 174.10 / 324.74 | 108.46 / 246.77 | 101.21 / 233.55 | 1920% / 249 MiB | 0% / 925 MiB |

## Comparison Conclusions (based only on the measurements above)

- **B vs C (shared 224×224 aligned crop)**: with the shared crop, throughput goes from 31.39 frames/s to 34.86 frames/s (+11.1%), the median total of the two attribute stages (age & gender + expression; the shared crop is counted in the age & gender stage) goes from 14.62 ms to 11.68 ms (-20.1%), and the expression stage goes from 7.32 ms to 4.39 ms; first-round B/C frame-by-frame replay output comparison: mismatched frames=0/150.
- **C vs D (ORT arena: `lean` vs `default`)**: with `default` instead of `lean`, throughput goes from 34.86 frames/s to 34.49 frames/s (-1.1%), median process memory from 1212 MiB to 1212 MiB, and median VRAM from 1511 MiB to 1465 MiB.
- **A vs C (old baseline `genderage`+`ferplus` vs self-trained `B2_regression`+`E1`)**: both with `scrfd_10g@640` on GPU and the `lean` arena, A reaches 40.70 frames/s (two attribute stages, median total 6.93 ms) and C reaches 34.86 frames/s (two attribute stages, median total 11.68 ms; throughput change -14.3%).
- **C vs E (GPU detector candidates `scrfd_10g@640` vs `scrfd_10g@480`)**: median detection time goes from 10.67 ms to 6.88 ms, and headless throughput from 34.86 frames/s to 39.50 frames/s (+13.3%). Both reflect only headless throughput on a 6-face still image and do not replace the two-person video check of system Scene 4.
- **F (CPU fallback `scrfd_500m@640` + `B2` + `E1` + `ArcFace`)**: median CPU-only headless throughput with 6 faces is 1.88 frames/s (median pipeline total 490.45 ms: detection 69.52 ms, alignment+embedding 174.10 ms, age & gender 108.46 ms, expression 101.21 ms).

Sources: `results/perf_ab/metrics.json`, `results/perf_ab/summary.csv`
