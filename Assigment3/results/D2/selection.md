# D2 Detection Resolution Trade-off and Candidate Selection

The official WIDER FACE val split is the development benchmark and is also used for candidate selection, so it is not an independent test set.
The table combines the Easy/Medium/Hard AP from D1/D2 with the per-frame median/p95 latency from D4 (200 images, 50 warm-up runs, 500 timed runs, score=0.5, NMS=0.4).

| Detector | Input | Easy AP | Medium AP | Hard AP | GPU median / p95 (ms) | CPU median / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SCRFD-10G | 320 | 0.9219 | 0.8618 | 0.5032 | 4.79 / 5.13 | 13.73 / 14.78 |
| SCRFD-10G | 480 | 0.9438 | 0.9187 | 0.7038 | 6.53 / 7.15 | 29.43 / 164.93 |
| SCRFD-10G | 640 | 0.9485 | 0.9346 | 0.8128 | 10.38 / 11.17 | 47.93 / 51.82 |
| SCRFD-0.5G | 320 | 0.8493 | 0.7528 | 0.3705 | 3.21 / 3.75 | 3.22 / 3.98 |
| SCRFD-0.5G | 480 | 0.8916 | 0.8510 | 0.5490 | 4.59 / 5.21 | 5.87 / 7.07 |
| SCRFD-0.5G | 640 | 0.9064 | 0.8810 | 0.6821 | 6.69 / 7.44 | 8.97 / 10.02 |
| YuNet | 320 | 0.7888 | 0.6788 | 0.3173 | N/A (CPU only) | 3.05 / 3.34 |
| YuNet | 480 | 0.8515 | 0.7903 | 0.4737 | N/A (CPU only) | 5.46 / 5.95 |
| YuNet | 640 | 0.8780 | 0.8376 | 0.6036 | N/A (CPU only) | 9.56 / 10.41 |

## GPU Application Candidates (confirmed with system Scene 4)

Pareto front of SCRFD on GPU, Medium AP vs. median latency (lowest latency first): `scrfd_500m@320`, `scrfd_500m@480`, `scrfd_10g@320`, `scrfd_10g@480`, `scrfd_10g@640`.
The 2 configurations on the front with the highest Medium AP go to the full-pipeline (detection + ArcFace + B2 + E1) 25 FPS check:

1. **`scrfd_10g` @ 640** — Medium AP = 0.9346, Hard AP = 0.8128, GPU median = 10.38 ms (p95 11.17 ms).
2. **`scrfd_10g` @ 480** — Medium AP = 0.9187, Hard AP = 0.7038, GPU median = 6.53 ms (p95 7.15 ms).

## CPU Fallback Candidate

Pareto front of the three detectors on CPU (lowest latency first): `yunet@320`, `scrfd_500m@320`, `yunet@480`, `scrfd_500m@480`, `scrfd_500m@640`, `scrfd_10g@480`, `scrfd_10g@640`.
Without a discrete GPU, the fallback candidate is **`scrfd_500m@640`**: CPU median 8.97 ms, Medium AP 0.8810, on the CPU front. It outputs the same five landmarks as the application, is measured separately in CPU mode, and is not compared with the GPU candidates.

> **Final confirmation**: the frame rate is confirmed with system Scene 4 (two enrolled people, 30 fps): keep `scrfd_10g@640` if it reaches 25 FPS, otherwise switch to `scrfd_10g@480`. It was measured as headless replay (frame step 1, all modules on, median of 3 runs 48.5 frames/s, `results/system_tests/20261128_222758/profile_scene4/`), so `scrfd_10g@640` is kept; window frame rate was not measured separately, and headless throughput is its upper bound.
