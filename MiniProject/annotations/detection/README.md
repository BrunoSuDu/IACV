Manual vehicle boxes for detector evaluation on the course videos (Task 2/6).

- `frames.csv`: video, frame index and scenario of each labelled frame.
- `labels/<video>_<frame>.txt`: YOLO format, class 0 = vehicle, normalised to the full frame.
- Pre-labels: `models/yolo26s_960.pt` at imgsz 960, conf >= 0.2, then corrected by hand with `tools/annotate.py`.
- `status.csv` records which frames have been checked.
- Frame images are not stored; `experiments/t2_video_eval.py export` re-creates them.
