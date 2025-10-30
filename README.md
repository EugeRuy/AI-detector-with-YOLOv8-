## Animal Guard — Object Detection & Tracking (Practice Project)

This repository contains a simple, real-time object detection and tracking app built as a learning exercise. It uses a YOLOv8 model for detection and a lightweight tracker to assign persistent IDs to objects across frames. You can run it on a webcam or a video file, choose what to detect (animals, persons, vehicles, or all), and optionally save the annotated video.

Important: This project is for practice and learning only. It is not intended to be a professional or production-ready system. Expect limitations in accuracy, performance, and robustness.

### Features
- Detects common COCO classes with YOLOv8 (default `yolov8n.pt`).
- Tracking with stable IDs shown over time.
- Multiple detection modes: `animals`, `persons`, `vehicles`, `animals_persons`, `all`.
- Works with webcam (`--source 0`) or video files.
- Debug mode to show track IDs and detailed console logs.
- Saves logs to the `logs/` folder; optional video export.

### How it Works
At a high level:
1) Frames are read from a webcam or video file.
2) `detector.py` runs a YOLOv8 model to produce bounding boxes, classes, and confidence scores, filtering by the selected mode.
3) `tracker.py` assigns persistent track IDs to detections frame-to-frame.
4) `utils/draw.py` renders bounding boxes, labels, and IDs onto the frame.
5) `main.py` coordinates the pipeline, window display, logging, and optional video saving.

Under the hood, the app uses:
- Ultralytics YOLOv8 (`ultralytics`) with the provided `yolov8n.pt` model by default.
- A simple tracker to keep object identities stable.
- Python logging to write `logs/main.log` and `logs/detector.log`.

### Installation
Prerequisites:
- Python 3.10+ is recommended.
- A working C++ runtime for OpenCV on your platform.
- A GPU is optional; CPU works but may be slower.

Steps:
1) Clone this repository.
2) (Recommended) Create and activate a virtual environment.
3) Install dependencies:

```bash
pip install -r requirements.txt
```

Model file:
- The repo includes `yolov8n.pt`. You can swap it for another YOLOv8 model (e.g., `yolov8s.pt`) by passing `--model your_model.pt`.

### Usage
Basic webcam run (default mode: `all`):
```bash
python main.py --source 0
```

Run on a video file:
```bash
python main.py --person video.mp4
```

Choose what to detect:
```bash
# Persons only
python main.py --source person.mp4 --mode persons

# Animals and persons
python main.py --source video.mp4 --mode animals_persons

# Vehicles only
python main.py --source yourvideo.mp4 --mode vehicles

# Everything (animals, persons, vehicles)
python main.py --source person.mp4 --mode all
```

Show track IDs and detailed logs (debug mode):
```bash
python main.py --source path/to/video.mp4 --mode --debug
```

Adjust confidence threshold (default 0.5) and pick a model:
```bash
python main.py --source 0 --conf 0.35 --model yolov8n.pt
```

Save annotated output as a video:
```bash
python main.py --source path/to/video.mp4 --save --output output.mp4
```

### Logging
Professional logging replaces ad-hoc prints. Logs are written to the `logs/` directory:
- `logs/main.log`: Application-level events.
- `logs/detector.log`: Detection-related events.

Modes:
- Without `--debug`: Important info to files only.
- With `--debug`: Detailed logs to files and console; track IDs are displayed on-screen.

Log levels used include `INFO`, `DEBUG` (in debug mode), `WARNING`, and `ERROR`.

### Limitations & Notes
- For learning only; not production-grade.
- Accuracy and speed depend on your hardware and the chosen model size.
- Window display uses OpenCV; press `q` to quit.
- If you change the model file, ensure it matches YOLOv8 formats supported by `ultralytics`.

### Project Structure (key files)
- `main.py`: CLI entry point and application loop.
- `detector.py`: YOLOv8 inference and class/mode filtering.
- `tracker.py`: Object tracking with persistent IDs.
- `utils/draw.py`: Drawing utilities for boxes, labels, and tracks.
- `yolov8n.pt`: Default YOLOv8 model (nano) used by the app.
- `logs/`: Log outputs created at runtime.

### Disclaimer
This is a personal practice project. It is provided “as is” without any warranty. Use at your own risk.