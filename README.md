# face-d

Real-time facial emotion recognition project built with OpenCV and DeepFace.

This is a small engineering-focused AI application rather than a model-training project. DeepFace is used as the emotion inference engine, while this repository focuses on the surrounding application layer: live camera input, controlled inference timing, result smoothing, logging, and post-run visualization.

## What This Project Does

- Reads frames from a local webcam with OpenCV.
- Runs DeepFace emotion analysis at a configurable interval.
- Displays dominant emotion, confidence, FPS, and inference time in real time.
- Stabilizes noisy predictions with a sliding-window majority vote.
- Logs valid recognition results to CSV.
- Generates emotion count and timeline charts from the log.

## Why It Matters

Real-time AI demos often look simple at first, but practical use needs more than a single model call. This project adds a lightweight reliability layer around DeepFace so the output is easier to observe, debug, and explain:

- It avoids running heavy inference on every video frame.
- It reduces emotion label flickering with smoothing.
- It keeps structured logs for later analysis.
- It handles camera and recognition failures without crashing the app.

## Project Folder

Main source code is in:

```text
face_emotion_project/
```

See [face_emotion_project/README.md](face_emotion_project/README.md) for installation, run commands, configuration, and Japanese resume/interview descriptions.

## Quick Start

```powershell
cd E:\face-d\face_emotion_project
.\.venv\Scripts\Activate.ps1
python app.py
```

Generate reports after collecting logs:

```powershell
python analyze_log.py
```

## Tech Stack

- Python
- OpenCV
- DeepFace
- pandas
- matplotlib

## Current Status

First portfolio version. The project is intentionally compact and readable, so it can be explained clearly in interviews and extended later with better UI, model comparison, or dashboard features.
