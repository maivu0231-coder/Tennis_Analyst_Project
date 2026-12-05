[English](README.md) | [Tiếng Việt](README.vi.md)

# Tennis Analyst Project

A computer vision project for analyzing tennis videos: detecting and tracking players, detecting the ball, identifying court keypoints, and visualizing positions on a mini-court diagram.

The main pipeline is implemented in `main.py`. Annotated videos are saved in `Outputs/`; videos and images in this directory can be committed to Git. Data in `Inputs/` is excluded from Git.

## Table of Contents

- [Tennis Analyst Project](#tennis-analyst-project)
  - [Table of Contents](#table-of-contents)
  - [Overview](#overview)
  - [Features](#features)
  - [Pipeline Architecture](#pipeline-architecture)
  - [Models and Evaluation Results](#models-and-evaluation-results)
    - [Models](#models)
    - [Ball Detection](#ball-detection)
    - [Tennis Court Keypoints](#tennis-court-keypoints)
  - [Requirements](#requirements)
  - [Installation](#installation)
  - [Configuration and Usage](#configuration-and-usage)
    - [Stubs/Cache](#stubscache)
  - [Models and Cache](#models-and-cache)
  - [Project Structure](#project-structure)
  - [Limitations](#limitations)
  - [Troubleshooting](#troubleshooting)
  - [References](#references)

## Overview

The project reads video in batches to perform detection and tracking, then reads the video frame by frame to visualize the results. Two YOLO detectors handle player and ball detection, while an EfficientNet-B2 model predicts 14 court keypoints. These keypoints are used to calculate a homography and project player and ball positions onto a mini-court.

The output video includes player bounding boxes and IDs, ball bounding boxes, and a mini-court diagram. The results depend on video quality, model performance, and predicted keypoints.

![Demo Result](Images/image.png)

## Features

- Detect players using YOLO11s and track their IDs using ByteTrack.
- Filter detections based on motion and select up to two players in each frame based on their distances to court keypoints.
- Detect the ball using a separate YOLO checkpoint; filter candidates based on confidence, size, aspect ratio, and motion.
- Interpolate ball positions in frames where detections are missing.
- Predict 14 court keypoints using EfficientNet-B2 with a Linear head producing 28 outputs (14 x/y coordinate pairs).
- Calculate homography using OpenCV RANSAC and project player/ball positions onto the mini-court.
- Save intermediate results as stubs for reuse when rerunning the pipeline.
- Read and write video frame by frame during the annotation stage to reduce memory usage for video frames.

## Pipeline Architecture

```text
Input Video
   ├─ PlayerTracker (YOLO11s + ByteTrack) ──► Player detections and IDs
   ├─ KeypointTracker (EfficientNet-B2) ────► 14 court keypoints per frame
   ├─ filter_player ─────────────────────────► Up to two players per frame
   ├─ BallTracker (YOLO11s) ─────────────────► Ball detection and tracking
   ├─ Ball interpolation ────────────────────► Fill in some missing ball detections
   ├─ MiniCourt / homography RANSAC ─────────► Positions on the mini-court
   └─ Annotation ───────────────────────────► Video saved in Outputs/
```

`MiniCourt` currently calculates the projection using keypoints from the first frame. The pipeline does not update the homography to account for camera movement or changes in camera angle throughout the video.

## Models and Evaluation Results

### Models

| Model/Checkpoint | Role |
|---|---|
| `src/Models/yolo11s.pt` | YOLO11s used for player detection. |
| `src/Models/ball.pt` | YOLO11s checkpoint used for ball detection. |
| `src/Models/kp.pth` | EfficientNet-B2 keypoint model weights with a Linear head producing 28 outputs. |
| `src/Models/best.pt` | Additional checkpoint; this file is not directly referenced by the current pipeline. |

When `predict()` is called without specifying `imgsz`, Ultralytics uses the default inference size of 640. In the ball tracker, `predict()` receives `conf=0.1`, after which candidates are further filtered using a confidence threshold of `0.35`.

### Ball Detection

| Metric | Result |
|---|---:|
| Precision | 0.9923898891489248 |
| Recall | 1.0 |
| mAP50 | 0.995 |
| mAP50-95 | 0.5444909090909091 |

### Tennis Court Keypoints

The model uses EfficientNet-B2 as its backbone and a Linear head to predict 28 coordinate values for 14 keypoints.

| Metric | Result |
|---|---:|
| MAE | 56.7767 px |
| RMSE | 62.4694 px |
| Mean Euclidean Error | 84.2167 px |
| PCK@5 | 0.00% |
| PCK@10 | 0.00% |
| PCK@20 | 0.01% |
| Inference time | 114.97 ms/image |
| FPS | 8.70 |

The metrics above are evaluation results recorded for each individual model; they do not represent the overall accuracy of the entire pipeline. Information about the evaluation configuration and hardware was not fully recorded in the project. No player evaluation metrics are currently documented here.

## Requirements

- Python 3.10 or later.
- Packages listed in `requirements.txt`.
- Model checkpoints in `src/Models/`.
- An input video that can be read by OpenCV.
- An NVIDIA/CUDA GPU is optional; execution on CPU may be slower.

## Installation

Open a terminal in the project root directory:

```powershell
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS/Linux
source .venv/bin/activate
```

Install PyTorch and Torchvision versions compatible with your operating system/CUDA configuration by following the official PyTorch installation guide. Then install the project dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If pip installs incompatible versions of PyTorch/Torchvision for your machine, reinstall these two packages using a CPU or CUDA configuration supported by PyTorch.

## Configuration and Usage

1. Place your local video in `Inputs/`, for example, `Inputs/input_video.mp4`. The contents of this directory are not tracked by Git.
2. Open `main.py` and modify the input/output paths, model paths, and stub paths to match your project directory. The current example paths start with `Personal_Project/Tennis_Analyst_Project_v2/...` and are relative to the working directory.
3. Use relative paths from the project root directory, for example:

```python
input_video_path = "Inputs/input_video.mp4"
output_video_path = "Outputs/output_video.mp4"

player_tracker = PlayerTracker(model_path="src/Models/yolo11s.pt")
ball_tracker = BallTracker(model_path="src/Models/ball.pt")
keypoint_tracker = KeypointTracker(model_path="src/Models/kp.pth")
```

In the tracker calls in `main.py`, set the stub paths inside `src/Stubs/`, for example, `src/Stubs/player_stub.pt`, `src/Stubs/ball_stub.pt`, and `src/Stubs/keypoint_stub.pt`.

Run the project from the project root directory:

```bash
python main.py
```

The output video is saved according to `output_video_path`. The `Outputs/` directory is not excluded by `.gitignore`, so result videos and images can be committed.

### Stubs/Cache

In `main.py`, the trackers are called with `use_stub=True`:

- If a compatible stub already exists, the tracker loads cached data instead of running inference again.
- If the stub does not exist, the tracker runs inference and saves the results to the stub path.
- Set `use_stub=False` to run fresh inference without reading from or writing to stubs.

When changing the video, model, inference parameters, or tracking logic, use a new stub path or set `use_stub=False` to avoid using outdated cache data. Stubs are pickle data, not model weights. The tracker still initializes the model from its checkpoint when the object is created.

`batch_size` controls the number of frames processed at a time. Reduce this value if you encounter memory issues.

## Models and Cache

The required checkpoints are located in `src/Models/`, while cached data is stored in `src/Stubs/`. The repository also contains evaluation code and some training data in `Training/`. Input videos/images used to run the pipeline should be placed in `Inputs/` and should not be committed.

## Project Structure

```text
.
├── Inputs/                 # Local input media, ignored by Git
├── Outputs/                # Output videos/images, can be committed
├── src/
│   ├── Constant/           # Tennis court dimensions
│   ├── Mini_Court/         # Homography and mini-court diagram
│   ├── Models/             # Model checkpoints
│   ├── Stubs/              # Tracking cache
│   ├── Tracker/            # Player, ball, and keypoint trackers
│   └── Ultils/             # Video read/write utilities
├── Training/               # Training code, data, and evaluation results
├── main.py                 # Pipeline orchestration
├── requirements.txt        # Python dependencies
└── README.md
```

The directory name `Ultils` is preserved as it appears in the source code.

## Limitations

- Homography is based on the 14 keypoints from the first frame. When the camera pans, zooms, or changes angle, mini-court positions in subsequent frames may become inaccurate.
- Player selection uses the pixel distance from the bottom-center point of the bounding box to court keypoints. This is a heuristic, not a perspective-corrected court position estimation method.
- Ball interpolation generates estimated positions for frames without direct detections.
- The current keypoint evaluation shows a high mean error and low PCK@20; therefore, mini-court projection may be significantly affected.
- Tracking and annotation quality depend on the video, models, and cache being used.
- Reading and writing video frame by frame reduces the number of frames held in memory, but tracking data for the entire video is still stored in memory.

## Troubleshooting

| Issue | What to Check |
|---|---|
| Checkpoint not found | Check whether `model_path` is relative to the working directory. Models are located in `src/Models/`. |
| Cannot open video | Check `input_video_path`, the codec, and whether OpenCV can read the video. |
| Cannot find modules in `src` | Run `python main.py` from the project root directory so Python can recognize the `src` package. |
| Old results appear | Change the stub path or set `use_stub=False` to run inference again. |
| Out of memory | Reduce `batch_size`; try a shorter video or lower resolution. |
| Mini-court positions are inaccurate | Check the keypoints in the first frame, camera angle, and homography. |

## References

- [Ultralytics](https://docs.ultralytics.com/)
- [OpenCV](https://docs.opencv.org/)
- [PyTorch](https://pytorch.org/get-started/locally/)
- [Torchvision](https://pytorch.org/vision/stable/index.html)
- [Supervision](https://supervision.roboflow.com/)