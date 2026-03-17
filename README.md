# Tennis CV

A computer vision system for analyzing tennis matches from video. Detects court lines, tracks players and the ball, and produces annotated output videos with a bird's-eye mini-court view.

## Features

- **Court Line Detection** — Detects tennis court lines using white-pixel filtering and Hough transform, identifies court corners and service box keypoints
- **Player Detection & Tracking** — Uses YOLOv8 to detect players, classifies near-side vs far-side player, tracks positions across frames with IoU association
- **Ball Detection & Tracking** — Color-based (HSV) tennis ball detection with Kalman filter tracking for smooth trajectories and occlusion handling
- **Mini-Court Visualization** — Bird's-eye view of the court with mapped player and ball positions using homography transformation
- **Stats Overlay** — Real-time player speed, distance traveled, and ball speed displayed on the video
- **Heatmap Generation** — Player movement heatmaps for positional analysis

## Installation

```bash
pip install -e .
```

Or with dev dependencies:

```bash
pip install -e ".[dev]"
```

## Usage

### Command Line

```bash
# Basic usage
tennis-cv input_video.mp4

# With options
tennis-cv input_video.mp4 -o output.mp4 --max-frames 500 --model yolov8s.pt

# Disable overlays
tennis-cv input_video.mp4 --no-mini-court --no-stats
```

### Python API

```python
from tennis_cv.pipeline import TennisAnalyzer
from tennis_cv.config import PipelineConfig

# Default config
analyzer = TennisAnalyzer()
result = analyzer.analyze_video("match.mp4", "match_analyzed.mp4")
print(result.summary())

# Custom config
config = PipelineConfig()
config.player.confidence_threshold = 0.6
config.visualization.draw_mini_court = True
config.max_frames = 300

analyzer = TennisAnalyzer(config)
result = analyzer.analyze_video("match.mp4", "output.mp4")
```

### Individual Components

```python
import cv2
from tennis_cv.detectors import CourtDetector, PlayerDetector, BallDetector
from tennis_cv.trackers import BallTracker, PlayerTracker
from tennis_cv.visualization import MiniCourt

# Court detection
court_detector = CourtDetector()
frame = cv2.imread("frame.jpg")
keypoints = court_detector.detect(frame)

# Player detection
player_detector = PlayerDetector(model_path="yolov8n.pt")
player_near, player_far = player_detector.detect_players(frame)

# Ball detection
ball_detector = BallDetector()
ball = ball_detector.detect_best(frame)

# Mini-court visualization
mini_court = MiniCourt()
court_view = mini_court.render(
    player_positions={1: player_near.foot_position, 2: player_far.foot_position},
    ball_position=ball.center if ball else None,
)
```

## Architecture

```
tennis_cv/
├── config.py              # Pipeline configuration dataclasses
├── pipeline.py            # Main TennisAnalyzer orchestrator
├── main.py                # CLI entry point
├── detectors/
│   ├── court_detector.py  # Court line detection (Hough + color filtering)
│   ├── player_detector.py # Player detection (YOLOv8)
│   └── ball_detector.py   # Ball detection (HSV color + contours)
├── trackers/
│   ├── ball_tracker.py    # Ball tracking (Kalman filter)
│   └── player_tracker.py  # Player tracking (IoU association)
├── visualization/
│   ├── mini_court.py      # Bird's-eye court view with homography
│   └── overlay.py         # Stats panels, labels, heatmaps
└── utils/
    ├── video_io.py        # Video reading/writing
    └── geometry.py        # Homography, line intersection, transforms
```

## Configuration

All parameters are configurable via `PipelineConfig`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `court.white_thresh` | 200 | White pixel threshold for court lines |
| `player.model_path` | yolov8n.pt | YOLO model (n/s/m/l/x) |
| `player.confidence_threshold` | 0.5 | Detection confidence |
| `ball.hsv_lower` | (25, 80, 80) | HSV lower bound for ball color |
| `ball.hsv_upper` | (45, 255, 255) | HSV upper bound for ball color |
| `tracker.ball_max_missing_frames` | 10 | Max frames to predict without detection |
| `visualization.draw_mini_court` | True | Show mini-court overlay |

## Requirements

- Python >= 3.9
- OpenCV >= 4.8
- PyTorch >= 2.0
- Ultralytics (YOLOv8) >= 8.0
