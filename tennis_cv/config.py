"""Configuration for tennis CV analysis pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class CourtDetectorConfig:
    """Configuration for court line detection."""

    white_thresh: int = 200
    hough_threshold: int = 80
    min_line_length: int = 100
    max_line_gap: int = 30
    canny_low: int = 50
    canny_high: int = 150
    sample_rate: int = 5


@dataclass
class PlayerDetectorConfig:
    """Configuration for player detection."""

    model_path: str = "yolov8n.pt"
    confidence_threshold: float = 0.5
    device: str = "auto"


@dataclass
class BallDetectorConfig:
    """Configuration for ball detection."""

    hsv_lower: tuple[int, int, int] = (25, 80, 80)
    hsv_upper: tuple[int, int, int] = (45, 255, 255)
    min_radius: int = 3
    max_radius: int = 30
    min_circularity: float = 0.5


@dataclass
class TrackerConfig:
    """Configuration for ball and player trackers."""

    ball_max_missing_frames: int = 10
    ball_max_trajectory_length: int = 300
    ball_velocity_smoothing: float = 0.7
    player_iou_threshold: float = 0.3
    player_max_missing_frames: int = 15


@dataclass
class VisualizationConfig:
    """Configuration for visualization output."""

    mini_court_width: int = 250
    mini_court_height: int = 500
    mini_court_margin: int = 30
    mini_court_position: tuple[int, int] = (20, 20)
    mini_court_alpha: float = 0.85
    draw_court_lines: bool = True
    draw_player_boxes: bool = True
    draw_ball_trail: bool = True
    draw_mini_court: bool = True
    draw_stats: bool = True
    draw_frame_info: bool = True
    ball_trail_length: int = 20
    player_trail_length: int = 30


@dataclass
class PipelineConfig:
    """Full pipeline configuration."""

    court: CourtDetectorConfig = field(default_factory=CourtDetectorConfig)
    player: PlayerDetectorConfig = field(default_factory=PlayerDetectorConfig)
    ball: BallDetectorConfig = field(default_factory=BallDetectorConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)

    output_codec: str = "mp4v"
    max_frames: Optional[int] = None
    verbose: bool = True
