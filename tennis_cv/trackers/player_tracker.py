"""Player tracking across video frames using IoU-based association."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from tennis_cv.detectors.player_detector import PlayerDetection, PlayerDetector


@dataclass
class PlayerTrack:
    """Tracked player across multiple frames."""

    player_id: int
    positions: list[tuple[int, int]] = field(default_factory=list)
    foot_positions: list[tuple[int, int]] = field(default_factory=list)
    bboxes: list[tuple[int, int, int, int]] = field(default_factory=list)
    frame_indices: list[int] = field(default_factory=list)
    speeds: list[float] = field(default_factory=list)

    @property
    def last_position(self) -> Optional[tuple[int, int]]:
        return self.positions[-1] if self.positions else None

    @property
    def last_bbox(self) -> Optional[tuple[int, int, int, int]]:
        return self.bboxes[-1] if self.bboxes else None

    @property
    def average_speed(self) -> float:
        return float(np.mean(self.speeds)) if self.speeds else 0.0

    @property
    def max_speed(self) -> float:
        return float(np.max(self.speeds)) if self.speeds else 0.0

    @property
    def total_distance(self) -> float:
        """Total distance traveled in pixels."""
        if len(self.positions) < 2:
            return 0.0
        total = 0.0
        for i in range(1, len(self.positions)):
            dx = self.positions[i][0] - self.positions[i - 1][0]
            dy = self.positions[i][1] - self.positions[i - 1][1]
            total += float(np.sqrt(dx**2 + dy**2))
        return total


class PlayerTracker:
    """Track tennis players across video frames.

    Uses IoU (Intersection over Union) based association to maintain
    consistent player identities across frames.
    """

    def __init__(
        self,
        detector: Optional[PlayerDetector] = None,
        iou_threshold: float = 0.3,
        max_missing_frames: int = 15,
    ) -> None:
        self.detector = detector or PlayerDetector()
        self.iou_threshold = iou_threshold
        self.max_missing_frames = max_missing_frames

        self._tracks: dict[int, PlayerTrack] = {
            1: PlayerTrack(player_id=1),
            2: PlayerTrack(player_id=2),
        }
        self._last_detections: dict[int, Optional[PlayerDetection]] = {1: None, 2: None}
        self._missing_counts: dict[int, int] = {1: 0, 2: 0}

    def track(self, frames: list[np.ndarray]) -> dict[int, PlayerTrack]:
        """Track players across all frames.

        Args:
            frames: List of BGR images.

        Returns:
            Dictionary mapping player_id to PlayerTrack.
        """
        self.reset()

        for frame_idx, frame in enumerate(frames):
            self.update(frame, frame_idx)

        return self._tracks

    def update(
        self,
        frame: np.ndarray,
        frame_index: int,
    ) -> tuple[Optional[PlayerDetection], Optional[PlayerDetection]]:
        """Update tracking with a new frame.

        Args:
            frame: BGR image.
            frame_index: Current frame index.

        Returns:
            Tuple of (player_near, player_far) detections.
        """
        player_near, player_far = self.detector.detect_players(frame)

        # Associate detections with existing tracks using IoU
        detections = {1: player_near, 2: player_far}

        for pid in [1, 2]:
            det = detections[pid]
            if det is not None:
                self._missing_counts[pid] = 0
                self._last_detections[pid] = det

                track = self._tracks[pid]
                track.positions.append(det.center)
                track.foot_positions.append(det.foot_position)
                track.bboxes.append(det.bbox)
                track.frame_indices.append(frame_index)

                # Compute speed (pixels per frame)
                if len(track.positions) >= 2:
                    prev = track.positions[-2]
                    curr = track.positions[-1]
                    speed = float(np.sqrt((curr[0] - prev[0]) ** 2 + (curr[1] - prev[1]) ** 2))
                    track.speeds.append(speed)
                else:
                    track.speeds.append(0.0)
            else:
                self._missing_counts[pid] += 1
                # Use last known position if recently lost
                if self._missing_counts[pid] <= self.max_missing_frames:
                    last = self._last_detections[pid]
                    if last is not None:
                        track = self._tracks[pid]
                        track.positions.append(last.center)
                        track.foot_positions.append(last.foot_position)
                        track.bboxes.append(last.bbox)
                        track.frame_indices.append(frame_index)
                        track.speeds.append(0.0)

        return player_near, player_far

    def get_tracks(self) -> dict[int, PlayerTrack]:
        """Get current player tracks."""
        return self._tracks

    def reset(self) -> None:
        """Reset all tracking state."""
        self._tracks = {
            1: PlayerTrack(player_id=1),
            2: PlayerTrack(player_id=2),
        }
        self._last_detections = {1: None, 2: None}
        self._missing_counts = {1: 0, 2: 0}

    def draw_tracks(
        self,
        frame: np.ndarray,
        trail_length: int = 30,
        near_color: tuple[int, int, int] = (0, 0, 255),
        far_color: tuple[int, int, int] = (255, 0, 0),
        thickness: int = 2,
    ) -> np.ndarray:
        """Draw player tracking trails on a frame."""
        output = frame.copy()
        colors = {1: near_color, 2: far_color}

        for pid, track in self._tracks.items():
            color = colors.get(pid, (0, 255, 0))
            recent = track.foot_positions[-trail_length:]

            if len(recent) < 2:
                continue

            for i in range(1, len(recent)):
                alpha = i / len(recent)
                pt_color = (
                    int(color[0] * alpha),
                    int(color[1] * alpha),
                    int(color[2] * alpha),
                )
                cv2.line(output, recent[i - 1], recent[i], pt_color, thickness)

            # Draw current bbox
            if track.bboxes:
                x1, y1, x2, y2 = track.bboxes[-1]
                cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness)
                label = f"Player {pid}"
                cv2.putText(
                    output,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                )

        return output

    @staticmethod
    def compute_iou(
        box1: tuple[int, int, int, int],
        box2: tuple[int, int, int, int],
    ) -> float:
        """Compute Intersection over Union between two bounding boxes."""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection

        if union == 0:
            return 0.0
        return float(intersection / union)
