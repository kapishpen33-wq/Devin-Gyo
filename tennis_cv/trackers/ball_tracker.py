"""Tennis ball tracking across video frames using Kalman filtering."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from tennis_cv.detectors.ball_detector import BallDetection, BallDetector


@dataclass
class BallTrajectory:
    """Tracked ball trajectory with position history."""

    positions: list[tuple[int, int]] = field(default_factory=list)
    velocities: list[tuple[float, float]] = field(default_factory=list)
    frame_indices: list[int] = field(default_factory=list)
    is_visible: list[bool] = field(default_factory=list)

    @property
    def last_position(self) -> Optional[tuple[int, int]]:
        return self.positions[-1] if self.positions else None

    @property
    def last_velocity(self) -> Optional[tuple[float, float]]:
        return self.velocities[-1] if self.velocities else None

    @property
    def total_frames(self) -> int:
        return len(self.positions)

    def get_recent_positions(self, n: int = 10) -> list[tuple[int, int]]:
        """Get the N most recent positions."""
        return self.positions[-n:]

    def get_speed_at(self, index: int) -> float:
        """Get the ball speed at a given trajectory index."""
        if index < 0 or index >= len(self.velocities):
            return 0.0
        vx, vy = self.velocities[index]
        return float(np.sqrt(vx**2 + vy**2))


class BallTracker:
    """Track tennis ball across frames using detection + Kalman filter.

    Combines frame-by-frame ball detection with a Kalman filter for
    smooth tracking and prediction when the ball is temporarily occluded.
    """

    def __init__(
        self,
        detector: Optional[BallDetector] = None,
        max_missing_frames: int = 10,
        max_trajectory_length: int = 300,
        velocity_smoothing: float = 0.7,
    ) -> None:
        self.detector = detector or BallDetector()
        self.max_missing_frames = max_missing_frames
        self.max_trajectory_length = max_trajectory_length
        self.velocity_smoothing = velocity_smoothing

        self._kalman = self._create_kalman_filter()
        self._trajectory = BallTrajectory()
        self._missing_count = 0
        self._initialized = False
        self._prev_position: Optional[tuple[int, int]] = None
        self._smooth_velocity: tuple[float, float] = (0.0, 0.0)

    def track(self, frames: list[np.ndarray]) -> BallTrajectory:
        """Track the ball across a list of frames.

        Args:
            frames: List of BGR images.

        Returns:
            BallTrajectory with positions for each frame.
        """
        self.reset()

        for frame_idx, frame in enumerate(frames):
            detection = self.detector.detect_best(frame)
            self.update(detection, frame_idx)

        return self._trajectory

    def update(
        self, detection: Optional[BallDetection], frame_index: int
    ) -> tuple[Optional[tuple[int, int]], bool]:
        """Update tracker with a new detection (or None if not detected).

        Args:
            detection: Ball detection for current frame, or None.
            frame_index: Current frame index.

        Returns:
            Tuple of (estimated_position, is_detected).
        """
        if detection is not None:
            measured = np.array(
                [[np.float32(detection.center[0])], [np.float32(detection.center[1])]]
            )

            if not self._initialized:
                # Initialize Kalman filter state
                self._kalman.statePost = np.array(
                    [
                        [np.float32(detection.center[0])],
                        [np.float32(detection.center[1])],
                        [np.float32(0)],
                        [np.float32(0)],
                    ]
                )
                self._initialized = True
            else:
                self._kalman.correct(measured)

            self._kalman.predict()
            position = detection.center
            self._missing_count = 0

            # Compute velocity
            if self._prev_position is not None:
                raw_vx = float(position[0] - self._prev_position[0])
                raw_vy = float(position[1] - self._prev_position[1])
                alpha = self.velocity_smoothing
                self._smooth_velocity = (
                    alpha * self._smooth_velocity[0] + (1 - alpha) * raw_vx,
                    alpha * self._smooth_velocity[1] + (1 - alpha) * raw_vy,
                )

            self._prev_position = position
            self._record(position, self._smooth_velocity, frame_index, True)
            return position, True

        else:
            self._missing_count += 1

            if self._initialized and self._missing_count <= self.max_missing_frames:
                # Use Kalman prediction
                predicted = self._kalman.predict()
                px = int(predicted[0, 0])
                py = int(predicted[1, 0])
                position = (px, py)
                self._record(position, self._smooth_velocity, frame_index, False)
                return position, False
            else:
                # Lost track
                if self._prev_position is not None:
                    self._record(self._prev_position, (0.0, 0.0), frame_index, False)
                return None, False

    def reset(self) -> None:
        """Reset the tracker state."""
        self._kalman = self._create_kalman_filter()
        self._trajectory = BallTrajectory()
        self._missing_count = 0
        self._initialized = False
        self._prev_position = None
        self._smooth_velocity = (0.0, 0.0)

    def get_trajectory(self) -> BallTrajectory:
        """Get the current trajectory."""
        return self._trajectory

    def draw_trajectory(
        self,
        frame: np.ndarray,
        trail_length: int = 20,
        color: tuple[int, int, int] = (0, 255, 255),
        thickness: int = 2,
    ) -> np.ndarray:
        """Draw the ball trajectory trail on a frame."""
        output = frame.copy()
        recent = self._trajectory.get_recent_positions(trail_length)

        if len(recent) < 2:
            return output

        for i in range(1, len(recent)):
            alpha = i / len(recent)
            pt_color = (
                int(color[0] * alpha),
                int(color[1] * alpha),
                int(color[2] * alpha),
            )
            pt1 = recent[i - 1]
            pt2 = recent[i]
            cv2.line(output, pt1, pt2, pt_color, thickness)

        # Draw current position
        if recent:
            cv2.circle(output, recent[-1], 5, color, -1)

        return output

    def _create_kalman_filter(self) -> cv2.KalmanFilter:
        """Create a Kalman filter for 2D position + velocity tracking."""
        kf = cv2.KalmanFilter(4, 2)

        # State: [x, y, vx, vy]
        # Measurement: [x, y]

        # Transition matrix (constant velocity model)
        kf.transitionMatrix = np.array(
            [
                [1, 0, 1, 0],
                [0, 1, 0, 1],
                [0, 0, 1, 0],
                [0, 0, 0, 1],
            ],
            dtype=np.float32,
        )

        # Measurement matrix
        kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)

        # Process noise covariance
        kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-2

        # Measurement noise covariance
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1e-1

        # Error covariance
        kf.errorCovPost = np.eye(4, dtype=np.float32)

        return kf

    def _record(
        self,
        position: tuple[int, int],
        velocity: tuple[float, float],
        frame_index: int,
        is_visible: bool,
    ) -> None:
        """Record a position in the trajectory."""
        self._trajectory.positions.append(position)
        self._trajectory.velocities.append(velocity)
        self._trajectory.frame_indices.append(frame_index)
        self._trajectory.is_visible.append(is_visible)

        # Trim if trajectory is too long
        if len(self._trajectory.positions) > self.max_trajectory_length:
            trim = len(self._trajectory.positions) - self.max_trajectory_length
            self._trajectory.positions = self._trajectory.positions[trim:]
            self._trajectory.velocities = self._trajectory.velocities[trim:]
            self._trajectory.frame_indices = self._trajectory.frame_indices[trim:]
            self._trajectory.is_visible = self._trajectory.is_visible[trim:]
