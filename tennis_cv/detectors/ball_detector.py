"""Tennis ball detection using color filtering and contour analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class BallDetection:
    """A detected tennis ball."""

    center: tuple[int, int]
    radius: float
    confidence: float

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        """Bounding box (x1, y1, x2, y2)."""
        cx, cy = self.center
        r = int(self.radius)
        return (cx - r, cy - r, cx + r, cy + r)


class BallDetector:
    """Detect tennis balls using color filtering and contour analysis.

    Tennis balls have a distinctive yellow-green color. This detector
    uses HSV color space filtering to isolate candidate regions, then
    applies contour analysis to find circular objects of the right size.
    """

    def __init__(
        self,
        hsv_lower: tuple[int, int, int] = (25, 80, 80),
        hsv_upper: tuple[int, int, int] = (45, 255, 255),
        min_radius: int = 3,
        max_radius: int = 30,
        min_circularity: float = 0.5,
    ) -> None:
        self.hsv_lower = np.array(hsv_lower)
        self.hsv_upper = np.array(hsv_upper)
        self.min_radius = min_radius
        self.max_radius = max_radius
        self.min_circularity = min_circularity

    def detect(self, frame: np.ndarray) -> list[BallDetection]:
        """Detect tennis balls in a single frame.

        Args:
            frame: BGR image (H, W, 3).

        Returns:
            List of BallDetection objects sorted by confidence.
        """
        # Convert to HSV for color filtering
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)

        # Clean up the mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections: list[BallDetection] = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < np.pi * self.min_radius**2:
                continue

            # Fit minimum enclosing circle
            (cx, cy), radius = cv2.minEnclosingCircle(contour)

            if radius < self.min_radius or radius > self.max_radius:
                continue

            # Check circularity
            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue
            circularity = 4 * np.pi * area / (perimeter * perimeter)

            if circularity < self.min_circularity:
                continue

            # Confidence based on circularity and expected radius range
            radius_score = 1.0 - abs(radius - 8.0) / self.max_radius
            confidence = float(circularity * max(0.1, radius_score))

            detections.append(
                BallDetection(
                    center=(int(cx), int(cy)),
                    radius=float(radius),
                    confidence=confidence,
                )
            )

        # Sort by confidence (highest first)
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def detect_best(self, frame: np.ndarray) -> Optional[BallDetection]:
        """Detect the most likely tennis ball in a frame.

        Args:
            frame: BGR image (H, W, 3).

        Returns:
            Best BallDetection, or None if no ball found.
        """
        detections = self.detect(frame)
        return detections[0] if detections else None

    def detect_with_hough(
        self,
        frame: np.ndarray,
        dp: float = 1.2,
        min_dist: int = 30,
        param1: int = 100,
        param2: int = 20,
    ) -> list[BallDetection]:
        """Alternative detection using Hough circle transform.

        Useful as a secondary detection method or when color filtering
        is unreliable.

        Args:
            frame: BGR image (H, W, 3).
            dp: Inverse ratio of accumulator resolution.
            min_dist: Minimum distance between circle centers.
            param1: Higher Canny edge threshold.
            param2: Accumulator threshold for circle detection.

        Returns:
            List of BallDetection objects.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (9, 9), 2)

        circles = cv2.HoughCircles(
            gray,
            cv2.HOUGH_GRADIENT,
            dp=dp,
            minDist=min_dist,
            param1=param1,
            param2=param2,
            minRadius=self.min_radius,
            maxRadius=self.max_radius,
        )

        detections: list[BallDetection] = []
        if circles is not None:
            for circle in circles[0]:
                cx, cy, r = circle
                # Check if the detected circle has the right color
                if self._check_ball_color(frame, int(cx), int(cy), int(r)):
                    detections.append(
                        BallDetection(
                            center=(int(cx), int(cy)),
                            radius=float(r),
                            confidence=0.8,
                        )
                    )

        return detections

    def draw_detections(
        self,
        frame: np.ndarray,
        detections: list[BallDetection],
        color: tuple[int, int, int] = (0, 255, 255),
        thickness: int = 2,
    ) -> np.ndarray:
        """Draw ball detections on a frame."""
        output = frame.copy()
        for det in detections:
            cv2.circle(output, det.center, int(det.radius), color, thickness)
            cv2.circle(output, det.center, 2, color, -1)
            cv2.putText(
                output,
                f"Ball ({det.confidence:.2f})",
                (det.center[0] + int(det.radius) + 5, det.center[1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1,
            )
        return output

    def _check_ball_color(
        self,
        frame: np.ndarray,
        cx: int,
        cy: int,
        radius: int,
    ) -> bool:
        """Check if a circular region has tennis-ball-like color."""
        h, w = frame.shape[:2]
        x1 = max(0, cx - radius)
        y1 = max(0, cy - radius)
        x2 = min(w, cx + radius)
        y2 = min(h, cy + radius)

        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return False

        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv_roi, self.hsv_lower, self.hsv_upper)
        ratio = np.count_nonzero(mask) / mask.size
        return ratio > 0.3
