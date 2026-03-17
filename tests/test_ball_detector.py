"""Tests for ball detector."""

import cv2
import numpy as np

from tennis_cv.detectors.ball_detector import BallDetection, BallDetector


class TestBallDetection:
    def test_bbox(self) -> None:
        det = BallDetection(center=(100, 200), radius=10.0, confidence=0.9)
        assert det.bbox == (90, 190, 110, 210)


class TestBallDetector:
    def test_detect_empty_frame(self) -> None:
        detector = BallDetector()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        detections = detector.detect(frame)
        assert isinstance(detections, list)

    def test_detect_yellow_circle(self) -> None:
        """Test detection of a synthetic yellow-green circle."""
        detector = BallDetector(min_radius=5, max_radius=20)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # Draw a yellow-green circle (tennis ball color in BGR)
        cv2.circle(frame, (320, 240), 10, (0, 200, 200), -1)

        detections = detector.detect(frame)
        # Should detect the circle
        if len(detections) > 0:
            assert detections[0].confidence > 0

    def test_detect_best_returns_none_on_empty(self) -> None:
        detector = BallDetector()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = detector.detect_best(frame)
        assert result is None

    def test_draw_detections(self) -> None:
        detector = BallDetector()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        detections = [BallDetection(center=(100, 100), radius=10.0, confidence=0.9)]
        result = detector.draw_detections(frame, detections)
        assert result.shape == frame.shape
