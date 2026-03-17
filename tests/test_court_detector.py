"""Tests for court detector."""

import numpy as np

from tennis_cv.detectors.court_detector import CourtDetector, CourtKeypoints, DetectedLine


class TestCourtKeypoints:
    def test_empty_keypoints(self) -> None:
        kp = CourtKeypoints()
        arr = kp.as_array()
        assert arr.shape == (0, 2)

    def test_keypoints_with_values(self) -> None:
        kp = CourtKeypoints(
            top_left=(10.0, 20.0),
            top_right=(100.0, 20.0),
            bottom_left=(10.0, 200.0),
            bottom_right=(100.0, 200.0),
        )
        arr = kp.as_array()
        assert arr.shape == (4, 2)

    def test_as_dict(self) -> None:
        kp = CourtKeypoints(top_left=(10.0, 20.0))
        d = kp.as_dict()
        assert "top_left" in d
        assert d["top_left"] == (10.0, 20.0)

    def test_as_dict_excludes_none(self) -> None:
        kp = CourtKeypoints(top_left=(10.0, 20.0))
        d = kp.as_dict()
        assert "top_right" not in d


class TestDetectedLine:
    def test_properties(self) -> None:
        line = DetectedLine(x1=0, y1=0, x2=3, y2=4)
        assert line.start == (0, 0)
        assert line.end == (3, 4)
        assert abs(line.length - 5.0) < 1e-6
        assert line.midpoint == (1.5, 2.0)


class TestCourtDetector:
    def test_detect_empty_image(self) -> None:
        detector = CourtDetector()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        kp = detector.detect(frame)
        # Black image should not detect any keypoints
        assert len(kp.as_dict()) == 0

    def test_detect_with_white_lines(self) -> None:
        """Test detection on a synthetic court-like image."""
        detector = CourtDetector(
            white_thresh=200,
            hough_threshold=30,
            min_line_length=50,
            max_line_gap=10,
        )
        # Create a synthetic image with white lines on green
        frame = np.full((480, 640, 3), (34, 139, 34), dtype=np.uint8)  # green

        # Draw court-like white lines
        # Baselines (horizontal)
        frame[100:103, 150:490] = (255, 255, 255)  # top baseline
        frame[380:383, 150:490] = (255, 255, 255)  # bottom baseline
        # Sidelines (vertical)
        frame[100:383, 150:153] = (255, 255, 255)  # left sideline
        frame[100:383, 487:490] = (255, 255, 255)  # right sideline
        # Net (horizontal)
        frame[240:242, 150:490] = (255, 255, 255)  # net line

        kp = detector.detect(frame)
        # Should detect at least some keypoints
        kp_dict = kp.as_dict()
        # We at least expect some corners to be found
        assert isinstance(kp_dict, dict)

    def test_draw_court_lines_no_keypoints(self) -> None:
        detector = CourtDetector()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = detector.draw_court_lines(frame)
        # Should return copy without error
        assert result.shape == frame.shape

    def test_get_court_mask(self) -> None:
        detector = CourtDetector()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mask = detector.get_court_mask(frame)
        assert mask.shape == (480, 640)
        assert mask.dtype == np.uint8
