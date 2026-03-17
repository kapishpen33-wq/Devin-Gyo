"""Tests for geometry utilities."""

import numpy as np

from tennis_cv.utils.geometry import (
    angle_between_lines,
    compute_homography,
    distance_between_points,
    line_intersection,
    transform_point,
)


class TestLineIntersection:
    def test_perpendicular_lines(self) -> None:
        line1 = ((0.0, 5.0), (10.0, 5.0))
        line2 = ((5.0, 0.0), (5.0, 10.0))
        result = line_intersection(line1, line2)
        assert result is not None
        assert abs(result[0] - 5.0) < 1e-6
        assert abs(result[1] - 5.0) < 1e-6

    def test_parallel_lines(self) -> None:
        line1 = ((0.0, 0.0), (10.0, 0.0))
        line2 = ((0.0, 5.0), (10.0, 5.0))
        result = line_intersection(line1, line2)
        assert result is None

    def test_diagonal_lines(self) -> None:
        line1 = ((0.0, 0.0), (10.0, 10.0))
        line2 = ((0.0, 10.0), (10.0, 0.0))
        result = line_intersection(line1, line2)
        assert result is not None
        assert abs(result[0] - 5.0) < 1e-6
        assert abs(result[1] - 5.0) < 1e-6


class TestDistanceBetweenPoints:
    def test_zero_distance(self) -> None:
        assert distance_between_points((0.0, 0.0), (0.0, 0.0)) == 0.0

    def test_horizontal_distance(self) -> None:
        assert abs(distance_between_points((0.0, 0.0), (3.0, 0.0)) - 3.0) < 1e-6

    def test_diagonal_distance(self) -> None:
        assert abs(distance_between_points((0.0, 0.0), (3.0, 4.0)) - 5.0) < 1e-6


class TestHomography:
    def test_identity_transform(self) -> None:
        src = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.float32)
        dst = src.copy()
        H = compute_homography(src, dst)
        assert H is not None
        # Should be close to identity
        assert np.allclose(H, np.eye(3), atol=0.1)

    def test_translation(self) -> None:
        src = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.float32)
        dst = src + np.array([50, 30], dtype=np.float32)
        H = compute_homography(src, dst)
        assert H is not None
        result = transform_point((0.0, 0.0), H)
        assert abs(result[0] - 50.0) < 1.0
        assert abs(result[1] - 30.0) < 1.0

    def test_insufficient_points(self) -> None:
        src = np.array([[0, 0], [100, 0]], dtype=np.float32)
        dst = np.array([[0, 0], [100, 0]], dtype=np.float32)
        H = compute_homography(src, dst)
        assert H is None


class TestAngleBetweenLines:
    def test_parallel_lines(self) -> None:
        line1 = ((0.0, 0.0), (10.0, 0.0))
        line2 = ((0.0, 5.0), (10.0, 5.0))
        assert abs(angle_between_lines(line1, line2)) < 1e-6

    def test_perpendicular_lines(self) -> None:
        line1 = ((0.0, 0.0), (10.0, 0.0))
        line2 = ((0.0, 0.0), (0.0, 10.0))
        assert abs(angle_between_lines(line1, line2) - 90.0) < 1e-6

    def test_zero_length_line(self) -> None:
        line1 = ((0.0, 0.0), (0.0, 0.0))
        line2 = ((0.0, 0.0), (10.0, 0.0))
        assert angle_between_lines(line1, line2) == 0.0
