"""Geometry utilities for court mapping and coordinate transforms."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


def compute_homography(
    src_points: np.ndarray,
    dst_points: np.ndarray,
) -> Optional[np.ndarray]:
    """Compute homography matrix from source to destination points.

    Args:
        src_points: Source points, shape (N, 2).
        dst_points: Destination points, shape (N, 2).

    Returns:
        3x3 homography matrix, or None if computation fails.
    """
    src = np.array(src_points, dtype=np.float32)
    dst = np.array(dst_points, dtype=np.float32)

    if len(src) < 4 or len(dst) < 4:
        return None

    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    return H


def transform_point(
    point: tuple[float, float],
    homography: np.ndarray,
) -> tuple[float, float]:
    """Transform a single point using a homography matrix.

    Args:
        point: (x, y) coordinates.
        homography: 3x3 homography matrix.

    Returns:
        Transformed (x, y) coordinates.
    """
    pt = np.array([point[0], point[1], 1.0], dtype=np.float64)
    transformed = homography @ pt
    if abs(transformed[2]) < 1e-10:
        return (0.0, 0.0)
    return (
        float(transformed[0] / transformed[2]),
        float(transformed[1] / transformed[2]),
    )


def line_intersection(
    line1: tuple[tuple[float, float], tuple[float, float]],
    line2: tuple[tuple[float, float], tuple[float, float]],
) -> Optional[tuple[float, float]]:
    """Find the intersection point of two lines.

    Each line is defined by two points: ((x1, y1), (x2, y2)).

    Returns:
        Intersection point (x, y), or None if lines are parallel.
    """
    (x1, y1), (x2, y2) = line1
    (x3, y3), (x4, y4) = line2

    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-10:
        return None

    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    px = x1 + t * (x2 - x1)
    py = y1 + t * (y2 - y1)
    return (px, py)


def distance_between_points(
    p1: tuple[float, float],
    p2: tuple[float, float],
) -> float:
    """Euclidean distance between two 2D points."""
    return float(np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2))


def angle_between_lines(
    line1: tuple[tuple[float, float], tuple[float, float]],
    line2: tuple[tuple[float, float], tuple[float, float]],
) -> float:
    """Compute the angle (in degrees) between two lines."""
    (x1, y1), (x2, y2) = line1
    (x3, y3), (x4, y4) = line2

    v1 = np.array([x2 - x1, y2 - y1])
    v2 = np.array([x4 - x3, y4 - y3])

    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)

    if norm1 < 1e-10 or norm2 < 1e-10:
        return 0.0

    cos_angle = np.clip(np.dot(v1, v2) / (norm1 * norm2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_angle)))
