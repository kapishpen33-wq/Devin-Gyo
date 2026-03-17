"""Tennis court line detection using Hough transform and color filtering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from tennis_cv.utils.geometry import line_intersection


@dataclass
class CourtKeypoints:
    """Keypoints representing the detected tennis court corners and line intersections."""

    top_left: Optional[tuple[float, float]] = None
    top_right: Optional[tuple[float, float]] = None
    bottom_left: Optional[tuple[float, float]] = None
    bottom_right: Optional[tuple[float, float]] = None
    net_left: Optional[tuple[float, float]] = None
    net_right: Optional[tuple[float, float]] = None
    service_top_left: Optional[tuple[float, float]] = None
    service_top_right: Optional[tuple[float, float]] = None
    service_bottom_left: Optional[tuple[float, float]] = None
    service_bottom_right: Optional[tuple[float, float]] = None
    center_service_top: Optional[tuple[float, float]] = None
    center_service_bottom: Optional[tuple[float, float]] = None

    def as_array(self) -> np.ndarray:
        """Return all non-None keypoints as an Nx2 array."""
        points = []
        for name in self.__dataclass_fields__:
            pt = getattr(self, name)
            if pt is not None:
                points.append(pt)
        return np.array(points, dtype=np.float32) if points else np.empty((0, 2), dtype=np.float32)

    def as_dict(self) -> dict[str, tuple[float, float]]:
        """Return all non-None keypoints as a dictionary."""
        result: dict[str, tuple[float, float]] = {}
        for name in self.__dataclass_fields__:
            pt = getattr(self, name)
            if pt is not None:
                result[name] = pt
        return result


@dataclass
class DetectedLine:
    """A detected line segment in the image."""

    x1: float
    y1: float
    x2: float
    y2: float
    angle: float = 0.0

    @property
    def start(self) -> tuple[float, float]:
        return (self.x1, self.y1)

    @property
    def end(self) -> tuple[float, float]:
        return (self.x2, self.y2)

    @property
    def length(self) -> float:
        return float(np.sqrt((self.x2 - self.x1) ** 2 + (self.y2 - self.y1) ** 2))

    @property
    def midpoint(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)


class CourtDetector:
    """Detect tennis court lines and keypoints in video frames.

    Uses color filtering (white line detection) combined with Hough line
    transform to find court lines, then classifies them as horizontal or
    vertical and finds intersections to produce court keypoints.
    """

    def __init__(
        self,
        white_thresh: int = 200,
        hough_threshold: int = 80,
        min_line_length: int = 100,
        max_line_gap: int = 30,
        canny_low: int = 50,
        canny_high: int = 150,
    ) -> None:
        self.white_thresh = white_thresh
        self.hough_threshold = hough_threshold
        self.min_line_length = min_line_length
        self.max_line_gap = max_line_gap
        self.canny_low = canny_low
        self.canny_high = canny_high

        self._cached_keypoints: Optional[CourtKeypoints] = None
        self._cached_homography: Optional[np.ndarray] = None
        self._horizontal_lines: list[DetectedLine] = []
        self._vertical_lines: list[DetectedLine] = []

    def detect(self, frame: np.ndarray) -> CourtKeypoints:
        """Detect court keypoints in a single frame.

        Args:
            frame: BGR image (H, W, 3).

        Returns:
            CourtKeypoints with detected court corners.
        """
        court_mask = self._create_court_mask(frame)
        lines = self._detect_lines(court_mask)

        if len(lines) == 0:
            return CourtKeypoints()

        self._horizontal_lines, self._vertical_lines = self._classify_lines(lines)
        keypoints = self._find_keypoints(self._horizontal_lines, self._vertical_lines, frame.shape)
        self._cached_keypoints = keypoints
        return keypoints

    def detect_in_video(self, frames: list[np.ndarray], sample_rate: int = 5) -> CourtKeypoints:
        """Detect court keypoints by averaging detections across multiple frames.

        Args:
            frames: List of BGR images.
            sample_rate: Process every Nth frame.

        Returns:
            CourtKeypoints averaged across sampled frames.
        """
        all_keypoints: list[dict[str, tuple[float, float]]] = []
        for i in range(0, len(frames), sample_rate):
            kp = self.detect(frames[i])
            kp_dict = kp.as_dict()
            if len(kp_dict) >= 4:
                all_keypoints.append(kp_dict)

        if not all_keypoints:
            return CourtKeypoints()

        return self._average_keypoints(all_keypoints)

    def get_court_mask(self, frame: np.ndarray) -> np.ndarray:
        """Return the binary mask used for court detection."""
        return self._create_court_mask(frame)

    def draw_court_lines(
        self,
        frame: np.ndarray,
        keypoints: Optional[CourtKeypoints] = None,
        color: tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2,
    ) -> np.ndarray:
        """Draw detected court lines and keypoints on a frame.

        Args:
            frame: BGR image to draw on (will be copied).
            keypoints: Court keypoints to draw. Uses cached if None.
            color: BGR color for drawing.
            thickness: Line thickness.

        Returns:
            Frame with court lines drawn.
        """
        output = frame.copy()
        kp = keypoints or self._cached_keypoints
        if kp is None:
            return output

        kp_dict = kp.as_dict()

        # Draw keypoints as circles
        for name, pt in kp_dict.items():
            center = (int(pt[0]), int(pt[1]))
            cv2.circle(output, center, 6, color, -1)
            cv2.putText(
                output,
                name[:3],
                (center[0] + 8, center[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1,
            )

        # Draw court outline if we have corners
        corners = ["top_left", "top_right", "bottom_right", "bottom_left"]
        available_corners = [kp_dict[c] for c in corners if c in kp_dict]
        if len(available_corners) == 4:
            pts = np.array(available_corners, dtype=np.int32)
            cv2.polylines(output, [pts], True, color, thickness)

        # Draw service lines
        service_pairs = [
            ("service_top_left", "service_top_right"),
            ("service_bottom_left", "service_bottom_right"),
            ("center_service_top", "center_service_bottom"),
            ("net_left", "net_right"),
        ]
        for p1_name, p2_name in service_pairs:
            if p1_name in kp_dict and p2_name in kp_dict:
                pt1 = (int(kp_dict[p1_name][0]), int(kp_dict[p1_name][1]))
                pt2 = (int(kp_dict[p2_name][0]), int(kp_dict[p2_name][1]))
                cv2.line(output, pt1, pt2, color, thickness)

        return output

    def _create_court_mask(self, frame: np.ndarray) -> np.ndarray:
        """Create a binary mask highlighting white court lines."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Apply adaptive threshold to find bright regions
        _, white_mask = cv2.threshold(gray, self.white_thresh, 255, cv2.THRESH_BINARY)

        # Also use HSV to filter white pixels (low saturation, high value)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_white = np.array([0, 0, self.white_thresh])
        upper_white = np.array([180, 50, 255])
        hsv_mask = cv2.inRange(hsv, lower_white, upper_white)

        # Combine both masks
        combined = cv2.bitwise_and(white_mask, hsv_mask)

        # Clean up with morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel, iterations=1)

        return combined

    def _detect_lines(self, mask: np.ndarray) -> list[DetectedLine]:
        """Detect lines using Canny edge detection + Hough transform."""
        edges = cv2.Canny(mask, self.canny_low, self.canny_high)
        lines_raw = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=self.hough_threshold,
            minLineLength=self.min_line_length,
            maxLineGap=self.max_line_gap,
        )

        if lines_raw is None:
            return []

        lines: list[DetectedLine] = []
        for raw_line in lines_raw:
            x1, y1, x2, y2 = raw_line[0]
            angle = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            lines.append(DetectedLine(x1=x1, y1=y1, x2=x2, y2=y2, angle=angle))

        return lines

    def _classify_lines(
        self, lines: list[DetectedLine]
    ) -> tuple[list[DetectedLine], list[DetectedLine]]:
        """Classify lines as horizontal or vertical based on angle."""
        horizontal: list[DetectedLine] = []
        vertical: list[DetectedLine] = []

        for line in lines:
            abs_angle = abs(line.angle)
            if abs_angle < 30 or abs_angle > 150:
                horizontal.append(line)
            elif 60 < abs_angle < 120:
                vertical.append(line)

        # Merge nearby lines
        horizontal = self._merge_similar_lines(horizontal, is_horizontal=True)
        vertical = self._merge_similar_lines(vertical, is_horizontal=False)

        return horizontal, vertical

    def _merge_similar_lines(
        self,
        lines: list[DetectedLine],
        is_horizontal: bool,
        distance_thresh: float = 30.0,
    ) -> list[DetectedLine]:
        """Merge lines that are close together and have similar angles."""
        if not lines:
            return []

        # Sort by position (y for horizontal, x for vertical)
        if is_horizontal:
            lines.sort(key=lambda ln: (ln.y1 + ln.y2) / 2)
        else:
            lines.sort(key=lambda ln: (ln.x1 + ln.x2) / 2)

        merged: list[DetectedLine] = [lines[0]]
        for line in lines[1:]:
            last = merged[-1]
            if is_horizontal:
                pos_diff = abs((line.y1 + line.y2) / 2 - (last.y1 + last.y2) / 2)
            else:
                pos_diff = abs((line.x1 + line.x2) / 2 - (last.x1 + last.x2) / 2)

            if pos_diff < distance_thresh:
                # Merge: take the longer line or average
                if line.length > last.length:
                    merged[-1] = line
            else:
                merged.append(line)

        return merged

    def _find_keypoints(
        self,
        h_lines: list[DetectedLine],
        v_lines: list[DetectedLine],
        frame_shape: tuple[int, ...],
    ) -> CourtKeypoints:
        """Find court keypoints from classified horizontal and vertical lines."""
        keypoints = CourtKeypoints()

        if len(h_lines) < 2 or len(v_lines) < 2:
            return keypoints

        # Sort horizontal lines by y-position (top to bottom)
        h_lines.sort(key=lambda ln: (ln.y1 + ln.y2) / 2)
        # Sort vertical lines by x-position (left to right)
        v_lines.sort(key=lambda ln: (ln.x1 + ln.x2) / 2)

        top_line = h_lines[0]
        bottom_line = h_lines[-1]
        left_line = v_lines[0]
        right_line = v_lines[-1]

        # Find court corners as intersections of boundary lines
        keypoints.top_left = line_intersection(
            (top_line.start, top_line.end), (left_line.start, left_line.end)
        )
        keypoints.top_right = line_intersection(
            (top_line.start, top_line.end), (right_line.start, right_line.end)
        )
        keypoints.bottom_left = line_intersection(
            (bottom_line.start, bottom_line.end), (left_line.start, left_line.end)
        )
        keypoints.bottom_right = line_intersection(
            (bottom_line.start, bottom_line.end), (right_line.start, right_line.end)
        )

        # Find net line (middle horizontal line)
        if len(h_lines) >= 3:
            mid_idx = len(h_lines) // 2
            net_line = h_lines[mid_idx]
            keypoints.net_left = line_intersection(
                (net_line.start, net_line.end), (left_line.start, left_line.end)
            )
            keypoints.net_right = line_intersection(
                (net_line.start, net_line.end), (right_line.start, right_line.end)
            )

        # Find service box lines
        if len(h_lines) >= 4:
            # Service lines are between the baseline and net
            upper_service = h_lines[1] if len(h_lines) > 2 else None
            lower_service = h_lines[-2] if len(h_lines) > 2 else None

            if upper_service is not None:
                keypoints.service_top_left = line_intersection(
                    (upper_service.start, upper_service.end),
                    (left_line.start, left_line.end),
                )
                keypoints.service_top_right = line_intersection(
                    (upper_service.start, upper_service.end),
                    (right_line.start, right_line.end),
                )

            if lower_service is not None:
                keypoints.service_bottom_left = line_intersection(
                    (lower_service.start, lower_service.end),
                    (left_line.start, left_line.end),
                )
                keypoints.service_bottom_right = line_intersection(
                    (lower_service.start, lower_service.end),
                    (right_line.start, right_line.end),
                )

        # Find center service line
        if len(v_lines) >= 3:
            center_v = v_lines[len(v_lines) // 2]
            if len(h_lines) >= 3:
                net_line = h_lines[len(h_lines) // 2]
                keypoints.center_service_top = line_intersection(
                    (center_v.start, center_v.end),
                    (h_lines[1].start, h_lines[1].end)
                    if len(h_lines) > 2
                    else (top_line.start, top_line.end),
                )
                keypoints.center_service_bottom = line_intersection(
                    (center_v.start, center_v.end),
                    (h_lines[-2].start, h_lines[-2].end)
                    if len(h_lines) > 2
                    else (bottom_line.start, bottom_line.end),
                )

        return keypoints

    def _average_keypoints(
        self, all_keypoints: list[dict[str, tuple[float, float]]]
    ) -> CourtKeypoints:
        """Average keypoints across multiple detections."""
        accumulated: dict[str, list[tuple[float, float]]] = {}

        for kp_dict in all_keypoints:
            for name, pt in kp_dict.items():
                if name not in accumulated:
                    accumulated[name] = []
                accumulated[name].append(pt)

        averaged = CourtKeypoints()
        for name, pts in accumulated.items():
            if len(pts) >= 2:
                avg_x = float(np.mean([p[0] for p in pts]))
                avg_y = float(np.mean([p[1] for p in pts]))
                setattr(averaged, name, (avg_x, avg_y))
            elif len(pts) == 1:
                setattr(averaged, name, pts[0])

        return averaged
