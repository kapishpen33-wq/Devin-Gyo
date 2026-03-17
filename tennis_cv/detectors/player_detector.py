"""Player detection using YOLOv8."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO


@dataclass
class PlayerDetection:
    """A detected player bounding box."""

    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    player_id: int = -1

    @property
    def center(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @property
    def foot_position(self) -> tuple[int, int]:
        """Bottom center of bounding box (approximate foot position)."""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, y2)

    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]

    @property
    def area(self) -> int:
        return self.width * self.height


class PlayerDetector:
    """Detect tennis players in frames using YOLOv8.

    Filters YOLO person detections to identify the two main players
    on the court based on position and size heuristics.
    """

    # COCO class ID for 'person'
    PERSON_CLASS_ID = 0

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence_threshold: float = 0.5,
        device: str = "auto",
    ) -> None:
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self.device = device

    def detect(self, frame: np.ndarray) -> list[PlayerDetection]:
        """Detect all persons in a frame.

        Args:
            frame: BGR image (H, W, 3).

        Returns:
            List of PlayerDetection objects.
        """
        results = self.model.predict(
            frame,
            conf=self.confidence_threshold,
            classes=[self.PERSON_CLASS_ID],
            verbose=False,
            device=self.device if self.device != "auto" else None,
        )

        detections: list[PlayerDetection] = []
        if results and len(results) > 0:
            result = results[0]
            if result.boxes is not None:
                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    conf = float(box.conf[0].cpu().numpy())
                    detections.append(
                        PlayerDetection(
                            bbox=(int(x1), int(y1), int(x2), int(y2)),
                            confidence=conf,
                        )
                    )

        return detections

    def detect_players(
        self,
        frame: np.ndarray,
        court_keypoints: Optional[np.ndarray] = None,
    ) -> tuple[Optional[PlayerDetection], Optional[PlayerDetection]]:
        """Detect and identify the two main tennis players.

        Uses court position to determine near-side and far-side players.

        Args:
            frame: BGR image (H, W, 3).
            court_keypoints: Optional court keypoints for filtering.

        Returns:
            Tuple of (player_near, player_far), either can be None.
        """
        all_detections = self.detect(frame)

        if len(all_detections) == 0:
            return None, None

        # Filter by size (remove spectators/ball boys who appear very small)
        frame_area = frame.shape[0] * frame.shape[1]
        min_player_area = frame_area * 0.002  # At least 0.2% of frame
        max_player_area = frame_area * 0.3  # At most 30% of frame

        valid_detections = [d for d in all_detections if min_player_area < d.area < max_player_area]

        if len(valid_detections) == 0:
            return None, None

        if len(valid_detections) == 1:
            valid_detections[0].player_id = 1
            return valid_detections[0], None

        # Use court region to filter if keypoints are available
        if court_keypoints is not None and len(court_keypoints) >= 4:
            valid_detections = self._filter_by_court(valid_detections, court_keypoints, frame.shape)

        if len(valid_detections) == 0:
            return None, None

        # Sort by y-position: higher y = closer to camera (near player)
        valid_detections.sort(key=lambda d: d.foot_position[1], reverse=True)

        # Take the largest detection in each half (top/bottom) of the frame
        mid_y = frame.shape[0] // 2
        near_candidates = [d for d in valid_detections if d.foot_position[1] > mid_y]
        far_candidates = [d for d in valid_detections if d.foot_position[1] <= mid_y]

        player_near = None
        player_far = None

        if near_candidates:
            player_near = max(near_candidates, key=lambda d: d.area)
            player_near.player_id = 1

        if far_candidates:
            player_far = max(far_candidates, key=lambda d: d.area)
            player_far.player_id = 2

        return player_near, player_far

    def detect_in_video(
        self, frames: list[np.ndarray]
    ) -> list[tuple[Optional[PlayerDetection], Optional[PlayerDetection]]]:
        """Detect players across all frames.

        Args:
            frames: List of BGR images.

        Returns:
            List of (player_near, player_far) tuples for each frame.
        """
        results: list[tuple[Optional[PlayerDetection], Optional[PlayerDetection]]] = []
        for frame in frames:
            p_near, p_far = self.detect_players(frame)
            results.append((p_near, p_far))
        return results

    def draw_detections(
        self,
        frame: np.ndarray,
        player_near: Optional[PlayerDetection] = None,
        player_far: Optional[PlayerDetection] = None,
        near_color: tuple[int, int, int] = (0, 0, 255),
        far_color: tuple[int, int, int] = (255, 0, 0),
        thickness: int = 2,
    ) -> np.ndarray:
        """Draw player bounding boxes on a frame."""
        output = frame.copy()

        for player, color, label in [
            (player_near, near_color, "Player 1 (Near)"),
            (player_far, far_color, "Player 2 (Far)"),
        ]:
            if player is not None:
                x1, y1, x2, y2 = player.bbox
                cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness)
                label_text = f"{label} ({player.confidence:.2f})"
                cv2.putText(
                    output,
                    label_text,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                )
                # Draw foot position
                cv2.circle(output, player.foot_position, 5, color, -1)

        return output

    def _filter_by_court(
        self,
        detections: list[PlayerDetection],
        court_keypoints: np.ndarray,
        frame_shape: tuple[int, ...],
    ) -> list[PlayerDetection]:
        """Filter detections to only include those near the court area."""
        if len(court_keypoints) < 4:
            return detections

        # Create a convex hull from court keypoints with some margin
        hull = cv2.convexHull(court_keypoints.reshape(-1, 1, 2).astype(np.int32))

        # Expand the hull slightly to include players at court edges
        margin = int(max(frame_shape[0], frame_shape[1]) * 0.1)

        filtered: list[PlayerDetection] = []
        for det in detections:
            foot = det.foot_position
            # Check if foot position is within expanded court area
            dist = cv2.pointPolygonTest(hull, (float(foot[0]), float(foot[1])), True)
            if dist > -margin:
                filtered.append(det)

        return filtered if filtered else detections
