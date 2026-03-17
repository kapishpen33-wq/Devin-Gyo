"""Mini-court bird's-eye view visualization."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from tennis_cv.utils.geometry import compute_homography, transform_point

# Standard tennis court dimensions in feet
COURT_LENGTH = 78.0  # feet
COURT_WIDTH = 36.0  # feet (doubles)
SINGLES_WIDTH = 27.0  # feet (singles)
SERVICE_LINE_DIST = 21.0  # feet from net
NET_TO_BASELINE = 39.0  # feet
CENTER_MARK_LENGTH = 0.33  # feet


class MiniCourt:
    """Render a bird's-eye view mini-court with player/ball positions.

    Creates a scaled top-down view of the tennis court and maps
    player/ball positions from the camera frame onto it using
    homography transformation.
    """

    def __init__(
        self,
        width: int = 250,
        height: int = 500,
        margin: int = 30,
        background_color: tuple[int, int, int] = (34, 100, 34),
        line_color: tuple[int, int, int] = (255, 255, 255),
        position: tuple[int, int] = (20, 20),
    ) -> None:
        self.width = width
        self.height = height
        self.margin = margin
        self.background_color = background_color
        self.line_color = line_color
        self.position = position  # Position on overlay frame

        # Calculate scale factors
        self._court_width = self.width - 2 * self.margin
        self._court_height = self.height - 2 * self.margin
        self._scale_x = self._court_width / COURT_WIDTH
        self._scale_y = self._court_height / COURT_LENGTH

        # Pre-render the empty court
        self._base_court = self._render_court()
        self._homography: Optional[np.ndarray] = None

    def set_homography(
        self,
        frame_points: np.ndarray,
        court_points: Optional[np.ndarray] = None,
    ) -> None:
        """Set the homography for mapping frame coordinates to court coordinates.

        Args:
            frame_points: Points in the camera frame (Nx2).
            court_points: Corresponding points on the court (Nx2).
                         If None, uses standard court corner positions.
        """
        if court_points is None:
            court_points = self._get_standard_court_corners()

        self._homography = compute_homography(frame_points, court_points)

    def render(
        self,
        player_positions: Optional[dict[int, tuple[int, int]]] = None,
        ball_position: Optional[tuple[int, int]] = None,
        use_homography: bool = True,
    ) -> np.ndarray:
        """Render the mini-court with current positions.

        Args:
            player_positions: Dict mapping player_id to (x, y) in frame coords.
            ball_position: Ball (x, y) in frame coordinates.
            use_homography: Whether to transform positions using homography.

        Returns:
            Mini-court image (H, W, 3) BGR.
        """
        court = self._base_court.copy()

        if player_positions:
            colors = {
                1: (0, 0, 255),  # Red for player 1 (near)
                2: (255, 0, 0),  # Blue for player 2 (far)
            }
            for pid, pos in player_positions.items():
                court_pos = self._map_to_court(pos, use_homography)
                if court_pos is not None:
                    color = colors.get(pid, (0, 255, 0))
                    cv2.circle(court, court_pos, 8, color, -1)
                    cv2.circle(court, court_pos, 9, (255, 255, 255), 1)
                    cv2.putText(
                        court,
                        f"P{pid}",
                        (court_pos[0] + 10, court_pos[1] + 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        color,
                        1,
                    )

        if ball_position is not None:
            court_pos = self._map_to_court(ball_position, use_homography)
            if court_pos is not None:
                cv2.circle(court, court_pos, 5, (0, 255, 255), -1)
                cv2.circle(court, court_pos, 6, (255, 255, 255), 1)

        return court

    def overlay_on_frame(
        self,
        frame: np.ndarray,
        player_positions: Optional[dict[int, tuple[int, int]]] = None,
        ball_position: Optional[tuple[int, int]] = None,
        alpha: float = 0.85,
    ) -> np.ndarray:
        """Overlay the mini-court on a video frame.

        Args:
            frame: BGR image to overlay on (will be copied).
            player_positions: Player positions in frame coordinates.
            ball_position: Ball position in frame coordinates.
            alpha: Opacity of the mini-court overlay.

        Returns:
            Frame with mini-court overlaid.
        """
        output = frame.copy()
        court = self.render(player_positions, ball_position)

        x, y = self.position
        h, w = court.shape[:2]

        # Ensure we don't go out of bounds
        frame_h, frame_w = output.shape[:2]
        if x + w > frame_w:
            w = frame_w - x
        if y + h > frame_h:
            h = frame_h - y

        court_region = court[:h, :w]

        # Alpha blend
        roi = output[y : y + h, x : x + w]
        blended = cv2.addWeighted(court_region, alpha, roi, 1 - alpha, 0)
        output[y : y + h, x : x + w] = blended

        return output

    def _render_court(self) -> np.ndarray:
        """Render the base tennis court diagram."""
        court = np.full(
            (self.height, self.width, 3),
            self.background_color,
            dtype=np.uint8,
        )

        m = self.margin
        cw = self._court_width
        ch = self._court_height
        sx = self._scale_x
        sy = self._scale_y

        # Court outline (doubles)
        cv2.rectangle(
            court,
            (m, m),
            (m + cw, m + ch),
            self.line_color,
            2,
        )

        # Singles sidelines
        singles_offset = int((COURT_WIDTH - SINGLES_WIDTH) / 2 * sx)
        cv2.line(
            court,
            (m + singles_offset, m),
            (m + singles_offset, m + ch),
            self.line_color,
            1,
        )
        cv2.line(
            court,
            (m + cw - singles_offset, m),
            (m + cw - singles_offset, m + ch),
            self.line_color,
            1,
        )

        # Net line (center horizontal)
        net_y = m + ch // 2
        cv2.line(
            court,
            (m, net_y),
            (m + cw, net_y),
            self.line_color,
            2,
        )

        # Service lines
        service_dist = int(SERVICE_LINE_DIST * sy)
        cv2.line(
            court,
            (m + singles_offset, net_y - service_dist),
            (m + cw - singles_offset, net_y - service_dist),
            self.line_color,
            1,
        )
        cv2.line(
            court,
            (m + singles_offset, net_y + service_dist),
            (m + cw - singles_offset, net_y + service_dist),
            self.line_color,
            1,
        )

        # Center service line
        center_x = m + cw // 2
        cv2.line(
            court,
            (center_x, net_y - service_dist),
            (center_x, net_y + service_dist),
            self.line_color,
            1,
        )

        # Center marks on baselines
        center_mark = int(CENTER_MARK_LENGTH * sy * 10)
        cv2.line(
            court,
            (center_x, m),
            (center_x, m + center_mark),
            self.line_color,
            1,
        )
        cv2.line(
            court,
            (center_x, m + ch - center_mark),
            (center_x, m + ch),
            self.line_color,
            1,
        )

        # Label
        cv2.putText(
            court,
            "Court View",
            (m, self.height - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (200, 200, 200),
            1,
        )

        return court

    def _map_to_court(
        self,
        frame_pos: tuple[int, int],
        use_homography: bool = True,
    ) -> Optional[tuple[int, int]]:
        """Map a frame position to mini-court coordinates."""
        if use_homography and self._homography is not None:
            court_pos = transform_point(
                (float(frame_pos[0]), float(frame_pos[1])),
                self._homography,
            )
            # Convert from real-world court coords to pixel coords
            px = int(self.margin + court_pos[0] * self._scale_x)
            py = int(self.margin + court_pos[1] * self._scale_y)
        else:
            # Simple linear mapping (fallback)
            px = int(self.margin + frame_pos[0] * self._court_width / 1920)
            py = int(self.margin + frame_pos[1] * self._court_height / 1080)

        # Clamp to court bounds
        px = max(self.margin, min(px, self.margin + self._court_width))
        py = max(self.margin, min(py, self.margin + self._court_height))

        return (px, py)

    def _get_standard_court_corners(self) -> np.ndarray:
        """Get standard court corner positions in real-world coordinates."""
        return np.array(
            [
                [0.0, 0.0],  # top-left
                [COURT_WIDTH, 0.0],  # top-right
                [COURT_WIDTH, COURT_LENGTH],  # bottom-right
                [0.0, COURT_LENGTH],  # bottom-left
            ],
            dtype=np.float32,
        )
