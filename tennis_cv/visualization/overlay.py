"""Video overlay utilities for drawing analysis results on frames."""

from __future__ import annotations

import cv2
import numpy as np


class Overlay:
    """Draw analysis overlays on video frames.

    Provides methods to draw stats panels, player info, ball trajectory,
    and other analysis results on video frames.
    """

    def __init__(
        self,
        font: int = cv2.FONT_HERSHEY_SIMPLEX,
        font_scale: float = 0.5,
        font_thickness: int = 1,
        text_color: tuple[int, int, int] = (255, 255, 255),
        panel_color: tuple[int, int, int] = (0, 0, 0),
        panel_alpha: float = 0.7,
    ) -> None:
        self.font = font
        self.font_scale = font_scale
        self.font_thickness = font_thickness
        self.text_color = text_color
        self.panel_color = panel_color
        self.panel_alpha = panel_alpha

    def draw_stats_panel(
        self,
        frame: np.ndarray,
        stats: dict[str, str],
        position: tuple[int, int] = (10, 10),
        panel_width: int = 220,
    ) -> np.ndarray:
        """Draw a stats panel with key-value pairs.

        Args:
            frame: BGR image to draw on (will be copied).
            stats: Dictionary of stat name to value string.
            position: Top-left corner of the panel.
            panel_width: Width of the panel.

        Returns:
            Frame with stats panel drawn.
        """
        output = frame.copy()
        if not stats:
            return output

        x, y = position
        line_height = 25
        panel_height = len(stats) * line_height + 20

        # Draw semi-transparent background
        overlay = output.copy()
        cv2.rectangle(
            overlay,
            (x, y),
            (x + panel_width, y + panel_height),
            self.panel_color,
            -1,
        )
        cv2.addWeighted(overlay, self.panel_alpha, output, 1 - self.panel_alpha, 0, output)

        # Draw border
        cv2.rectangle(
            output,
            (x, y),
            (x + panel_width, y + panel_height),
            (100, 100, 100),
            1,
        )

        # Draw stats
        current_y = y + 20
        for key, value in stats.items():
            text = f"{key}: {value}"
            cv2.putText(
                output,
                text,
                (x + 10, current_y),
                self.font,
                self.font_scale,
                self.text_color,
                self.font_thickness,
            )
            current_y += line_height

        return output

    def draw_player_info(
        self,
        frame: np.ndarray,
        player_id: int,
        bbox: tuple[int, int, int, int],
        speed: float = 0.0,
        color: tuple[int, int, int] = (0, 255, 0),
    ) -> np.ndarray:
        """Draw player bounding box with info overlay."""
        output = frame.copy()
        x1, y1, x2, y2 = bbox

        # Draw bounding box
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

        # Draw label background
        label = f"Player {player_id}"
        if speed > 0:
            label += f" | {speed:.1f} px/f"

        (text_w, text_h), _ = cv2.getTextSize(
            label, self.font, self.font_scale, self.font_thickness
        )
        cv2.rectangle(
            output,
            (x1, y1 - text_h - 10),
            (x1 + text_w + 10, y1),
            color,
            -1,
        )
        cv2.putText(
            output,
            label,
            (x1 + 5, y1 - 5),
            self.font,
            self.font_scale,
            (0, 0, 0),
            self.font_thickness,
        )

        return output

    def draw_ball_info(
        self,
        frame: np.ndarray,
        position: tuple[int, int],
        speed: float = 0.0,
        is_predicted: bool = False,
    ) -> np.ndarray:
        """Draw ball position with speed info."""
        output = frame.copy()

        color = (0, 200, 255) if not is_predicted else (0, 100, 200)
        cv2.circle(output, position, 6, color, -1)
        cv2.circle(output, position, 7, (255, 255, 255), 1)

        if speed > 0:
            label = f"{speed:.0f} px/f"
            if is_predicted:
                label += " (pred)"
            cv2.putText(
                output,
                label,
                (position[0] + 10, position[1] - 10),
                self.font,
                0.4,
                color,
                1,
            )

        return output

    def draw_frame_info(
        self,
        frame: np.ndarray,
        frame_number: int,
        total_frames: int,
        fps: float,
    ) -> np.ndarray:
        """Draw frame number and progress at the bottom of the frame."""
        output = frame.copy()
        h, w = output.shape[:2]

        # Progress bar
        progress = frame_number / max(total_frames, 1)
        bar_width = w - 40
        bar_y = h - 15
        cv2.rectangle(output, (20, bar_y), (20 + bar_width, bar_y + 5), (50, 50, 50), -1)
        cv2.rectangle(
            output,
            (20, bar_y),
            (20 + int(bar_width * progress), bar_y + 5),
            (0, 200, 0),
            -1,
        )

        # Frame info
        time_s = frame_number / max(fps, 1)
        info = f"Frame {frame_number}/{total_frames} | {time_s:.1f}s"
        cv2.putText(
            output,
            info,
            (20, bar_y - 5),
            self.font,
            0.4,
            (200, 200, 200),
            1,
        )

        return output

    def draw_title(
        self,
        frame: np.ndarray,
        title: str,
        subtitle: str = "",
    ) -> np.ndarray:
        """Draw a title bar at the top of the frame."""
        output = frame.copy()
        h, w = output.shape[:2]

        # Title background
        title_h = 40 if not subtitle else 55
        overlay = output.copy()
        cv2.rectangle(overlay, (0, 0), (w, title_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, output, 0.4, 0, output)

        # Title text
        cv2.putText(
            output,
            title,
            (15, 25),
            self.font,
            0.7,
            self.text_color,
            2,
        )

        if subtitle:
            cv2.putText(
                output,
                subtitle,
                (15, 45),
                self.font,
                0.4,
                (180, 180, 180),
                1,
            )

        return output

    @staticmethod
    def draw_heatmap(
        frame: np.ndarray,
        positions: list[tuple[int, int]],
        radius: int = 30,
        alpha: float = 0.5,
    ) -> np.ndarray:
        """Draw a heatmap overlay from a list of positions."""
        output = frame.copy()
        h, w = output.shape[:2]

        heatmap = np.zeros((h, w), dtype=np.float32)
        for pos in positions:
            x, y = pos
            if 0 <= x < w and 0 <= y < h:
                cv2.circle(heatmap, (x, y), radius, 1.0, -1)

        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()

        heatmap_color = cv2.applyColorMap((heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET)
        mask = heatmap > 0.01
        mask_3d = np.stack([mask] * 3, axis=-1)

        blended = output.copy()
        blended[mask_3d] = cv2.addWeighted(heatmap_color, alpha, output, 1 - alpha, 0)[mask_3d]

        return blended
