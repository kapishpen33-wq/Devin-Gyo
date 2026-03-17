"""Tests for overlay visualization."""

import numpy as np

from tennis_cv.visualization.overlay import Overlay


class TestOverlay:
    def test_draw_stats_panel(self) -> None:
        overlay = Overlay()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        stats = {"Speed": "10 px/f", "Distance": "500 px"}
        result = overlay.draw_stats_panel(frame, stats)
        assert result.shape == frame.shape

    def test_draw_empty_stats(self) -> None:
        overlay = Overlay()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = overlay.draw_stats_panel(frame, {})
        assert result.shape == frame.shape

    def test_draw_player_info(self) -> None:
        overlay = Overlay()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = overlay.draw_player_info(frame, 1, (100, 100, 200, 300))
        assert result.shape == frame.shape

    def test_draw_ball_info(self) -> None:
        overlay = Overlay()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = overlay.draw_ball_info(frame, (200, 200), speed=5.0)
        assert result.shape == frame.shape

    def test_draw_frame_info(self) -> None:
        overlay = Overlay()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = overlay.draw_frame_info(frame, 10, 100, 30.0)
        assert result.shape == frame.shape

    def test_draw_title(self) -> None:
        overlay = Overlay()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = overlay.draw_title(frame, "Test", "Subtitle")
        assert result.shape == frame.shape

    def test_draw_heatmap(self) -> None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        positions = [(100, 100), (200, 200), (300, 300)]
        result = Overlay.draw_heatmap(frame, positions)
        assert result.shape == frame.shape
