"""Tests for mini-court visualization."""

import numpy as np

from tennis_cv.visualization.mini_court import MiniCourt


class TestMiniCourt:
    def test_render_empty(self) -> None:
        court = MiniCourt()
        img = court.render()
        assert img.shape == (500, 250, 3)

    def test_render_with_players(self) -> None:
        court = MiniCourt()
        img = court.render(
            player_positions={1: (500, 400), 2: (500, 200)},
            use_homography=False,
        )
        assert img.shape == (500, 250, 3)

    def test_render_with_ball(self) -> None:
        court = MiniCourt()
        img = court.render(
            ball_position=(320, 240),
            use_homography=False,
        )
        assert img.shape == (500, 250, 3)

    def test_overlay_on_frame(self) -> None:
        court = MiniCourt()
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        result = court.overlay_on_frame(frame)
        assert result.shape == frame.shape

    def test_custom_dimensions(self) -> None:
        court = MiniCourt(width=300, height=600)
        img = court.render()
        assert img.shape == (600, 300, 3)
