"""Tests for configuration."""

from tennis_cv.config import PipelineConfig


class TestPipelineConfig:
    def test_defaults(self) -> None:
        config = PipelineConfig()
        assert config.court.white_thresh == 200
        assert config.player.model_path == "yolov8n.pt"
        assert config.ball.min_radius == 3
        assert config.tracker.ball_max_missing_frames == 10
        assert config.visualization.draw_mini_court is True
        assert config.verbose is True

    def test_custom_values(self) -> None:
        config = PipelineConfig()
        config.court.white_thresh = 180
        config.player.confidence_threshold = 0.7
        assert config.court.white_thresh == 180
        assert config.player.confidence_threshold == 0.7
