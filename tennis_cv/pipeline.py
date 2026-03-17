"""Main analysis pipeline that orchestrates all tennis CV components."""

from __future__ import annotations

import time
from typing import Optional

import numpy as np

from tennis_cv.config import PipelineConfig
from tennis_cv.detectors.ball_detector import BallDetector
from tennis_cv.detectors.court_detector import CourtDetector, CourtKeypoints
from tennis_cv.detectors.player_detector import PlayerDetector
from tennis_cv.trackers.ball_tracker import BallTracker, BallTrajectory
from tennis_cv.trackers.player_tracker import PlayerTracker
from tennis_cv.utils.video_io import VideoReader, VideoWriter
from tennis_cv.visualization.mini_court import MiniCourt
from tennis_cv.visualization.overlay import Overlay


class TennisAnalyzer:
    """End-to-end tennis match analysis pipeline.

    Orchestrates court detection, player detection, ball tracking,
    and visualization to produce an annotated output video.
    """

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self.config = config or PipelineConfig()
        self._setup_components()

    def analyze_video(
        self,
        input_path: str,
        output_path: str,
    ) -> AnalysisResult:
        """Analyze a tennis video and produce annotated output.

        Args:
            input_path: Path to input video file.
            output_path: Path for output annotated video.

        Returns:
            AnalysisResult with statistics and metadata.
        """
        start_time = time.time()

        if self.config.verbose:
            print(f"Loading video: {input_path}")

        reader = VideoReader(input_path)
        frames = reader.read_frames(max_frames=self.config.max_frames)
        reader.release()

        if not frames:
            raise RuntimeError("No frames read from video")

        if self.config.verbose:
            print(
                f"Loaded {len(frames)} frames ({reader.width}x{reader.height} @ {reader.fps:.1f} fps)"
            )

        # Step 1: Detect court lines
        if self.config.verbose:
            print("Detecting court lines...")
        court_keypoints = self.court_detector.detect_in_video(
            frames, sample_rate=self.config.court.sample_rate
        )
        court_kp_array = court_keypoints.as_array()

        if len(court_kp_array) >= 4:
            if self.config.verbose:
                print(f"Court detected with {len(court_kp_array)} keypoints")
            self.mini_court.set_homography(court_kp_array[:4])
        else:
            if self.config.verbose:
                print("Warning: Could not detect court reliably")

        # Step 2: Process each frame
        if self.config.verbose:
            print("Processing frames...")

        writer = VideoWriter(
            output_path,
            fps=reader.fps,
            width=reader.width,
            height=reader.height,
            codec=self.config.output_codec,
        )

        total_frames = len(frames)
        for frame_idx, frame in enumerate(frames):
            annotated = self._process_frame(
                frame, frame_idx, total_frames, reader.fps, court_keypoints
            )
            writer.write_frame(annotated)

            if self.config.verbose and (frame_idx + 1) % 50 == 0:
                progress = (frame_idx + 1) / total_frames * 100
                elapsed = time.time() - start_time
                fps_proc = (frame_idx + 1) / elapsed
                eta = (total_frames - frame_idx - 1) / fps_proc if fps_proc > 0 else 0
                print(
                    f"  Progress: {progress:.0f}% ({frame_idx + 1}/{total_frames}) "
                    f"| {fps_proc:.1f} fps | ETA: {eta:.0f}s"
                )

        writer.release()

        elapsed = time.time() - start_time
        if self.config.verbose:
            print(f"Analysis complete in {elapsed:.1f}s")
            print(f"Output saved to: {output_path}")

        # Compile results
        ball_trajectory = self.ball_tracker.get_trajectory()
        player_tracks = self.player_tracker.get_tracks()

        return AnalysisResult(
            total_frames=total_frames,
            fps=reader.fps,
            duration_seconds=total_frames / reader.fps,
            processing_time_seconds=elapsed,
            court_keypoints=court_keypoints,
            ball_trajectory=ball_trajectory,
            player_tracks=player_tracks,
            output_path=output_path,
        )

    def analyze_frame(self, frame: np.ndarray) -> np.ndarray:
        """Analyze and annotate a single frame (for live/webcam use).

        Args:
            frame: BGR image.

        Returns:
            Annotated BGR image.
        """
        court_keypoints = self.court_detector.detect(frame)
        return self._process_frame(frame, 0, 1, 30.0, court_keypoints)

    def _setup_components(self) -> None:
        """Initialize all analysis components."""
        cfg = self.config

        self.court_detector = CourtDetector(
            white_thresh=cfg.court.white_thresh,
            hough_threshold=cfg.court.hough_threshold,
            min_line_length=cfg.court.min_line_length,
            max_line_gap=cfg.court.max_line_gap,
            canny_low=cfg.court.canny_low,
            canny_high=cfg.court.canny_high,
        )

        self.player_detector = PlayerDetector(
            model_path=cfg.player.model_path,
            confidence_threshold=cfg.player.confidence_threshold,
            device=cfg.player.device,
        )

        self.ball_detector = BallDetector(
            hsv_lower=cfg.ball.hsv_lower,
            hsv_upper=cfg.ball.hsv_upper,
            min_radius=cfg.ball.min_radius,
            max_radius=cfg.ball.max_radius,
            min_circularity=cfg.ball.min_circularity,
        )

        self.ball_tracker = BallTracker(
            detector=self.ball_detector,
            max_missing_frames=cfg.tracker.ball_max_missing_frames,
            max_trajectory_length=cfg.tracker.ball_max_trajectory_length,
            velocity_smoothing=cfg.tracker.ball_velocity_smoothing,
        )

        self.player_tracker = PlayerTracker(
            detector=self.player_detector,
            iou_threshold=cfg.tracker.player_iou_threshold,
            max_missing_frames=cfg.tracker.player_max_missing_frames,
        )

        self.mini_court = MiniCourt(
            width=cfg.visualization.mini_court_width,
            height=cfg.visualization.mini_court_height,
            margin=cfg.visualization.mini_court_margin,
            position=cfg.visualization.mini_court_position,
        )

        self.overlay = Overlay()

    def _process_frame(
        self,
        frame: np.ndarray,
        frame_idx: int,
        total_frames: int,
        fps: float,
        court_keypoints: CourtKeypoints,
    ) -> np.ndarray:
        """Process a single frame through the full pipeline."""
        output = frame.copy()
        viz = self.config.visualization

        # Detect and track players
        player_near, player_far = self.player_tracker.update(frame, frame_idx)

        # Detect and track ball
        ball_detection = self.ball_detector.detect_best(frame)
        ball_position, ball_detected = self.ball_tracker.update(ball_detection, frame_idx)

        # Draw court lines
        if viz.draw_court_lines:
            output = self.court_detector.draw_court_lines(output, court_keypoints)

        # Draw player tracking
        if viz.draw_player_boxes:
            output = self.player_tracker.draw_tracks(output, trail_length=viz.player_trail_length)

        # Draw ball trajectory
        if viz.draw_ball_trail:
            output = self.ball_tracker.draw_trajectory(output, trail_length=viz.ball_trail_length)

        # Draw ball position
        if ball_position is not None:
            speed = self.ball_tracker.get_trajectory().get_speed_at(-1)
            output = self.overlay.draw_ball_info(output, ball_position, speed, not ball_detected)

        # Draw mini-court
        if viz.draw_mini_court:
            player_positions: dict[int, tuple[int, int]] = {}
            if player_near is not None:
                player_positions[1] = player_near.foot_position
            if player_far is not None:
                player_positions[2] = player_far.foot_position

            output = self.mini_court.overlay_on_frame(
                output,
                player_positions=player_positions if player_positions else None,
                ball_position=ball_position,
                alpha=viz.mini_court_alpha,
            )

        # Draw stats panel
        if viz.draw_stats:
            tracks = self.player_tracker.get_tracks()
            stats: dict[str, str] = {}

            for pid in [1, 2]:
                track = tracks[pid]
                if track.positions:
                    stats[f"P{pid} Speed"] = (
                        f"{track.speeds[-1]:.1f} px/f" if track.speeds else "N/A"
                    )
                    stats[f"P{pid} Dist"] = f"{track.total_distance:.0f} px"

            trajectory = self.ball_tracker.get_trajectory()
            if trajectory.positions:
                ball_speed = trajectory.get_speed_at(-1)
                stats["Ball Speed"] = f"{ball_speed:.1f} px/f"
                stats["Ball Visible"] = "Yes" if ball_detected else "No"

            if stats:
                # Position stats panel on the right side
                output = self.overlay.draw_stats_panel(
                    output,
                    stats,
                    position=(frame.shape[1] - 230, 20),
                )

        # Draw frame info
        if viz.draw_frame_info:
            output = self.overlay.draw_frame_info(output, frame_idx, total_frames, fps)

        # Draw title
        output = self.overlay.draw_title(
            output, "Tennis CV Analysis", f"Frame {frame_idx + 1}/{total_frames}"
        )

        return output


class AnalysisResult:
    """Results from a tennis video analysis."""

    def __init__(
        self,
        total_frames: int,
        fps: float,
        duration_seconds: float,
        processing_time_seconds: float,
        court_keypoints: CourtKeypoints,
        ball_trajectory: BallTrajectory,
        player_tracks: dict[int, object],
        output_path: str,
    ) -> None:
        self.total_frames = total_frames
        self.fps = fps
        self.duration_seconds = duration_seconds
        self.processing_time_seconds = processing_time_seconds
        self.court_keypoints = court_keypoints
        self.ball_trajectory = ball_trajectory
        self.player_tracks = player_tracks
        self.output_path = output_path

    def summary(self) -> str:
        """Generate a text summary of the analysis."""
        lines = [
            "=== Tennis CV Analysis Summary ===",
            f"Video: {self.total_frames} frames, {self.duration_seconds:.1f}s @ {self.fps:.1f} fps",
            f"Processing time: {self.processing_time_seconds:.1f}s",
            f"Processing speed: {self.total_frames / self.processing_time_seconds:.1f} fps",
            "",
            "Court Detection:",
            f"  Keypoints found: {len(self.court_keypoints.as_dict())}",
            "",
            "Ball Tracking:",
            f"  Tracked frames: {self.ball_trajectory.total_frames}",
            f"  Visible frames: {sum(self.ball_trajectory.is_visible)}",
            "",
            "Player Tracking:",
        ]

        for pid, track in self.player_tracks.items():
            lines.append(f"  Player {pid}:")
            lines.append(f"    Tracked frames: {len(track.positions)}")
            lines.append(f"    Total distance: {track.total_distance:.0f} px")
            lines.append(f"    Avg speed: {track.average_speed:.1f} px/f")
            lines.append(f"    Max speed: {track.max_speed:.1f} px/f")

        lines.append(f"\nOutput: {self.output_path}")
        return "\n".join(lines)
