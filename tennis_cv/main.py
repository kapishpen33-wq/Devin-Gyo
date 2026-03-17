"""Command-line entry point for tennis CV analysis."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tennis_cv.config import PipelineConfig
from tennis_cv.pipeline import TennisAnalyzer


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        prog="tennis-cv",
        description="Tennis Computer Vision - Analyze tennis matches using CV",
    )

    parser.add_argument(
        "input",
        type=str,
        help="Path to input tennis video file",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help="Path for output annotated video (default: input_analyzed.mp4)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum number of frames to process (default: all)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="YOLOv8 model path or name (default: yolov8n.pt)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.5,
        help="Player detection confidence threshold (default: 0.5)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda", "mps"],
        help="Device for inference (default: auto)",
    )
    parser.add_argument(
        "--no-mini-court",
        action="store_true",
        help="Disable mini-court overlay",
    )
    parser.add_argument(
        "--no-stats",
        action="store_true",
        help="Disable stats panel",
    )
    parser.add_argument(
        "--no-court-lines",
        action="store_true",
        help="Disable court line drawing",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress output",
    )

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Main entry point."""
    args = parse_args(argv)

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input video not found: {input_path}", file=sys.stderr)
        return 1

    # Determine output path
    if args.output:
        output_path = args.output
    else:
        output_path = str(input_path.stem) + "_analyzed.mp4"

    # Build config
    config = PipelineConfig()
    config.player.model_path = args.model
    config.player.confidence_threshold = args.confidence
    config.player.device = args.device
    config.max_frames = args.max_frames
    config.verbose = not args.quiet

    if args.no_mini_court:
        config.visualization.draw_mini_court = False
    if args.no_stats:
        config.visualization.draw_stats = False
    if args.no_court_lines:
        config.visualization.draw_court_lines = False

    # Run analysis
    try:
        analyzer = TennisAnalyzer(config)
        result = analyzer.analyze_video(input_path, output_path)
        if not args.quiet:
            print()
            print(result.summary())
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
