"""Video I/O utilities for reading and writing video files."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np


class VideoReader:
    """Read frames from a video file."""

    def __init__(self, video_path: str | Path) -> None:
        self.video_path = Path(video_path)
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video not found: {self.video_path}")

        self._cap = cv2.VideoCapture(str(self.video_path))
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open video: {self.video_path}")

    @property
    def fps(self) -> float:
        return self._cap.get(cv2.CAP_PROP_FPS)

    @property
    def width(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    @property
    def height(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    @property
    def frame_count(self) -> int:
        return int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def read_frames(self, max_frames: Optional[int] = None) -> list[np.ndarray]:
        """Read all frames (or up to max_frames) into a list."""
        frames: list[np.ndarray] = []
        count = 0
        while True:
            if max_frames is not None and count >= max_frames:
                break
            ret, frame = self._cap.read()
            if not ret:
                break
            frames.append(frame)
            count += 1
        return frames

    def iter_frames(self) -> Iterator[np.ndarray]:
        """Iterate over frames one at a time (memory efficient)."""
        while True:
            ret, frame = self._cap.read()
            if not ret:
                break
            yield frame

    def seek(self, frame_number: int) -> None:
        """Seek to a specific frame number."""
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

    def release(self) -> None:
        self._cap.release()

    def __enter__(self) -> VideoReader:
        return self

    def __exit__(self, *args: object) -> None:
        self.release()

    def __del__(self) -> None:
        self.release()


class VideoWriter:
    """Write frames to a video file."""

    def __init__(
        self,
        output_path: str | Path,
        fps: float,
        width: int,
        height: int,
        codec: str = "mp4v",
    ) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*codec)
        self._writer = cv2.VideoWriter(str(self.output_path), fourcc, fps, (width, height))
        if not self._writer.isOpened():
            raise RuntimeError(f"Cannot create video writer: {self.output_path}")

    def write_frame(self, frame: np.ndarray) -> None:
        self._writer.write(frame)

    def write_frames(self, frames: list[np.ndarray]) -> None:
        for frame in frames:
            self._writer.write(frame)

    def release(self) -> None:
        self._writer.release()

    def __enter__(self) -> VideoWriter:
        return self

    def __exit__(self, *args: object) -> None:
        self.release()

    def __del__(self) -> None:
        self.release()
