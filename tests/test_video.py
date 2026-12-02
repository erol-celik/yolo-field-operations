"""Tests for bounded OpenCV video sampling and inference."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from yolo_field_ops.config import AppConfig
from yolo_field_ops.predictor import Detection
from yolo_field_ops.video import VideoProcessingError, analyze_video


def _create_synthetic_mp4(
    path: Path,
    *,
    width: int = 320,
    height: int = 240,
    fps: float = 10.0,
    frame_count: int = 20,
) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened(), "Failed to open cv2.VideoWriter for synthetic test MP4"
    try:
        for idx in range(frame_count):
            frame = np.full((height, width, 3), (idx * 7) % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    assert path.exists() and path.stat().st_size > 0
    return path


class _RecordingPredictor:
    status = "configured"
    model_label = "stub.pt"

    def __init__(self, *, detect_every: int = 0) -> None:
        self.seen_shapes: list[tuple[int, int, int]] = []
        self._detect_every = detect_every

    def predict(
        self,
        image: np.ndarray,
        *,
        conf: float | None = None,
        iou: float | None = None,
    ) -> list[Detection]:
        self.seen_shapes.append(image.shape)
        call_idx = len(self.seen_shapes)
        if self._detect_every > 0 and call_idx % self._detect_every == 0:
            return [
                Detection(
                    class_id=0,
                    class_name="crack",
                    confidence=0.82,
                    x1=10.0,
                    y1=10.0,
                    x2=80.0,
                    y2=60.0,
                )
            ]
        return []


def test_video_longer_than_30_seconds_is_rejected(tmp_path: Path) -> None:
    video_path = _create_synthetic_mp4(
        tmp_path / "too_long.mp4",
        width=160,
        height=120,
        fps=5.0,
        frame_count=155,  # 31.0 seconds
    )
    predictor = _RecordingPredictor()

    with pytest.raises(VideoProcessingError) as exc:
        analyze_video(video_path, predictor)
    assert exc.value.code == "duration_exceeded"
    assert predictor.seen_shapes == []


def test_video_sampling_never_exceeds_90_frames_and_timestamps_are_monotonic(
    tmp_path: Path,
) -> None:
    video_path = _create_synthetic_mp4(
        tmp_path / "dense.mp4",
        width=160,
        height=120,
        fps=10.0,
        frame_count=200,  # 20 seconds, 200 frames -> must sample <= 90
    )
    predictor = _RecordingPredictor(detect_every=10)

    result = analyze_video(video_path, predictor)

    assert 1 <= len(result.sampled_frames) <= 90
    assert len(predictor.seen_shapes) == len(result.sampled_frames)

    timestamps = [frame.timestamp_ms for frame in result.sampled_frames]
    assert all(ts >= 0 for ts in timestamps)
    assert timestamps == sorted(timestamps)
    assert len(set(timestamps)) == len(timestamps)

    rep_indices = [frame.frame_index for frame in result.representative_frames]
    assert len(rep_indices) == len(set(rep_indices))
    assert all(frame.annotated_data_uri for frame in result.representative_frames)
    assert result.total_detections > 0
    assert result.class_counts == {"crack": result.total_detections}


def test_corrupt_video_raises_video_processing_error(tmp_path: Path) -> None:
    corrupt_path = tmp_path / "corrupt.mp4"
    corrupt_path.write_bytes(b"\x00\x00\x00\x18ftypmp42THIS_IS_CORRUPT_DATA")
    predictor = _RecordingPredictor()

    with pytest.raises(VideoProcessingError) as exc:
        analyze_video(corrupt_path, predictor)
    assert exc.value.code in {"cannot_open", "corrupt_or_empty"}


def test_oversized_resolution_is_scaled_down_before_inference(tmp_path: Path) -> None:
    video_path = _create_synthetic_mp4(
        tmp_path / "high_res.mp4",
        width=2560,
        height=1440,
        fps=5.0,
        frame_count=5,
    )
    predictor = _RecordingPredictor()
    cfg = AppConfig()

    result = analyze_video(video_path, predictor, config=cfg)

    assert result.was_resized is True
    assert result.original_width == 2560
    assert result.original_height == 1440
    assert result.processed_width <= 1920
    assert result.processed_height <= 1080
    assert len(predictor.seen_shapes) == len(result.sampled_frames)
    for height, width, _channels in predictor.seen_shapes:
        assert width <= 1920
        assert height <= 1080
