"""Bounded OpenCV video decoding, frame sampling, and detection aggregation."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from yolo_field_ops.config import AppConfig
from yolo_field_ops.imaging import draw_detections, encode_image_data_uri, resize_to_bounds
from yolo_field_ops.predictor import Detection, Predictor

_DURATION_TOLERANCE_SECONDS = 0.25
_MAX_FALLBACK_FPS = 240.0
_DEFAULT_FALLBACK_FPS = 30.0
_HARD_FRAME_READ_CEILING = 7500
_MAX_TIMESTAMP_JUMP_MS = 60_000.0


class VideoProcessingError(RuntimeError):
    """Raised when an uploaded video is corrupt, unreadable, or exceeds bounds."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = details or {}


@dataclass(frozen=True)
class VideoFrameResult:
    """Detection summary for a single sampled video frame."""

    frame_index: int
    timestamp_ms: int
    timestamp_seconds: float
    detections: tuple[Detection, ...]
    annotated_data_uri: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_index": self.frame_index,
            "timestamp_ms": self.timestamp_ms,
            "timestamp_seconds": self.timestamp_seconds,
            "detection_count": len(self.detections),
            "detections": [det.to_dict() for det in self.detections],
            "annotated_data_uri": self.annotated_data_uri,
        }


@dataclass(frozen=True)
class VideoAnalysisResult:
    """Aggregated bounded analysis result for an uploaded short video."""

    duration_seconds: float
    fps: float
    original_width: int
    original_height: int
    processed_width: int
    processed_height: int
    was_resized: bool
    total_frames_read: int
    sampled_frames: tuple[VideoFrameResult, ...]
    representative_frames: tuple[VideoFrameResult, ...]
    class_counts: dict[str, int]
    total_detections: int


def _safe_fps(raw_fps: float) -> float:
    if not math.isfinite(raw_fps) or raw_fps <= 0.0 or raw_fps > _MAX_FALLBACK_FPS:
        return _DEFAULT_FALLBACK_FPS
    return float(raw_fps)


def _compute_timestamp_ms(
    frame_index: int,
    fps: float,
    raw_pos_ms: float,
    last_ts_ms: int,
) -> int:
    calc_ms = int(round((frame_index / fps) * 1000.0))
    if (
        frame_index > 0
        and math.isfinite(raw_pos_ms)
        and raw_pos_ms > 0.0
        # Compared with the previous frame, not the header FPS, which can be wrong.
        and raw_pos_ms <= max(last_ts_ms, 0) + _MAX_TIMESTAMP_JUMP_MS
    ):
        candidate = int(round(raw_pos_ms))
    else:
        candidate = calc_ms

    if last_ts_ms >= 0 and candidate <= last_ts_ms:
        return max(calc_ms, last_ts_ms + 1)
    return max(0, candidate)


def _score_frame(detections: tuple[Detection, ...]) -> tuple[int, float]:
    if not detections:
        return (0, 0.0)
    return (len(detections), max(det.confidence for det in detections))


def _update_candidate_pool(
    pool: dict[int, tuple[tuple[int, float], np.ndarray, VideoFrameResult]],
    frame_result: VideoFrameResult,
    processed_frame: np.ndarray,
    max_candidates: int,
) -> None:
    score = _score_frame(frame_result.detections)
    if len(pool) < max_candidates:
        pool[frame_result.frame_index] = (score, processed_frame, frame_result)
        return

    worst_idx = min(pool, key=lambda idx: (pool[idx][0], -idx))
    if score > pool[worst_idx][0]:
        del pool[worst_idx]
        pool[frame_result.frame_index] = (score, processed_frame, frame_result)


def analyze_video(
    video_path: str | Path,
    predictor: Predictor,
    *,
    config: AppConfig | None = None,
    conf: float | None = None,
    iou: float | None = None,
    stride: int | None = None,
    max_representative_frames: int = 6,
) -> VideoAnalysisResult:
    """Decode and sample a bounded MP4 video, returning timestamped detections."""
    cfg = config or AppConfig()
    path = Path(video_path)
    if not path.is_file():
        raise VideoProcessingError("cannot_open", f"Video file does not exist: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise VideoProcessingError("cannot_open", "Unable to open uploaded video file.")

    try:
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        raw_frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = _safe_fps(raw_fps)

        has_valid_header_count = (
            math.isfinite(raw_frame_count)
            and raw_frame_count > 0.0
            and math.isfinite(raw_fps)
            and 0.0 < raw_fps <= _MAX_FALLBACK_FPS
        )

        if has_valid_header_count:
            estimated_duration = raw_frame_count / fps
            if estimated_duration > cfg.max_video_duration_seconds + _DURATION_TOLERANCE_SECONDS:
                raise VideoProcessingError(
                    "duration_exceeded",
                    (
                        f"Video duration ({estimated_duration:.1f}s) exceeds the "
                        f"{cfg.max_video_duration_seconds:.0f}s limit."
                    ),
                    details={
                        "duration_seconds": round(estimated_duration, 2),
                        "max_duration_seconds": cfg.max_video_duration_seconds,
                    },
                )

        if stride is not None and stride >= 1:
            computed_stride = int(stride)
        elif has_valid_header_count:
            computed_stride = max(1, math.ceil(raw_frame_count / cfg.max_sampled_frames))
        else:
            estimated_frames = cfg.max_video_duration_seconds * fps
            computed_stride = max(1, math.ceil(estimated_frames / cfg.max_sampled_frames))

        max_duration_ms = int(
            round((cfg.max_video_duration_seconds + _DURATION_TOLERANCE_SECONDS) * 1000.0)
        )
        hard_read_limit = min(
            _HARD_FRAME_READ_CEILING,
            max(120, int(math.ceil(fps * (cfg.max_video_duration_seconds + 2.0))) + 30),
        )

        sampled_frames: list[VideoFrameResult] = []
        detection_candidates: dict[int, tuple[tuple[int, float], np.ndarray, VideoFrameResult]] = {}
        fallback_frame: tuple[np.ndarray, VideoFrameResult] | None = None
        class_counter: Counter[str] = Counter()

        original_width = 0
        original_height = 0
        processed_width = 0
        processed_height = 0
        was_resized_any = False

        frame_index = 0
        last_ts_ms = -1

        while frame_index < hard_read_limit:
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                break

            if original_width == 0:
                original_height, original_width = frame.shape[:2]

            raw_pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
            ts_ms = _compute_timestamp_ms(frame_index, fps, raw_pos_ms, last_ts_ms)
            last_ts_ms = ts_ms

            if ts_ms > max_duration_ms:
                raise VideoProcessingError(
                    "duration_exceeded",
                    f"Video duration exceeds the {cfg.max_video_duration_seconds:.0f}s limit.",
                    details={
                        "duration_seconds": round(ts_ms / 1000.0, 2),
                        "max_duration_seconds": cfg.max_video_duration_seconds,
                    },
                )

            if (
                frame_index % computed_stride == 0
                and len(sampled_frames) < cfg.max_sampled_frames
            ):
                processed_frame, resized = resize_to_bounds(
                    frame,
                    max_width=cfg.max_processing_width,
                    max_height=cfg.max_processing_height,
                )
                was_resized_any = was_resized_any or resized
                processed_height, processed_width = processed_frame.shape[:2]

                detections = tuple(predictor.predict(processed_frame, conf=conf, iou=iou))
                for det in detections:
                    class_counter[det.class_name] += 1

                frame_result = VideoFrameResult(
                    frame_index=frame_index,
                    timestamp_ms=ts_ms,
                    timestamp_seconds=round(ts_ms / 1000.0, 3),
                    detections=detections,
                )
                sampled_frames.append(frame_result)

                if fallback_frame is None:
                    fallback_frame = (processed_frame, frame_result)

                if detections and max_representative_frames > 0:
                    _update_candidate_pool(
                        detection_candidates,
                        frame_result,
                        processed_frame,
                        max_representative_frames,
                    )

            frame_index += 1

        if frame_index == 0 or not sampled_frames:
            raise VideoProcessingError(
                "corrupt_or_empty",
                "Uploaded video contains no decodable frames.",
            )

        if frame_index >= hard_read_limit and (frame_index / fps) > (
            cfg.max_video_duration_seconds + _DURATION_TOLERANCE_SECONDS
        ):
            raise VideoProcessingError(
                "duration_exceeded",
                f"Video exceeds the {cfg.max_video_duration_seconds:.0f}s processing limit.",
                details={"max_duration_seconds": cfg.max_video_duration_seconds},
            )

        duration_seconds = round(
            max(last_ts_ms / 1000.0, frame_index / fps),
            2,
        )

        representative_list: list[VideoFrameResult] = []
        if detection_candidates:
            for idx in sorted(detection_candidates):
                _score, img, fr = detection_candidates[idx]
                annotated = draw_detections(img, fr.detections)
                data_uri = encode_image_data_uri(annotated, max_preview_width=960)
                representative_list.append(
                    VideoFrameResult(
                        frame_index=fr.frame_index,
                        timestamp_ms=fr.timestamp_ms,
                        timestamp_seconds=fr.timestamp_seconds,
                        detections=fr.detections,
                        annotated_data_uri=data_uri,
                    )
                )
        elif fallback_frame is not None and max_representative_frames > 0:
            img, fr = fallback_frame
            data_uri = encode_image_data_uri(img, max_preview_width=960)
            representative_list.append(
                VideoFrameResult(
                    frame_index=fr.frame_index,
                    timestamp_ms=fr.timestamp_ms,
                    timestamp_seconds=fr.timestamp_seconds,
                    detections=fr.detections,
                    annotated_data_uri=data_uri,
                )
            )

        return VideoAnalysisResult(
            duration_seconds=duration_seconds,
            fps=round(fps, 2),
            original_width=original_width,
            original_height=original_height,
            processed_width=processed_width,
            processed_height=processed_height,
            was_resized=was_resized_any,
            total_frames_read=frame_index,
            sampled_frames=tuple(sampled_frames),
            representative_frames=tuple(representative_list),
            class_counts=dict(sorted(class_counter.items())),
            total_detections=sum(class_counter.values()),
        )
    finally:
        cap.release()
