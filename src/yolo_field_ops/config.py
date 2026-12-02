"""Centralized application configuration and upload validation."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

MediaKind = Literal["image", "video"]
ModelStatus = Literal["configured", "not_configured", "missing_file"]

DEFAULT_MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB
DEFAULT_MAX_VIDEO_BYTES = 50 * 1024 * 1024  # 50 MB
DEFAULT_MAX_VIDEO_DURATION_SECONDS = 30.0
DEFAULT_MAX_PROCESSING_WIDTH = 1920
DEFAULT_MAX_PROCESSING_HEIGHT = 1080
DEFAULT_MAX_SAMPLED_FRAMES = 90
DEFAULT_CONFIDENCE_THRESHOLD = 0.25
DEFAULT_IOU_THRESHOLD = 0.45

ALLOWED_IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png")
ALLOWED_IMAGE_MIMES: tuple[str, ...] = ("image/jpeg", "image/jpg", "image/png")
ALLOWED_VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4",)
ALLOWED_VIDEO_MIMES: tuple[str, ...] = ("video/mp4",)

_MULTIPART_OVERHEAD_BYTES = 2 * 1024 * 1024  # 2 MB for form fields & boundaries


class UploadValidationError(ValueError):
    """Raised when an uploaded file violates format, size, or signature rules."""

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


def parse_threshold(raw_value: str | float | None, default: float, name: str) -> float:
    """Parse and validate a confidence or IOU threshold in the interval (0, 1]."""
    if raw_value is None or (isinstance(raw_value, str) and not raw_value.strip()):
        return default
    try:
        parsed = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number in (0, 1], got {raw_value!r}") from exc
    if not (0.0 < parsed <= 1.0):
        raise ValueError(f"{name} must be in (0, 1], got {parsed}")
    return parsed


@dataclass(frozen=True)
class AppConfig:
    """Immutable runtime limits and model settings for the inspection demo."""

    model_path: str | None = None
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD
    iou_threshold: float = DEFAULT_IOU_THRESHOLD
    max_image_bytes: int = DEFAULT_MAX_IMAGE_BYTES
    max_video_bytes: int = DEFAULT_MAX_VIDEO_BYTES
    max_video_duration_seconds: float = DEFAULT_MAX_VIDEO_DURATION_SECONDS
    max_processing_width: int = DEFAULT_MAX_PROCESSING_WIDTH
    max_processing_height: int = DEFAULT_MAX_PROCESSING_HEIGHT
    max_sampled_frames: int = DEFAULT_MAX_SAMPLED_FRAMES
    allowed_image_extensions: tuple[str, ...] = ALLOWED_IMAGE_EXTENSIONS
    allowed_image_mimes: tuple[str, ...] = ALLOWED_IMAGE_MIMES
    allowed_video_extensions: tuple[str, ...] = ALLOWED_VIDEO_EXTENSIONS
    allowed_video_mimes: tuple[str, ...] = ALLOWED_VIDEO_MIMES
    gallery_manifest_path: str | None = None

    def __post_init__(self) -> None:
        parse_threshold(self.confidence_threshold, DEFAULT_CONFIDENCE_THRESHOLD, "confidence")
        parse_threshold(self.iou_threshold, DEFAULT_IOU_THRESHOLD, "iou")

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        model_override: str | None = None,
        conf_override: float | None = None,
        iou_override: float | None = None,
        gallery_manifest_override: str | None = None,
    ) -> AppConfig:
        """Build an AppConfig from environment variables with optional CLI overrides."""
        env = os.environ if environ is None else environ

        raw_model = model_override if model_override is not None else env.get("YOLO_FIELD_MODEL")
        model_path = raw_model.strip() if isinstance(raw_model, str) and raw_model.strip() else None

        conf_source = conf_override if conf_override is not None else env.get("YOLO_FIELD_CONF")
        iou_source = iou_override if iou_override is not None else env.get("YOLO_FIELD_IOU")

        conf = parse_threshold(conf_source, DEFAULT_CONFIDENCE_THRESHOLD, "YOLO_FIELD_CONF")
        iou = parse_threshold(iou_source, DEFAULT_IOU_THRESHOLD, "YOLO_FIELD_IOU")

        raw_manifest = (
            gallery_manifest_override
            if gallery_manifest_override is not None
            else env.get("YOLO_FIELD_GALLERY_MANIFEST")
        )
        manifest_path = (
            raw_manifest.strip()
            if isinstance(raw_manifest, str) and raw_manifest.strip()
            else None
        )

        return cls(
            model_path=model_path,
            confidence_threshold=conf,
            iou_threshold=iou,
            gallery_manifest_path=manifest_path,
        )

    @property
    def max_image_mb(self) -> int:
        return self.max_image_bytes // (1024 * 1024)

    @property
    def max_video_mb(self) -> int:
        return self.max_video_bytes // (1024 * 1024)

    @property
    def max_request_bytes(self) -> int:
        return max(self.max_image_bytes, self.max_video_bytes) + _MULTIPART_OVERHEAD_BYTES

    @property
    def model_status(self) -> ModelStatus:
        if not self.model_path:
            return "not_configured"
        if Path(self.model_path).is_file():
            return "configured"
        return "missing_file"


def _normalize_extension(filename: str) -> str:
    return Path(filename).suffix.lower()


def _normalize_mime(mime_type: str | None) -> str:
    if not mime_type:
        return ""
    return mime_type.split(";", 1)[0].strip().lower()


def is_jpeg_signature(header_bytes: bytes) -> bool:
    """Return True if header bytes begin with the JPEG SOI+marker prefix."""
    return len(header_bytes) >= 3 and header_bytes[:3] == b"\xff\xd8\xff"


def is_png_signature(header_bytes: bytes) -> bool:
    """Return True if header bytes begin with the standard 8-byte PNG signature."""
    return len(header_bytes) >= 8 and header_bytes[:8] == b"\x89PNG\r\n\x1a\n"


def is_mp4_signature(header_bytes: bytes) -> bool:
    """Return True if header bytes contain an ISO Base Media File 'ftyp' box."""
    return len(header_bytes) >= 12 and header_bytes[4:8] == b"ftyp"


def detect_media_kind(
    filename: str,
    mime_type: str | None = None,
    *,
    config: AppConfig | None = None,
) -> MediaKind:
    """Determine whether an upload is an allowed image or video before decoding."""
    cfg = config or AppConfig()
    if not filename or not filename.strip():
        raise UploadValidationError("empty_filename", "Filename must not be empty.")

    ext = _normalize_extension(filename)
    mime = _normalize_mime(mime_type)

    if ext in cfg.allowed_image_extensions:
        if mime and mime != "application/octet-stream" and mime not in cfg.allowed_image_mimes:
            raise UploadValidationError(
                "unsupported_image_type",
                f"Unsupported image MIME type: {mime}",
                details={"mime_type": mime, "extension": ext},
            )
        return "image"

    if ext in cfg.allowed_video_extensions:
        if mime and mime != "application/octet-stream" and mime not in cfg.allowed_video_mimes:
            raise UploadValidationError(
                "unsupported_video_type",
                f"Unsupported video MIME type: {mime}",
                details={"mime_type": mime, "extension": ext},
            )
        return "video"

    raise UploadValidationError(
        "unsupported_media_type",
        f"Unsupported file format: {ext or mime or 'unknown'}",
        details={"mime_type": mime, "extension": ext},
    )


def validate_image_upload(
    filename: str,
    size: int,
    mime_type: str | None,
    *,
    header_bytes: bytes | None = None,
    config: AppConfig | None = None,
) -> None:
    """Validate an uploaded image against extension, MIME, size, and signature limits."""
    cfg = config or AppConfig()
    if not filename or not filename.strip():
        raise UploadValidationError("empty_filename", "Filename must not be empty.")

    ext = _normalize_extension(filename)
    mime = _normalize_mime(mime_type)

    if ext not in cfg.allowed_image_extensions:
        raise UploadValidationError(
            "unsupported_image_type",
            f"Unsupported image extension: {ext or 'none'}. Allowed: JPEG, PNG.",
            details={"extension": ext, "mime_type": mime},
        )

    if mime and mime != "application/octet-stream" and mime not in cfg.allowed_image_mimes:
        raise UploadValidationError(
            "unsupported_image_type",
            f"Unsupported image MIME type: {mime}. Allowed: image/jpeg, image/png.",
            details={"extension": ext, "mime_type": mime},
        )

    if size <= 0:
        raise UploadValidationError("empty_file", "Uploaded file is empty.")

    if size > cfg.max_image_bytes:
        raise UploadValidationError(
            "image_too_large",
            f"Image exceeds the {cfg.max_image_mb} MB limit.",
            details={"size_bytes": size, "max_bytes": cfg.max_image_bytes},
        )

    if header_bytes is not None:
        valid_jpeg = ext in (".jpg", ".jpeg") and is_jpeg_signature(header_bytes)
        valid_png = ext == ".png" and is_png_signature(header_bytes)
        if not (valid_jpeg or valid_png):
            raise UploadValidationError(
                "invalid_file_signature",
                "File contents do not match a valid JPEG or PNG signature.",
                details={"extension": ext},
            )


def validate_video_upload(
    filename: str,
    size: int,
    mime_type: str | None,
    *,
    header_bytes: bytes | None = None,
    config: AppConfig | None = None,
) -> None:
    """Validate an uploaded video against extension, MIME, size, and signature limits."""
    cfg = config or AppConfig()
    if not filename or not filename.strip():
        raise UploadValidationError("empty_filename", "Filename must not be empty.")

    ext = _normalize_extension(filename)
    mime = _normalize_mime(mime_type)

    if ext not in cfg.allowed_video_extensions:
        raise UploadValidationError(
            "unsupported_video_type",
            f"Unsupported video extension: {ext or 'none'}. Allowed: MP4.",
            details={"extension": ext, "mime_type": mime},
        )

    if mime and mime != "application/octet-stream" and mime not in cfg.allowed_video_mimes:
        raise UploadValidationError(
            "unsupported_video_type",
            f"Unsupported video MIME type: {mime}. Allowed: video/mp4.",
            details={"extension": ext, "mime_type": mime},
        )

    if size <= 0:
        raise UploadValidationError("empty_file", "Uploaded file is empty.")

    if size > cfg.max_video_bytes:
        raise UploadValidationError(
            "video_too_large",
            f"Video exceeds the {cfg.max_video_mb} MB limit.",
            details={"size_bytes": size, "max_bytes": cfg.max_video_bytes},
        )

    if header_bytes is not None and not is_mp4_signature(header_bytes):
        raise UploadValidationError(
            "invalid_file_signature",
            "File contents do not match a valid MP4 signature.",
            details={"extension": ext},
        )
