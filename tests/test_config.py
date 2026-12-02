"""Tests for application configuration and upload validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from yolo_field_ops.config import (
    AppConfig,
    UploadValidationError,
    detect_media_kind,
    validate_image_upload,
    validate_video_upload,
)

JPEG_HEADER = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01"
PNG_HEADER = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
MP4_HEADER = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00"


def test_default_limits_and_thresholds() -> None:
    cfg = AppConfig()
    assert cfg.max_image_bytes == 10 * 1024 * 1024
    assert cfg.max_video_bytes == 50 * 1024 * 1024
    assert cfg.max_video_duration_seconds == 30.0
    assert (cfg.max_processing_width, cfg.max_processing_height) == (1920, 1080)
    assert cfg.max_sampled_frames == 90
    assert cfg.confidence_threshold == pytest.approx(0.25)
    assert cfg.iou_threshold == pytest.approx(0.45)
    assert cfg.model_path is None


def test_from_env_reads_model_and_thresholds(
    clean_env: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model_file = tmp_path / "defect.pt"
    model_file.write_bytes(b"placeholder")
    clean_env.setenv("YOLO_FIELD_MODEL", str(model_file))
    clean_env.setenv("YOLO_FIELD_CONF", "0.35")
    clean_env.setenv("YOLO_FIELD_IOU", "0.55")

    cfg = AppConfig.from_env()
    assert cfg.model_path == str(model_file)
    assert cfg.confidence_threshold == pytest.approx(0.35)
    assert cfg.iou_threshold == pytest.approx(0.55)
    assert cfg.model_status == "configured"


def test_from_env_override_takes_precedence(clean_env: pytest.MonkeyPatch) -> None:
    clean_env.setenv("YOLO_FIELD_MODEL", "env_model.pt")
    cfg = AppConfig.from_env(
        model_override="cli_model.pt",
        conf_override=0.4,
        iou_override=0.6,
    )
    assert cfg.model_path == "cli_model.pt"
    assert cfg.confidence_threshold == pytest.approx(0.4)
    assert cfg.iou_threshold == pytest.approx(0.6)
    assert cfg.model_status == "missing_file"


@pytest.mark.parametrize("bad_value", ["0", "-0.1", "1.5", "not-a-number"])
def test_invalid_threshold_raises(clean_env: pytest.MonkeyPatch, bad_value: str) -> None:
    clean_env.setenv("YOLO_FIELD_CONF", bad_value)
    with pytest.raises(ValueError):
        AppConfig.from_env()


def test_validate_image_upload_accepts_valid_jpeg_and_png() -> None:
    validate_image_upload("crack.jpg", 1024, "image/jpeg", header_bytes=JPEG_HEADER)
    validate_image_upload("RUST.PNG", 10 * 1024 * 1024, "image/png", header_bytes=PNG_HEADER)


def test_validate_image_upload_rejects_oversized_and_unsupported() -> None:
    with pytest.raises(UploadValidationError) as exc_size:
        validate_image_upload("big.jpg", 10 * 1024 * 1024 + 1, "image/jpeg")
    assert exc_size.value.code == "image_too_large"

    with pytest.raises(UploadValidationError) as exc_ext:
        validate_image_upload("scan.webp", 2048, "image/webp")
    assert exc_ext.value.code == "unsupported_image_type"

    with pytest.raises(UploadValidationError) as exc_mime:
        validate_image_upload("scan.jpg", 2048, "application/pdf")
    assert exc_mime.value.code == "unsupported_image_type"

    with pytest.raises(UploadValidationError) as exc_sig:
        validate_image_upload("fake.jpg", 2048, "image/jpeg", header_bytes=b"NOT_A_JPEG_HEADER")
    assert exc_sig.value.code == "invalid_file_signature"

    with pytest.raises(UploadValidationError) as exc_empty:
        validate_image_upload("empty.png", 0, "image/png")
    assert exc_empty.value.code == "empty_file"


def test_validate_video_upload_accepts_valid_mp4() -> None:
    validate_video_upload("clip.mp4", 50 * 1024 * 1024, "video/mp4", header_bytes=MP4_HEADER)


def test_validate_video_upload_rejects_oversized_and_unsupported() -> None:
    with pytest.raises(UploadValidationError) as exc_size:
        validate_video_upload("big.mp4", 50 * 1024 * 1024 + 1, "video/mp4")
    assert exc_size.value.code == "video_too_large"

    with pytest.raises(UploadValidationError) as exc_ext:
        validate_video_upload("clip.avi", 1024, "video/x-msvideo")
    assert exc_ext.value.code == "unsupported_video_type"

    with pytest.raises(UploadValidationError) as exc_sig:
        validate_video_upload("fake.mp4", 1024, "video/mp4", header_bytes=b"0123456789abcdef")
    assert exc_sig.value.code == "invalid_file_signature"


def test_detect_media_kind() -> None:
    assert detect_media_kind("a.jpeg", "image/jpeg") == "image"
    assert detect_media_kind("b.png", "image/png") == "image"
    assert detect_media_kind("c.mp4", "video/mp4") == "video"

    with pytest.raises(UploadValidationError) as exc:
        detect_media_kind("notes.txt", "text/plain")
    assert exc.value.code == "unsupported_media_type"
