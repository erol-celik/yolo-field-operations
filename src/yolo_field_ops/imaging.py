"""Image decoding, bounded resizing, annotation rendering, and preview encoding."""

from __future__ import annotations

import base64
from collections.abc import Sequence

import cv2
import numpy as np

from yolo_field_ops.config import (
    DEFAULT_MAX_PROCESSING_HEIGHT,
    DEFAULT_MAX_PROCESSING_WIDTH,
    is_png_signature,
)
from yolo_field_ops.predictor import Detection

# High-contrast BGR palette for bounding boxes
_BOX_PALETTE: tuple[tuple[int, int, int], ...] = (
    (46, 125, 255),  # Amber/Orange
    (66, 86, 244),   # Coral Red
    (240, 176, 38),  # Cyan/Blue
    (96, 196, 52),   # Emerald Green
    (186, 85, 211),  # Orchid Purple
    (52, 211, 235),  # Gold
)


_MAX_IMAGE_PIXELS = 50_000_000


class ImageDecodeError(ValueError):
    """Raised when uploaded bytes cannot be decoded into a valid image."""


def _png_pixel_count(data: bytes) -> int:
    """Read width * height from a PNG header; 0 for other formats."""
    if not is_png_signature(data) or len(data) < 24:
        return 0
    return int.from_bytes(data[16:20], "big") * int.from_bytes(data[20:24], "big")


def decode_image_bytes(data: bytes) -> np.ndarray:
    """Decode JPEG or PNG bytes into a 3-channel BGR OpenCV array."""
    if not data:
        raise ImageDecodeError("Image payload is empty.")
    # A small PNG can unpack to gigabytes, so its size is checked before decoding.
    if _png_pixel_count(data) > _MAX_IMAGE_PIXELS:
        raise ImageDecodeError("Image dimensions are too large.")
    buffer = np.frombuffer(data, dtype=np.uint8)
    try:
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    except cv2.error as exc:
        # OpenCV raises instead of returning None, e.g. when the header declares too many pixels.
        raise ImageDecodeError("Unable to decode uploaded image bytes.") from exc
    if image is None or image.size == 0 or image.ndim != 3:
        raise ImageDecodeError("Unable to decode uploaded image bytes.")
    return image


def resize_to_bounds(
    image: np.ndarray,
    *,
    max_width: int = DEFAULT_MAX_PROCESSING_WIDTH,
    max_height: int = DEFAULT_MAX_PROCESSING_HEIGHT,
) -> tuple[np.ndarray, bool]:
    """Scale image down proportionally so width <= max_width and height <= max_height."""
    height, width = image.shape[:2]
    if width <= max_width and height <= max_height:
        return image, False

    scale = min(max_width / width, max_height / height)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
    return resized, True


def _color_for_class(class_id: int) -> tuple[int, int, int]:
    return _BOX_PALETTE[abs(class_id) % len(_BOX_PALETTE)]


def draw_detections(image: np.ndarray, detections: Sequence[Detection]) -> np.ndarray:
    """Render bounding boxes and readable class/confidence labels on a copy of the image."""
    canvas = image.copy()
    height, width = canvas.shape[:2]
    thickness = max(2, int(round(min(height, width) / 360)))
    font_scale = max(0.5, min(1.0, min(height, width) / 900.0))
    font = cv2.FONT_HERSHEY_SIMPLEX

    for det in detections:
        color = _color_for_class(det.class_id)
        x1 = max(0, min(width - 1, int(round(det.x1))))
        y1 = max(0, min(height - 1, int(round(det.y1))))
        x2 = max(0, min(width - 1, int(round(det.x2))))
        y2 = max(0, min(height - 1, int(round(det.y2))))

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        label = f"{det.class_name} {det.confidence * 100:.1f}%"
        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, max(1, thickness - 1))
        pad = 4
        box_top = max(0, y1 - text_h - baseline - 2 * pad)
        box_bottom = min(height - 1, box_top + text_h + baseline + 2 * pad)
        box_right = min(width - 1, x1 + text_w + 2 * pad)

        cv2.rectangle(canvas, (x1, box_top), (box_right, box_bottom), color, cv2.FILLED)
        text_origin = (x1 + pad, max(text_h + pad, box_bottom - baseline - pad))
        cv2.putText(
            canvas,
            label,
            text_origin,
            font,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    return canvas


def encode_image_data_uri(
    image: np.ndarray,
    *,
    max_preview_width: int = 1280,
    max_preview_height: int = 960,
    jpeg_quality: int = 85,
) -> str:
    """Encode an OpenCV BGR image into an inline JPEG data URI without touching disk."""
    preview, _ = resize_to_bounds(
        image,
        max_width=max_preview_width,
        max_height=max_preview_height,
    )
    ok, encoded = cv2.imencode(
        ".jpg",
        preview,
        [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
    )
    if not ok:
        raise ImageDecodeError("Failed to encode image preview.")
    payload = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{payload}"
