"""Tests for Flask routes, bilingual UI, uploads, and result states."""

from __future__ import annotations

import io
import struct
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from yolo_field_ops.app import create_app
from yolo_field_ops.config import AppConfig
from yolo_field_ops.i18n import TRANSLATIONS
from yolo_field_ops.predictor import Detection, PredictorUnavailable


def _make_jpeg_bytes(width: int = 120, height: int = 90) -> bytes:
    img = np.full((height, width, 3), 180, dtype=np.uint8)
    ok, encoded = cv2.imencode(".jpg", img)
    assert ok
    return encoded.tobytes()


def _make_mp4_bytes(tmp_path: Path, frame_count: int = 12, fps: float = 6.0) -> bytes:
    video_file = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(
        str(video_file),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (160, 120),
    )
    assert writer.isOpened()
    try:
        for i in range(frame_count):
            frame = np.full((120, 160, 3), (i * 15) % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return video_file.read_bytes()


class _StubPredictor:
    def __init__(self, detections: list[Detection] | None = None) -> None:
        self._detections = detections or []
        self.status = "configured"
        self.model_label = "stub_yolov8.pt"

    def predict(
        self,
        image: np.ndarray,
        *,
        conf: float | None = None,
        iou: float | None = None,
    ) -> list[Detection]:
        return list(self._detections)


class _UnavailablePredictor:
    status = "not_configured"
    model_label = None

    def predict(
        self,
        image: np.ndarray,
        *,
        conf: float | None = None,
        iou: float | None = None,
    ) -> list[Detection]:
        raise PredictorUnavailable("not_configured", "Model not configured.")


def test_translation_catalog_keys_match_between_tr_and_en() -> None:
    assert set(TRANSLATIONS["tr"].keys()) == set(TRANSLATIONS["en"].keys())
    assert len(TRANSLATIONS["tr"]) > 20


def test_index_renders_upload_controls_in_turkish_and_english() -> None:
    app = create_app(AppConfig(), predictor=_UnavailablePredictor())
    client = app.test_client()

    res_tr = client.get("/")
    assert res_tr.status_code == 200
    body_tr = res_tr.get_data(as_text=True)
    assert 'type="file"' in body_tr
    assert 'action="/analyze"' in body_tr
    assert "Model yapılandırılmadı" in body_tr
    assert "Henüz onaylı örnek yapılandırılmadı" in body_tr

    res_en = client.get("/?lang=en")
    assert res_en.status_code == 200
    body_en = res_en.get_data(as_text=True)
    assert "Model not configured" in body_en
    assert "No samples configured yet" in body_en


def test_health_endpoint_reports_model_status_and_limits() -> None:
    app = create_app(AppConfig(), predictor=_StubPredictor())
    client = app.test_client()

    res = client.get("/health")
    assert res.status_code == 200
    payload = res.get_json()
    assert payload["status"] == "ok"
    assert payload["model_status"] == "configured"
    assert payload["model_label"] == "stub_yolov8.pt"
    assert payload["limits"]["max_image_mb"] == 10
    assert payload["limits"]["max_video_mb"] == 50
    assert payload["limits"]["max_sampled_frames"] == 90


def test_unsupported_mime_upload_is_rejected() -> None:
    app = create_app(AppConfig(), predictor=_StubPredictor())
    client = app.test_client()

    res = client.post(
        "/analyze?lang=en",
        data={"media": (io.BytesIO(b"hello world"), "notes.txt", "text/plain")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 400
    body = res.get_data(as_text=True)
    assert "Unsupported file format" in body


def test_oversized_image_is_rejected_before_decoding() -> None:
    tiny_cfg = AppConfig(max_image_bytes=256)
    app = create_app(tiny_cfg, predictor=_StubPredictor())
    client = app.test_client()

    oversized_jpeg = b"\xff\xd8\xff\xe0" + (b"\x00" * 512)
    res = client.post(
        "/analyze?lang=en",
        data={"media": (io.BytesIO(oversized_jpeg), "huge.jpg", "image/jpeg")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 413
    body = res.get_data(as_text=True)
    assert "exceeds" in body.lower()


def test_missing_model_returns_explicit_unavailable_state() -> None:
    app = create_app(AppConfig(), predictor=_UnavailablePredictor())
    client = app.test_client()

    res = client.post(
        "/analyze?lang=en",
        data={"media": (io.BytesIO(_make_jpeg_bytes()), "wall.jpg", "image/jpeg")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 503
    body = res.get_data(as_text=True)
    assert "Model not configured" in body
    assert "No detections found" not in body


def test_valid_image_with_no_detections_returns_explicit_no_detection_state() -> None:
    app = create_app(AppConfig(), predictor=_StubPredictor(detections=[]))
    client = app.test_client()

    res = client.post(
        "/analyze?lang=en",
        data={"media": (io.BytesIO(_make_jpeg_bytes()), "clean.jpg", "image/jpeg")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    body = res.get_data(as_text=True)
    assert "No detections found" in body
    assert "data:image/jpeg;base64," in body


def test_valid_image_with_detections_renders_original_annotated_and_table() -> None:
    det = Detection(
        class_id=0,
        class_name="crack",
        confidence=0.89,
        x1=12.0,
        y1=18.0,
        x2=96.0,
        y2=72.0,
    )
    app = create_app(AppConfig(), predictor=_StubPredictor(detections=[det]))
    client = app.test_client()

    res = client.post(
        "/analyze?lang=en",
        data={"media": (io.BytesIO(_make_jpeg_bytes()), "crack.jpg", "image/jpeg")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    body = res.get_data(as_text=True)
    assert "crack" in body
    assert "89.0%" in body
    assert body.count("data:image/jpeg;base64,") >= 2


def test_valid_short_mp4_renders_timestamp_summary(tmp_path: Path) -> None:
    det = Detection(
        class_id=1,
        class_name="rust",
        confidence=0.76,
        x1=15.0,
        y1=15.0,
        x2=90.0,
        y2=85.0,
    )
    app = create_app(AppConfig(), predictor=_StubPredictor(detections=[det]))
    client = app.test_client()

    mp4_bytes = _make_mp4_bytes(tmp_path)
    res = client.post(
        "/analyze?lang=en",
        data={"media": (io.BytesIO(mp4_bytes), "inspection.mp4", "video/mp4")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    body = res.get_data(as_text=True)
    assert "rust" in body
    assert "0.00s" in body or "0.0s" in body
    assert "data:image/jpeg;base64," in body


def test_gallery_sample_route_runs_approved_sample_and_handles_missing(tmp_path: Path) -> None:
    import json

    sample_file = tmp_path / "sample_rust.jpg"
    sample_file.write_bytes(_make_jpeg_bytes())
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "samples": [
                    {
                        "id": "rust-demo-01",
                        "title_tr": "Pas örneği",
                        "title_en": "Rust sample",
                        "media_type": "image",
                        "relative_path": "sample_rust.jpg",
                        "source": "Team field capture",
                        "license": "CC-BY-4.0",
                        "evaluation_status": "demo_only",
                        "group_id": "site-b-01",
                        "approved": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    det = Detection(
        class_id=1,
        class_name="rust",
        confidence=0.81,
        x1=5.0,
        y1=5.0,
        x2=60.0,
        y2=60.0,
    )
    app = create_app(AppConfig(), predictor=_StubPredictor([det]), gallery_manifest=manifest)
    client = app.test_client()

    index_res = client.get("/?lang=en")
    assert index_res.status_code == 200
    assert "Rust sample" in index_res.get_data(as_text=True)

    run_res = client.post("/gallery/rust-demo-01/analyze?lang=en")
    assert run_res.status_code == 200
    assert "rust" in run_res.get_data(as_text=True)

    missing_res = client.post("/gallery/nonexistent/analyze?lang=en")
    assert missing_res.status_code == 404



def test_request_over_total_limit_shows_error_page_without_lang_in_url() -> None:
    # The error handler must not parse the rejected form again (that raised a second 413 -> 500).
    cfg = AppConfig(max_image_bytes=256, max_video_bytes=256)
    client = create_app(cfg, predictor=_StubPredictor()).test_client()
    client.set_cookie("yolo_field_lang", "en")
    oversized = b"\xff\xd8\xff\xe0" + b"\x00" * cfg.max_request_bytes

    res = client.post(
        "/analyze",
        data={"lang": "en", "media": (io.BytesIO(oversized), "huge.jpg", "image/jpeg")},
        content_type="multipart/form-data",
    )

    assert res.status_code == 413
    assert TRANSLATIONS["en"]["err_request_too_large"].split("{")[0] in res.get_data(as_text=True)


@pytest.mark.parametrize("side", [40000, 32000])  # above and below OpenCV's own limit
def test_image_declaring_huge_dimensions_is_rejected_cleanly(
    monkeypatch: pytest.MonkeyPatch, side: int
) -> None:
    def chunk(tag: bytes, body: bytes) -> bytes:
        crc = struct.pack(">I", zlib.crc32(tag + body))
        return struct.pack(">I", len(body)) + tag + body + crc

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(b"\x00" * 100))
        + chunk(b"IEND", b"")
    )
    client = create_app(AppConfig(), predictor=_StubPredictor()).test_client()
    monkeypatch.setattr(cv2, "imdecode", lambda *_args: pytest.fail("image was decoded"))

    res = client.post(
        "/analyze?lang=en",
        data={"media": (io.BytesIO(png), "bomb.png", "image/png")},
        content_type="multipart/form-data",
    )

    assert res.status_code == 400
