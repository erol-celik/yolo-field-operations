"""Regression tests for defects found in the code review of 2026-12-22."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from yolo_field_ops.__main__ import main
from yolo_field_ops.gallery import GalleryValidationError, load_gallery
from yolo_field_ops.predictor import YoloPredictor
from yolo_field_ops.video import _compute_timestamp_ms


def test_concurrent_requests_do_not_share_the_model(tmp_path: Path) -> None:
    # Ultralytics models keep per-call state; Flask serves requests in several threads.
    active = 0
    overlaps = 0
    calls = 0
    guard = threading.Lock()

    class _Model:
        def predict(self, **_kwargs: object) -> list[object]:
            nonlocal active, overlaps, calls
            with guard:
                calls += 1
                active += 1
                overlaps += active > 1
            time.sleep(0.05)
            with guard:
                active -= 1
            return []

    weights = tmp_path / "model.pt"
    weights.write_bytes(b"x")
    predictor = YoloPredictor(str(weights), model_loader=lambda _path: _Model())
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    threads = [threading.Thread(target=predictor.predict, args=(image,)) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert calls == 4
    assert overlaps == 0


def test_timestamps_follow_the_video_when_the_header_fps_is_wrong() -> None:
    # 45 s recorded at 10 FPS, while the header claims 30 FPS.
    last = -1
    for index in range(450):
        last = _compute_timestamp_ms(index, 30.0, index * 100.0, last)

    assert last == 44_900


def test_long_pause_does_not_freeze_the_timestamps() -> None:
    # A 2.1 s pause after frame 10 of a 10 FPS recording.
    last = -1
    for index in range(450):
        position = index * 100.0 + (2000.0 if index > 10 else 0.0)
        last = _compute_timestamp_ms(index, 30.0, position, last)

    assert last == 46_900


def test_single_absurd_position_is_ignored() -> None:
    assert _compute_timestamp_ms(1, 30.0, 9e9, 0) == 33


def test_manifest_with_wrong_encoding_is_a_validation_error(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_bytes('{"samples": [{"title_tr": "çatlak"}]}'.encode("cp1254"))

    with pytest.raises(GalleryValidationError):
        load_gallery(manifest)


@pytest.mark.parametrize("value", ["false", "true", 1])
def test_approval_must_be_a_real_boolean(tmp_path: Path, value: object) -> None:
    (tmp_path / "a.jpg").write_bytes(b"x")
    sample = {
        "id": "a",
        "title_tr": "a",
        "title_en": "a",
        "media_type": "image",
        "relative_path": "a.jpg",
        "source": "s",
        "license": "l",
        "evaluation_status": "demo_only",
        "group_id": "g",
        "approved": value,
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"samples": [sample]}), encoding="utf-8")

    with pytest.raises(GalleryValidationError):
        load_gallery(manifest)


@pytest.mark.parametrize(
    ("argv", "port"),
    [([], "abc"), (["--conf", "2.0"], "5000")],
)
def test_bad_settings_end_with_a_usage_error(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], port: str
) -> None:
    monkeypatch.setenv("YOLO_FIELD_PORT", port)

    with pytest.raises(SystemExit) as exc:
        main(argv)

    assert exc.value.code == 2
