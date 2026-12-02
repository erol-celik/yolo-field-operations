"""Tests for the YOLO predictor contract and image annotation helpers."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from yolo_field_ops.imaging import (
    ImageDecodeError,
    decode_image_bytes,
    draw_detections,
    encode_image_data_uri,
    resize_to_bounds,
)
from yolo_field_ops.predictor import (
    Detection,
    PredictorUnavailable,
    YoloPredictor,
    normalize_ultralytics_results,
)


class _FakeTensor:
    """Minimal tensor-like object mimicking Ultralytics/PyTorch box fields."""

    def __init__(self, data: list[object]) -> None:
        self._array = np.asarray(data, dtype=np.float32)

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._array

    def tolist(self) -> list[object]:
        return self._array.tolist()

    def __len__(self) -> int:
        return len(self._array)


class _FakeBoxes:
    def __init__(
        self,
        xyxy: list[list[float]],
        conf: list[float],
        cls: list[int],
    ) -> None:
        self.xyxy = _FakeTensor(xyxy)
        self.conf = _FakeTensor(conf)
        self.cls = _FakeTensor(cls)

    def __len__(self) -> int:
        return len(self.cls)


def test_missing_model_path_raises_predictor_unavailable() -> None:
    predictor = YoloPredictor(model_path=None)
    image = np.zeros((64, 64, 3), dtype=np.uint8)

    with pytest.raises(PredictorUnavailable) as exc:
        predictor.predict(image)
    assert exc.value.reason == "not_configured"


def test_nonexistent_model_file_raises_without_loading(tmp_path: Path) -> None:
    loader_called = False

    def _loader(_path: str) -> object:
        nonlocal loader_called
        loader_called = True
        return object()

    missing = tmp_path / "does_not_exist.pt"
    predictor = YoloPredictor(model_path=str(missing), model_loader=_loader)
    image = np.zeros((64, 64, 3), dtype=np.uint8)

    with pytest.raises(PredictorUnavailable) as exc:
        predictor.predict(image)
    assert exc.value.reason == "file_not_found"
    assert not loader_called


def test_normalize_ultralytics_results_preserves_fields_and_sorts() -> None:
    fake_result = SimpleNamespace(
        names={0: "crack", 1: "rust", 2: "missing_part"},
        boxes=_FakeBoxes(
            xyxy=[[10.0, 20.0, 110.0, 220.0], [5.5, 6.5, 50.5, 60.5]],
            conf=[0.62, 0.91],
            cls=[1, 0],
        ),
    )

    detections = normalize_ultralytics_results([fake_result])
    assert len(detections) == 2
    assert detections[0] == Detection(
        class_id=0,
        class_name="crack",
        confidence=pytest.approx(0.91, abs=1e-5),
        x1=pytest.approx(5.5),
        y1=pytest.approx(6.5),
        x2=pytest.approx(50.5),
        y2=pytest.approx(60.5),
    )
    assert detections[1].class_name == "rust"
    assert detections[1].class_id == 1


def test_empty_boxes_returns_empty_list(tmp_path: Path) -> None:
    model_file = tmp_path / "weights.pt"
    model_file.write_bytes(b"fake-weights")

    class _EmptyModel:
        def predict(self, **_kwargs: object) -> list[object]:
            return [SimpleNamespace(names={0: "crack"}, boxes=None)]

    predictor = YoloPredictor(model_path=str(model_file), model_loader=lambda _p: _EmptyModel())
    image = np.zeros((64, 64, 3), dtype=np.uint8)

    assert predictor.predict(image) == []


def test_predictor_lazy_loads_once_and_forwards_thresholds(tmp_path: Path) -> None:
    model_file = tmp_path / "weights.pt"
    model_file.write_bytes(b"fake-weights")
    calls: list[dict[str, object]] = []
    load_count = 0

    class _StubModel:
        def predict(self, **kwargs: object) -> list[object]:
            calls.append(kwargs)
            return [
                SimpleNamespace(
                    names={0: "crack"},
                    boxes=_FakeBoxes(xyxy=[[1.0, 2.0, 30.0, 40.0]], conf=[0.88], cls=[0]),
                )
            ]

    def _loader(_path: str) -> _StubModel:
        nonlocal load_count
        load_count += 1
        return _StubModel()

    predictor = YoloPredictor(
        model_path=str(model_file),
        confidence_threshold=0.3,
        iou_threshold=0.5,
        model_loader=_loader,
    )
    assert load_count == 0

    img = np.zeros((100, 100, 3), dtype=np.uint8)
    first = predictor.predict(img)
    second = predictor.predict(img, conf=0.6, iou=0.4)

    assert load_count == 1
    assert len(first) == 1
    assert len(second) == 1
    assert calls[0]["conf"] == pytest.approx(0.3)
    assert calls[0]["iou"] == pytest.approx(0.5)
    assert calls[1]["conf"] == pytest.approx(0.6)
    assert calls[1]["iou"] == pytest.approx(0.4)


def test_imaging_decode_resize_annotate_and_data_uri() -> None:
    raw_img = np.full((120, 160, 3), 200, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", raw_img)
    assert ok

    decoded = decode_image_bytes(encoded.tobytes())
    assert decoded.shape == (120, 160, 3)

    with pytest.raises(ImageDecodeError):
        decode_image_bytes(b"not-valid-image-bytes")

    large = np.zeros((2160, 3840, 3), dtype=np.uint8)
    scaled, was_resized = resize_to_bounds(large, max_width=1920, max_height=1080)
    assert was_resized is True
    assert scaled.shape[1] <= 1920
    assert scaled.shape[0] <= 1080

    small_out, small_resized = resize_to_bounds(decoded, max_width=1920, max_height=1080)
    assert small_resized is False
    assert small_out.shape == decoded.shape

    det = Detection(
        class_id=0,
        class_name="crack",
        confidence=0.87,
        x1=20.0,
        y1=20.0,
        x2=100.0,
        y2=90.0,
    )
    annotated = draw_detections(decoded, [det])
    assert not np.array_equal(decoded, annotated)

    uri = encode_image_data_uri(annotated)
    assert uri.startswith("data:image/jpeg;base64,")
