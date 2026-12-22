"""YOLO predictor contract and normalized detection records."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from yolo_field_ops.config import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_IOU_THRESHOLD,
    ModelStatus,
)


class PredictorUnavailable(RuntimeError):
    """Raised when no valid model is configured or the model cannot be loaded."""

    def __init__(
        self,
        reason: str,
        message: str,
        *,
        model_path: str | None = None,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.model_path = model_path


@dataclass(frozen=True)
class Detection:
    """Normalized single-object detection in image pixel coordinates."""

    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(self.confidence, 4),
            "confidence_pct": round(self.confidence * 100.0, 1),
            "x1": round(self.x1, 1),
            "y1": round(self.y1, 1),
            "x2": round(self.x2, 1),
            "y2": round(self.y2, 1),
        }


class Predictor(Protocol):
    """Protocol implemented by real and stub image predictors."""

    @property
    def status(self) -> ModelStatus: ...

    @property
    def model_label(self) -> str | None: ...

    def predict(
        self,
        image: np.ndarray,
        *,
        conf: float | None = None,
        iou: float | None = None,
    ) -> list[Detection]: ...


def _to_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    if hasattr(value, "tolist"):
        return list(value.tolist())
    return list(value)


def _resolve_class_name(names: Any, class_id: int) -> str:
    if isinstance(names, Mapping):
        if class_id in names:
            return str(names[class_id])
        if str(class_id) in names:
            return str(names[str(class_id)])
    elif isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
        return str(names[class_id])
    return f"class_{class_id}"


def normalize_ultralytics_results(results: Iterable[Any]) -> list[Detection]:
    """Convert Ultralytics Result objects into sorted normalized Detection records."""
    detections: list[Detection] = []
    for result in results:
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            continue

        names = getattr(result, "names", {})
        xyxy_list = _to_list(getattr(boxes, "xyxy", None))
        conf_list = _to_list(getattr(boxes, "conf", None))
        cls_list = _to_list(getattr(boxes, "cls", None))

        for coords, conf_val, cls_val in zip(xyxy_list, conf_list, cls_list, strict=False):
            if len(coords) < 4:
                continue
            class_id = int(cls_val)
            detections.append(
                Detection(
                    class_id=class_id,
                    class_name=_resolve_class_name(names, class_id),
                    confidence=float(conf_val),
                    x1=float(coords[0]),
                    y1=float(coords[1]),
                    x2=float(coords[2]),
                    y2=float(coords[3]),
                )
            )

    detections.sort(key=lambda det: det.confidence, reverse=True)
    return detections


def _default_ultralytics_loader(model_path: str) -> Any:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise PredictorUnavailable(
            "dependency_missing",
            "Ultralytics package is not installed.",
            model_path=model_path,
        ) from exc
    return YOLO(model_path)


class YoloPredictor:
    """Lazy-loading Ultralytics YOLO predictor with strict local-file validation."""

    def __init__(
        self,
        model_path: str | None,
        *,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        iou_threshold: float = DEFAULT_IOU_THRESHOLD,
        model_loader: Callable[[str], Any] | None = None,
    ) -> None:
        self._model_path = (
            model_path.strip() if isinstance(model_path, str) and model_path.strip() else None
        )
        self._confidence_threshold = float(confidence_threshold)
        self._iou_threshold = float(iou_threshold)
        self._model_loader = model_loader or _default_ultralytics_loader
        self._model: Any | None = None
        self._lock = threading.Lock()
        # Ultralytics models keep per-call state, so inference runs one request at a time.
        self._inference_lock = threading.Lock()

    @property
    def model_path(self) -> str | None:
        return self._model_path

    @property
    def model_label(self) -> str | None:
        if not self._model_path:
            return None
        return Path(self._model_path).name

    @property
    def status(self) -> ModelStatus:
        if not self._model_path:
            return "not_configured"
        if Path(self._model_path).is_file():
            return "configured"
        return "missing_file"

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model

            if not self._model_path:
                raise PredictorUnavailable(
                    "not_configured",
                    "No YOLO model path is configured. Set YOLO_FIELD_MODEL or pass --model.",
                )

            resolved = Path(self._model_path)
            if not resolved.is_file():
                raise PredictorUnavailable(
                    "file_not_found",
                    f"Configured YOLO model file was not found: {self._model_path}",
                    model_path=self._model_path,
                )

            try:
                self._model = self._model_loader(str(resolved))
            except PredictorUnavailable:
                raise
            except Exception as exc:
                raise PredictorUnavailable(
                    "load_failed",
                    f"Failed to load YOLO model from {self._model_path}: {exc}",
                    model_path=self._model_path,
                ) from exc

            return self._model

    def predict(
        self,
        image: np.ndarray,
        *,
        conf: float | None = None,
        iou: float | None = None,
    ) -> list[Detection]:
        """Run inference on a single BGR NumPy image and return normalized detections."""
        model = self._ensure_loaded()
        eff_conf = self._confidence_threshold if conf is None else float(conf)
        eff_iou = self._iou_threshold if iou is None else float(iou)

        try:
            with self._inference_lock:
                results = model.predict(
                    source=image,
                    conf=eff_conf,
                    iou=eff_iou,
                    verbose=False,
                )
        except PredictorUnavailable:
            raise
        except Exception as exc:
            raise PredictorUnavailable(
                "inference_failed",
                f"YOLO model inference failed: {exc}",
                model_path=self._model_path,
            ) from exc

        return normalize_ultralytics_results(results or [])
