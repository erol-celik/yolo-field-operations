"""Shared pytest fixtures for YOLO Field Operations."""

from __future__ import annotations

import pytest


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Clear YOLO_FIELD_* environment variables for deterministic tests."""
    for key in (
        "YOLO_FIELD_MODEL",
        "YOLO_FIELD_CONF",
        "YOLO_FIELD_IOU",
        "YOLO_FIELD_HOST",
        "YOLO_FIELD_PORT",
        "YOLO_FIELD_GALLERY_MANIFEST",
    ):
        monkeypatch.delenv(key, raising=False)
    return monkeypatch
