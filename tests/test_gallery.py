"""Tests for curated sample gallery provenance and governance."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from yolo_field_ops.gallery import (
    GalleryValidationError,
    default_manifest_path,
    load_gallery,
)


def test_default_repo_manifest_is_valid_and_empty_by_default() -> None:
    manifest = default_manifest_path()
    assert manifest.is_file()
    samples = load_gallery(manifest)
    assert samples == []


def test_gallery_accepts_approved_sample_with_full_provenance(tmp_path: Path) -> None:
    sample_img = tmp_path / "sample_crack.jpg"
    sample_img.write_bytes(b"\xff\xd8\xff\xe0dummy")

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "samples": [
                    {
                        "id": "wall-crack-01",
                        "title_tr": "Duvar çatlağı örneği",
                        "title_en": "Wall crack sample",
                        "media_type": "image",
                        "relative_path": "sample_crack.jpg",
                        "source": "Team field capture #1",
                        "license": "CC-BY-4.0",
                        "evaluation_status": "demo_only",
                        "group_id": "site-a-wall-01",
                        "acquisition_date": "2026-11-30",
                        "capture_conditions": "Daylight, handheld",
                        "approved": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    samples = load_gallery(manifest)
    assert len(samples) == 1
    assert samples[0].source == "Team field capture #1"
    assert samples[0].license == "CC-BY-4.0"
    assert samples[0].evaluation_status == "demo_only"
    assert samples[0].group_id == "site-a-wall-01"


@pytest.mark.parametrize(
    "missing_field",
    ["source", "license", "evaluation_status", "group_id"],
)
def test_gallery_rejects_missing_provenance_fields(
    tmp_path: Path, missing_field: str
) -> None:
    sample_img = tmp_path / "sample.jpg"
    sample_img.write_bytes(b"\xff\xd8\xff\xe0dummy")

    entry = {
        "id": "sample-01",
        "title_tr": "Örnek",
        "title_en": "Sample",
        "media_type": "image",
        "relative_path": "sample.jpg",
        "source": "Public dataset X",
        "license": "MIT",
        "evaluation_status": "demo_only",
        "group_id": "grp-1",
        "approved": True,
    }
    entry[missing_field] = ""

    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"schema_version": 1, "samples": [entry]}), encoding="utf-8")

    with pytest.raises(GalleryValidationError):
        load_gallery(manifest)


@pytest.mark.parametrize(
    "bad_status,bad_title",
    [
        ("trained_model_result", "Sample"),
        ("certified", "Sample"),
        ("demo_only", "Certified trained model result"),
    ],
)
def test_gallery_rejects_unapproved_trained_or_certified_claims(
    tmp_path: Path, bad_status: str, bad_title: str
) -> None:
    sample_img = tmp_path / "sample.jpg"
    sample_img.write_bytes(b"\xff\xd8\xff\xe0dummy")

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "samples": [
                    {
                        "id": "bad-01",
                        "title_tr": bad_title,
                        "title_en": bad_title,
                        "media_type": "image",
                        "relative_path": "sample.jpg",
                        "source": "Unknown",
                        "license": "MIT",
                        "evaluation_status": bad_status,
                        "group_id": "grp-2",
                        "approved": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(GalleryValidationError):
        load_gallery(manifest)


def test_gallery_rejects_path_traversal(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "samples": [
                    {
                        "id": "escape-01",
                        "title_tr": "Örnek",
                        "title_en": "Sample",
                        "media_type": "image",
                        "relative_path": "../secret.jpg",
                        "source": "Local",
                        "license": "MIT",
                        "evaluation_status": "demo_only",
                        "group_id": "grp-3",
                        "approved": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(GalleryValidationError):
        load_gallery(manifest)
