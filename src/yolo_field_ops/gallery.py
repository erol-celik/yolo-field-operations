"""Curated sample gallery provenance loader and governance checks."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

ALLOWED_EVALUATION_STATUSES: frozenset[str] = frozenset(
    {
        "demo_only",
        "validation_split",
        "independent_field_eval",
        "unverified_sample",
    }
)

FORBIDDEN_CLAIM_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\btrained[\s_-]*model[\s_-]*result\b", re.IGNORECASE),
    re.compile(r"\bcertified\b", re.IGNORECASE),
    re.compile(r"\bcompliant\b", re.IGNORECASE),
    re.compile(r"\bdefinitive\b", re.IGNORECASE),
    re.compile(r"\bsertifikalı\b", re.IGNORECASE),
    re.compile(r"\bkesin\s+sonuç\b", re.IGNORECASE),
)

_SAFE_ID_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")


class GalleryValidationError(ValueError):
    """Raised when a gallery manifest or sample entry violates provenance policy."""


@dataclass(frozen=True)
class SampleRecord:
    """Validated curated media sample with full data provenance metadata."""

    id: str
    title_tr: str
    title_en: str
    media_type: Literal["image", "video"]
    relative_path: str
    file_path: Path
    source: str
    license: str
    evaluation_status: str
    group_id: str
    acquisition_date: str = ""
    capture_conditions: str = ""
    approved: bool = True

    def title_for(self, lang: str) -> str:
        return self.title_en if lang == "en" else self.title_tr


def default_manifest_path() -> Path:
    """Locate the repository data/manifest.json path."""
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "data" / "manifest.json"


def _require_non_empty_str(entry: dict[str, Any], field: str) -> str:
    value = entry.get(field)
    if not isinstance(value, str) or not value.strip():
        raise GalleryValidationError(f"Gallery sample field '{field}' must be a non-empty string.")
    return value.strip()


def _check_forbidden_claims(text: str, field: str) -> None:
    for pattern in FORBIDDEN_CLAIM_PATTERNS:
        if pattern.search(text):
            raise GalleryValidationError(
                f"Gallery sample field '{field}' contains an unapproved claim: {text!r}"
            )


def _resolve_safe_path(base_dir: Path, relative_path: str) -> Path:
    rel = Path(relative_path)
    if rel.is_absolute() or ".." in rel.parts:
        raise GalleryValidationError(
            f"Gallery sample path must be relative without parent traversal: {relative_path!r}"
        )
    resolved_base = base_dir.resolve()
    resolved_file = (resolved_base / rel).resolve()
    try:
        resolved_file.relative_to(resolved_base)
    except ValueError as exc:
        raise GalleryValidationError(
            f"Gallery sample path escapes manifest directory: {relative_path!r}"
        ) from exc
    return resolved_file


def validate_sample_entry(entry: dict[str, Any], base_dir: Path) -> SampleRecord:
    """Validate one sample record against provenance, governance, and path rules."""
    if not isinstance(entry, dict):
        raise GalleryValidationError("Each gallery sample must be a JSON object.")

    sample_id = _require_non_empty_str(entry, "id")
    if not _SAFE_ID_PATTERN.match(sample_id):
        raise GalleryValidationError(f"Invalid gallery sample id: {sample_id!r}")

    title_tr = _require_non_empty_str(entry, "title_tr")
    title_en = _require_non_empty_str(entry, "title_en")
    _check_forbidden_claims(title_tr, "title_tr")
    _check_forbidden_claims(title_en, "title_en")

    media_type = _require_non_empty_str(entry, "media_type")
    if media_type not in ("image", "video"):
        raise GalleryValidationError(
            f"Gallery sample media_type must be 'image' or 'video', got {media_type!r}"
        )

    relative_path = _require_non_empty_str(entry, "relative_path")
    file_path = _resolve_safe_path(base_dir, relative_path)

    source = _require_non_empty_str(entry, "source")
    license_name = _require_non_empty_str(entry, "license")
    evaluation_status = _require_non_empty_str(entry, "evaluation_status")
    _check_forbidden_claims(evaluation_status, "evaluation_status")
    if evaluation_status not in ALLOWED_EVALUATION_STATUSES:
        raise GalleryValidationError(
            f"Unsupported evaluation_status: {evaluation_status!r}. "
            f"Allowed: {sorted(ALLOWED_EVALUATION_STATUSES)}"
        )

    group_id = _require_non_empty_str(entry, "group_id")
    approved = entry.get("approved", False)
    if not isinstance(approved, bool):
        raise GalleryValidationError("Gallery sample field 'approved' must be true or false.")
    acquisition_date = str(entry.get("acquisition_date", "") or "").strip()
    capture_conditions = str(entry.get("capture_conditions", "") or "").strip()

    return SampleRecord(
        id=sample_id,
        title_tr=title_tr,
        title_en=title_en,
        media_type=media_type,  # type: ignore[arg-type]
        relative_path=relative_path,
        file_path=file_path,
        source=source,
        license=license_name,
        evaluation_status=evaluation_status,
        group_id=group_id,
        acquisition_date=acquisition_date,
        capture_conditions=capture_conditions,
        approved=approved,
    )


def load_gallery(
    manifest_path: str | Path | None = None,
    *,
    require_existing_files: bool = True,
) -> list[SampleRecord]:
    """Load and validate approved sample records from a JSON gallery manifest."""
    path = Path(manifest_path) if manifest_path is not None else default_manifest_path()
    if not path.is_file():
        return []

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GalleryValidationError(f"Failed to read gallery manifest {path}: {exc}") from exc

    if not isinstance(raw, dict) or not isinstance(raw.get("samples"), list):
        raise GalleryValidationError("Gallery manifest must contain a 'samples' list.")

    base_dir = path.parent
    seen_ids: set[str] = set()
    records: list[SampleRecord] = []

    for entry in raw["samples"]:
        record = validate_sample_entry(entry, base_dir)
        if record.id in seen_ids:
            raise GalleryValidationError(f"Duplicate gallery sample id: {record.id!r}")
        seen_ids.add(record.id)

        if not record.approved:
            continue
        if require_existing_files and not record.file_path.is_file():
            continue
        records.append(record)

    return records
