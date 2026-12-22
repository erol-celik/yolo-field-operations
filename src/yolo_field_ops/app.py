"""Flask application factory and routes for the YOLO Field Operations demo."""

from __future__ import annotations

import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, make_response, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

from yolo_field_ops.config import (
    AppConfig,
    UploadValidationError,
    detect_media_kind,
    parse_threshold,
    validate_image_upload,
    validate_video_upload,
)
from yolo_field_ops.gallery import (
    GalleryValidationError,
    SampleRecord,
    default_manifest_path,
    load_gallery,
)
from yolo_field_ops.i18n import Language, get_translations, normalize_language
from yolo_field_ops.imaging import (
    ImageDecodeError,
    decode_image_bytes,
    draw_detections,
    encode_image_data_uri,
    resize_to_bounds,
)
from yolo_field_ops.predictor import Predictor, PredictorUnavailable, YoloPredictor
from yolo_field_ops.video import VideoProcessingError, analyze_video

_LANG_COOKIE = "yolo_field_lang"


def _resolve_language(*, read_form: bool = True) -> tuple[Language, bool]:
    query_lang = request.args.get("lang")
    if query_lang:
        return normalize_language(query_lang), True
    form_lang = request.form.get("lang") if read_form else None
    if form_lang:
        return normalize_language(form_lang), False
    cookie_lang = request.cookies.get(_LANG_COOKIE)
    return normalize_language(cookie_lang), False


def _format_error_message(
    code: str,
    t: dict[str, str],
    cfg: AppConfig,
) -> str:
    fmt = {
        "max_img": cfg.max_image_mb,
        "max_vid": cfg.max_video_mb,
        "max_dur": int(cfg.max_video_duration_seconds),
    }
    key_map = {
        "empty_filename": "err_empty_filename",
        "empty_file": "err_empty_file",
        "unsupported_media_type": "err_unsupported_media_type",
        "unsupported_image_type": "err_unsupported_image_type",
        "unsupported_video_type": "err_unsupported_video_type",
        "image_too_large": "err_image_too_large",
        "video_too_large": "err_video_too_large",
        "request_too_large": "err_request_too_large",
        "invalid_file_signature": "err_invalid_file_signature",
        "image_decode": "err_image_decode",
        "duration_exceeded": "err_duration_exceeded",
        "cannot_open": "err_corrupt_video",
        "corrupt_or_empty": "err_corrupt_video",
        "invalid_threshold": "err_invalid_threshold",
        "sample_not_found": "err_sample_not_found",
    }
    template = t.get(key_map.get(code, "status_validation_error"), code)
    return template.format(**fmt)


def _with_lang_cookie(response: Response, lang: Language, should_set: bool) -> Response:
    if should_set:
        response.set_cookie(_LANG_COOKIE, lang, samesite="Lax", httponly=True)
    return response


def create_app(
    config: AppConfig | None = None,
    *,
    predictor: Predictor | None = None,
    gallery_manifest: str | Path | None = None,
) -> Flask:
    """Create and configure the local Flask inspection demo application."""
    cfg = config or AppConfig.from_env()
    active_predictor: Predictor = predictor or YoloPredictor(
        cfg.model_path,
        confidence_threshold=cfg.confidence_threshold,
        iou_threshold=cfg.iou_threshold,
    )
    if gallery_manifest is not None:
        manifest_source = Path(gallery_manifest)
    elif cfg.gallery_manifest_path:
        manifest_source = Path(cfg.gallery_manifest_path)
    else:
        manifest_source = default_manifest_path()

    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )
    app.config["MAX_CONTENT_LENGTH"] = cfg.max_request_bytes
    app.config["APP_CONFIG"] = cfg
    app.config["PREDICTOR"] = active_predictor
    app.config["GALLERY_MANIFEST"] = manifest_source

    def _safe_load_gallery() -> list[SampleRecord]:
        try:
            return load_gallery(manifest_source)
        except GalleryValidationError:
            return []

    def _base_context(lang: Language) -> dict[str, Any]:
        t = get_translations(lang)
        fmt = {
            "max_img": cfg.max_image_mb,
            "max_vid": cfg.max_video_mb,
            "max_dur": int(cfg.max_video_duration_seconds),
            "max_w": cfg.max_processing_width,
            "max_h": cfg.max_processing_height,
            "max_frames": cfg.max_sampled_frames,
        }
        return {
            "lang": lang,
            "t": t,
            "fmt": fmt,
            "cfg": cfg,
            "model_status": active_predictor.status,
            "model_label": active_predictor.model_label,
        }

    def _render_result(
        *,
        lang: Language,
        set_cookie: bool,
        http_status: int,
        result_status: str,
        **extra: Any,
    ) -> Response:
        ctx = _base_context(lang)
        ctx["result_status"] = result_status
        ctx.update(extra)
        resp = make_response(render_template("result.html", **ctx), http_status)
        return _with_lang_cookie(resp, lang, set_cookie)

    def _run_media_analysis(
        *,
        filename: str,
        mime_type: str | None,
        payload: bytes,
        conf: float,
        iou: float,
        lang: Language,
        set_cookie: bool,
        sample_meta: SampleRecord | None = None,
    ) -> Response:
        t = get_translations(lang)
        try:
            media_kind = detect_media_kind(filename, mime_type, config=cfg)
            header = payload[:32]
            if media_kind == "image":
                validate_image_upload(
                    filename,
                    len(payload),
                    mime_type,
                    header_bytes=header,
                    config=cfg,
                )
            else:
                validate_video_upload(
                    filename,
                    len(payload),
                    mime_type,
                    header_bytes=header,
                    config=cfg,
                )
        except UploadValidationError as exc:
            http_code = 413 if exc.code in ("image_too_large", "video_too_large") else 400
            return _render_result(
                lang=lang,
                set_cookie=set_cookie,
                http_status=http_code,
                result_status="validation_error",
                error_message=_format_error_message(exc.code, t, cfg),
                filename=filename,
            )

        if active_predictor.status != "configured":
            return _render_result(
                lang=lang,
                set_cookie=set_cookie,
                http_status=503,
                result_status="model_unavailable",
                filename=filename,
                media_kind=media_kind,
                conf=conf,
                iou=iou,
            )

        if media_kind == "image":
            try:
                decoded = decode_image_bytes(payload)
            except ImageDecodeError:
                return _render_result(
                    lang=lang,
                    set_cookie=set_cookie,
                    http_status=400,
                    result_status="validation_error",
                    error_message=_format_error_message("image_decode", t, cfg),
                    filename=filename,
                )

            orig_h, orig_w = decoded.shape[:2]
            processed, was_resized = resize_to_bounds(
                decoded,
                max_width=cfg.max_processing_width,
                max_height=cfg.max_processing_height,
            )
            proc_h, proc_w = processed.shape[:2]

            try:
                detections = active_predictor.predict(processed, conf=conf, iou=iou)
            except PredictorUnavailable:
                return _render_result(
                    lang=lang,
                    set_cookie=set_cookie,
                    http_status=503,
                    result_status="model_unavailable",
                    filename=filename,
                    media_kind="image",
                    conf=conf,
                    iou=iou,
                )

            annotated = draw_detections(processed, detections)
            original_uri = encode_image_data_uri(processed)
            annotated_uri = encode_image_data_uri(annotated)
            class_counts = dict(sorted(Counter(d.class_name for d in detections).items()))
            status = "detections_found" if detections else "no_detections"

            return _render_result(
                lang=lang,
                set_cookie=set_cookie,
                http_status=200,
                result_status=status,
                media_kind="image",
                filename=filename,
                conf=conf,
                iou=iou,
                original_uri=original_uri,
                annotated_uri=annotated_uri,
                detections=[d.to_dict() for d in detections],
                class_counts=class_counts,
                total_detections=len(detections),
                original_resolution=f"{orig_w}×{orig_h}",
                processed_resolution=f"{proc_w}×{proc_h}",
                was_resized=was_resized,
                sample_meta=sample_meta,
            )

        # Video path: bounded temporary file cleaned up immediately after OpenCV finishes
        with tempfile.TemporaryDirectory(prefix="yolo_field_vid_") as tmp_dir:
            temp_mp4 = Path(tmp_dir) / "upload.mp4"
            temp_mp4.write_bytes(payload)
            try:
                video_result = analyze_video(
                    temp_mp4,
                    active_predictor,
                    config=cfg,
                    conf=conf,
                    iou=iou,
                )
            except PredictorUnavailable:
                return _render_result(
                    lang=lang,
                    set_cookie=set_cookie,
                    http_status=503,
                    result_status="model_unavailable",
                    filename=filename,
                    media_kind="video",
                    conf=conf,
                    iou=iou,
                )
            except VideoProcessingError as exc:
                return _render_result(
                    lang=lang,
                    set_cookie=set_cookie,
                    http_status=400,
                    result_status="validation_error",
                    error_message=_format_error_message(exc.code, t, cfg),
                    filename=filename,
                )

        status = "detections_found" if video_result.total_detections > 0 else "no_detections"
        return _render_result(
            lang=lang,
            set_cookie=set_cookie,
            http_status=200,
            result_status=status,
            media_kind="video",
            filename=filename,
            conf=conf,
            iou=iou,
            video_result=video_result,
            class_counts=video_result.class_counts,
            total_detections=video_result.total_detections,
            original_resolution=f"{video_result.original_width}×{video_result.original_height}",
            processed_resolution=f"{video_result.processed_width}×{video_result.processed_height}",
            was_resized=video_result.was_resized,
            sample_meta=sample_meta,
        )

    @app.errorhandler(RequestEntityTooLarge)
    def handle_too_large(_err: RequestEntityTooLarge) -> Response:
        # Parsing the rejected form again would raise the same error and turn it into a 500.
        lang, set_cookie = _resolve_language(read_form=False)
        t = get_translations(lang)
        return _render_result(
            lang=lang,
            set_cookie=set_cookie,
            http_status=413,
            result_status="validation_error",
            error_message=_format_error_message("request_too_large", t, cfg),
        )

    @app.get("/")
    def index() -> Response:
        lang, set_cookie = _resolve_language()
        ctx = _base_context(lang)
        ctx["samples"] = _safe_load_gallery()
        resp = make_response(render_template("index.html", **ctx), 200)
        return _with_lang_cookie(resp, lang, set_cookie)

    @app.post("/upload")
    @app.post("/analyze")
    def analyze_upload() -> Response:
        lang, set_cookie = _resolve_language()
        t = get_translations(lang)

        try:
            conf = parse_threshold(request.form.get("conf"), cfg.confidence_threshold, "conf")
            iou = parse_threshold(request.form.get("iou"), cfg.iou_threshold, "iou")
        except ValueError:
            return _render_result(
                lang=lang,
                set_cookie=set_cookie,
                http_status=400,
                result_status="validation_error",
                error_message=_format_error_message("invalid_threshold", t, cfg),
            )

        uploaded = request.files.get("media")
        if uploaded is None or not uploaded.filename:
            return _render_result(
                lang=lang,
                set_cookie=set_cookie,
                http_status=400,
                result_status="validation_error",
                error_message=_format_error_message("empty_filename", t, cfg),
            )

        filename = uploaded.filename
        mime_type = uploaded.mimetype

        try:
            media_kind = detect_media_kind(filename, mime_type, config=cfg)
        except UploadValidationError as exc:
            return _render_result(
                lang=lang,
                set_cookie=set_cookie,
                http_status=400,
                result_status="validation_error",
                error_message=_format_error_message(exc.code, t, cfg),
                filename=filename,
            )

        max_allowed = cfg.max_image_bytes if media_kind == "image" else cfg.max_video_bytes
        payload = uploaded.stream.read(max_allowed + 1)

        return _run_media_analysis(
            filename=filename,
            mime_type=mime_type,
            payload=payload,
            conf=conf,
            iou=iou,
            lang=lang,
            set_cookie=set_cookie,
        )

    @app.post("/gallery/<sample_id>/analyze")
    def analyze_gallery_sample(sample_id: str) -> Response:
        lang, set_cookie = _resolve_language()
        t = get_translations(lang)

        samples = {s.id: s for s in _safe_load_gallery()}
        sample = samples.get(sample_id)
        if sample is None or not sample.file_path.is_file():
            return _render_result(
                lang=lang,
                set_cookie=set_cookie,
                http_status=404,
                result_status="validation_error",
                error_message=_format_error_message("sample_not_found", t, cfg),
            )

        mime_guess = "video/mp4" if sample.media_type == "video" else None
        payload = sample.file_path.read_bytes()
        return _run_media_analysis(
            filename=sample.file_path.name,
            mime_type=mime_guess,
            payload=payload,
            conf=cfg.confidence_threshold,
            iou=cfg.iou_threshold,
            lang=lang,
            set_cookie=set_cookie,
            sample_meta=sample,
        )

    @app.get("/health")
    def health() -> Response:
        return jsonify(
            {
                "status": "ok",
                "model_status": active_predictor.status,
                "model_label": active_predictor.model_label,
                "limits": {
                    "max_image_mb": cfg.max_image_mb,
                    "max_video_mb": cfg.max_video_mb,
                    "max_video_duration_seconds": cfg.max_video_duration_seconds,
                    "max_processing_width": cfg.max_processing_width,
                    "max_processing_height": cfg.max_processing_height,
                    "max_sampled_frames": cfg.max_sampled_frames,
                },
                "thresholds": {
                    "confidence": cfg.confidence_threshold,
                    "iou": cfg.iou_threshold,
                },
            }
        )

    return app
