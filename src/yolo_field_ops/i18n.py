"""Bilingual (Turkish / English) UI localization catalog."""

from __future__ import annotations

from typing import Literal

Language = Literal["tr", "en"]
DEFAULT_LANGUAGE: Language = "tr"

TRANSLATIONS: dict[Language, dict[str, str]] = {
    "tr": {
        "app_title": "YOLO Saha Denetim Demosu",
        "app_subtitle": "Çatlak, pas ve eksik parça incelemesi için yerel YOLOv8 demo arayüzü",
        "nav_home": "Yeni İnceleme",
        "nav_health": "Durum (JSON)",
        "lang_label": "Dil",
        "model_status_heading": "Model Durumu",
        "model_configured_badge": "Model Yapılandırıldı",
        "model_not_configured_badge": "Model yapılandırılmadı",
        "model_missing_badge": "Model dosyası bulunamadı",
        "model_configured_hint": "Etkin yerel ağırlık dosyası:",
        "model_not_configured_hint": (
            "Çıkarım çalıştırmak için YOLO_FIELD_MODEL ortam değişkenini veya "
            "--model parametresini yerel bir .pt dosyasına yönlendirin."
        ),
        "model_missing_hint": (
            "Yapılandırılan model dosyası diskte bulunamadı; eksik ağırlıkla "
            "başarılı sonuç üretilmez."
        ),
        "upload_heading": "Görsel veya Kısa Video Yükle",
        "upload_drop_title": "Dosyayı buraya sürükleyin veya seçin",
        "upload_drop_hint": (
            "Desteklenen biçimler: JPEG, PNG (en fazla {max_img} MB) "
            "ve MP4 (en fazla {max_vid} MB, {max_dur} sn)"
        ),
        "choose_file_btn": "Dosya Seç",
        "conf_label": "Güven Eşiği (Confidence)",
        "iou_label": "IOU Eşiği",
        "run_analysis_btn": "İncelemeyi Çalıştır",
        "running_btn": "İşleniyor...",
        "preview_heading": "Yerel Önizleme",
        "preview_empty": "Henüz dosya seçilmedi.",
        "limits_heading": "İşleme Sınırları",
        "limit_image": "Görsel: JPEG / PNG, en fazla {max_img} MB",
        "limit_video": "Video: MP4, en fazla {max_vid} MB ve {max_dur} saniye",
        "limit_resolution": (
            "İşleme çözünürlüğü: en fazla {max_w}×{max_h} (büyük girdiler küçültülür)"
        ),
        "limit_frames": "Video örnekleme: en fazla {max_frames} kare, zaman damgalı özet",
        "gallery_heading": "Seçilmiş Örnek Galerisi",
        "gallery_empty": (
            "Henüz onaylı örnek yapılandırılmadı. Kaynak, lisans ve değerlendirme "
            "durumu onaylanan medya kayıtları data/manifest.json üzerinden eklenebilir."
        ),
        "gallery_run_btn": "Örneği Analiz Et",
        "gallery_source": "Kaynak",
        "gallery_license": "Lisans",
        "gallery_eval_status": "Durum",
        "gallery_group": "Grup",
        "result_heading": "İnceleme Sonucu",
        "back_to_upload": "Yeni İncelemeye Dön",
        "status_detections_found": "Tespitler Bulundu",
        "status_no_detections": "Tespit Bulunamadı",
        "status_model_unavailable": "Model Kullanılamıyor",
        "status_validation_error": "Yükleme veya İşleme Hatası",
        "no_detections_detail": (
            "Model başarıyla çalıştı ancak seçilen eşik değerlerinin üzerinde "
            "herhangi bir tespit üretmedi."
        ),
        "model_unavailable_detail": (
            "Model yapılandırılmadığı veya ağırlık dosyası bulunamadığı için "
            "çıkarım yapılamadı. Bu durum 'tespit yok' anlamına gelmez."
        ),
        "original_preview": "Orijinal Görsel",
        "annotated_preview": "İşaretli Görsel",
        "representative_frames": "Temsili İşaretli Video Kareleri",
        "detections_table_heading": "Tespit Kayıtları",
        "timeline_heading": "Zaman Damgalı Kare Özeti",
        "col_class": "Sınıf",
        "col_confidence": "Güven",
        "col_bbox": "Kutu (x1, y1, x2, y2)",
        "col_frame": "Kare",
        "col_timestamp": "Zaman Damgası",
        "col_count": "Tespit Sayısı",
        "meta_file": "Dosya",
        "meta_model": "Model",
        "meta_thresholds": "Eşikler",
        "meta_resolution": "Çözünürlük",
        "meta_resized": "ölçeklendi",
        "meta_duration": "Süre",
        "meta_sampled_frames": "Örneklenen Kare",
        "meta_total_detections": "Toplam Tespit",
        "class_summary_heading": "Sınıf Dağılımı",
        "disclaimer_title": "Eğitim ve Demo Uyarısı:",
        "disclaimer_body": (
            "Bu uygulama yalnızca eğitim ve demo amaçlıdır; resmî veya sertifikalı "
            "bir denetim aracı değildir. Tespit çıktıları kesin karar veya uyumluluk "
            "kanıtı yerine geçmez; güvenlik açısından kritik değerlendirmelerde tek "
            "başına kullanılmamalıdır."
        ),
        "err_empty_filename": "Lütfen yüklemek için bir dosya seçin.",
        "err_empty_file": "Yüklenen dosya boş (0 bayt).",
        "err_unsupported_media_type": (
            "Desteklenmeyen dosya biçimi. Yalnızca JPEG, PNG veya MP4 yükleyin."
        ),
        "err_unsupported_image_type": (
            "Desteklenmeyen görsel biçimi. Yalnızca JPEG veya PNG yükleyin."
        ),
        "err_unsupported_video_type": "Desteklenmeyen video biçimi. Yalnızca MP4 yükleyin.",
        "err_image_too_large": "Görsel boyutu {max_img} MB sınırını aşıyor.",
        "err_video_too_large": "Video boyutu {max_vid} MB sınırını aşıyor.",
        "err_request_too_large": (
            "İstek boyutu izin verilen azami yükleme sınırını ({max_vid} MB) aşıyor."
        ),
        "err_invalid_file_signature": (
            "Dosya içeriği beklenen JPEG, PNG veya MP4 imzasıyla eşleşmiyor."
        ),
        "err_image_decode": "Yüklenen görsel çözümlenemedi; dosya bozuk olabilir.",
        "err_duration_exceeded": "Video süresi izin verilen {max_dur} saniye sınırını aşıyor.",
        "err_corrupt_video": "Video dosyası bozuk veya çözümlenebilir kare içermiyor.",
        "err_invalid_threshold": (
            "Güven ve IOU eşikleri 0 ile 1 arasında geçerli sayılar olmalıdır."
        ),
        "err_sample_not_found": "İstenen galeri örneği bulunamadı.",
    },
    "en": {
        "app_title": "YOLO Field Inspection Demo",
        "app_subtitle": "Local YOLOv8 demonstration interface for cracks, rust, and missing parts",
        "nav_home": "New Inspection",
        "nav_health": "Health (JSON)",
        "lang_label": "Language",
        "model_status_heading": "Model Status",
        "model_configured_badge": "Model Configured",
        "model_not_configured_badge": "Model not configured",
        "model_missing_badge": "Model file missing",
        "model_configured_hint": "Active local weights file:",
        "model_not_configured_hint": (
            "Set the YOLO_FIELD_MODEL environment variable or pass --model "
            "pointing to a local .pt file to run inference."
        ),
        "model_missing_hint": (
            "The configured model path does not exist on disk; missing weights "
            "never produce a successful detection result."
        ),
        "upload_heading": "Upload Image or Short Video",
        "upload_drop_title": "Drag and drop a file here, or browse",
        "upload_drop_hint": (
            "Supported formats: JPEG, PNG (up to {max_img} MB) "
            "and MP4 (up to {max_vid} MB, {max_dur} s)"
        ),
        "choose_file_btn": "Choose File",
        "conf_label": "Confidence Threshold",
        "iou_label": "IOU Threshold",
        "run_analysis_btn": "Run Inspection",
        "running_btn": "Processing...",
        "preview_heading": "Local Preview",
        "preview_empty": "No file selected yet.",
        "limits_heading": "Processing Limits",
        "limit_image": "Image: JPEG / PNG, up to {max_img} MB",
        "limit_video": "Video: MP4, up to {max_vid} MB and {max_dur} seconds",
        "limit_resolution": (
            "Processing resolution: up to {max_w}×{max_h} (larger inputs scaled down)"
        ),
        "limit_frames": "Video sampling: at most {max_frames} frames with timestamped summary",
        "gallery_heading": "Curated Sample Gallery",
        "gallery_empty": (
            "No samples configured yet. Approved media records with source, "
            "license, and evaluation status can be registered in data/manifest.json."
        ),
        "gallery_run_btn": "Analyze Sample",
        "gallery_source": "Source",
        "gallery_license": "License",
        "gallery_eval_status": "Status",
        "gallery_group": "Group",
        "result_heading": "Inspection Result",
        "back_to_upload": "Back to Upload",
        "status_detections_found": "Detections Found",
        "status_no_detections": "No detections found",
        "status_model_unavailable": "Model Unavailable",
        "status_validation_error": "Upload or Processing Error",
        "no_detections_detail": (
            "The model ran successfully and reported zero detections above "
            "the selected thresholds."
        ),
        "model_unavailable_detail": (
            "Inference did not run because the model is not configured or its "
            "weights file could not be loaded. This does not mean zero defects."
        ),
        "original_preview": "Original Image",
        "annotated_preview": "Annotated Output",
        "representative_frames": "Representative Annotated Video Frames",
        "detections_table_heading": "Detection Records",
        "timeline_heading": "Timestamped Frame Summary",
        "col_class": "Class",
        "col_confidence": "Confidence",
        "col_bbox": "Box (x1, y1, x2, y2)",
        "col_frame": "Frame",
        "col_timestamp": "Timestamp",
        "col_count": "Detections",
        "meta_file": "File",
        "meta_model": "Model",
        "meta_thresholds": "Thresholds",
        "meta_resolution": "Resolution",
        "meta_resized": "resized",
        "meta_duration": "Duration",
        "meta_sampled_frames": "Sampled Frames",
        "meta_total_detections": "Total Detections",
        "class_summary_heading": "Class Breakdown",
        "disclaimer_title": "Educational & Demo Notice:",
        "disclaimer_body": (
            "This application is for educational and demonstration purposes only; "
            "it is not an official or certified inspection tool. Outputs are not "
            "definitive findings or compliance evidence and must not be relied upon "
            "alone for safety-critical decisions."
        ),
        "err_empty_filename": "Please select a file to upload.",
        "err_empty_file": "The uploaded file is empty (0 bytes).",
        "err_unsupported_media_type": "Unsupported file format. Please upload JPEG, PNG, or MP4.",
        "err_unsupported_image_type": "Unsupported image format. Please upload JPEG or PNG.",
        "err_unsupported_video_type": "Unsupported video format. Please upload MP4.",
        "err_image_too_large": "Image size exceeds the {max_img} MB limit.",
        "err_video_too_large": "Video size exceeds the {max_vid} MB limit.",
        "err_request_too_large": "Request payload exceeds the maximum upload limit ({max_vid} MB).",
        "err_invalid_file_signature": (
            "File contents do not match a valid JPEG, PNG, or MP4 signature."
        ),
        "err_image_decode": "Unable to decode the uploaded image; the file may be corrupt.",
        "err_duration_exceeded": "Video duration exceeds the {max_dur} second limit.",
        "err_corrupt_video": "The video file is corrupt or contains no decodable frames.",
        "err_invalid_threshold": (
            "Confidence and IOU thresholds must be valid numbers between 0 and 1."
        ),
        "err_sample_not_found": "The requested gallery sample was not found.",
    },
}


def normalize_language(raw: str | None) -> Language:
    if raw and raw.strip().lower() == "en":
        return "en"
    return "tr"


def get_translations(lang: Language) -> dict[str, str]:
    return TRANSLATIONS[lang]
