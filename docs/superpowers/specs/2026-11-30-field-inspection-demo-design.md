# Field Inspection Demo Design

## Intent and Why

Build a professional, local-first demonstration web application that shows whether an image or short video can be analyzed for cracks, rust/corrosion, and missing parts. The project is for collaborative student development and portfolio demonstration, not for certified or safety-critical inspection.

## Goals

- Accept one uploaded image or a short video and run a YOLO inference pipeline.
- Display original and annotated output, predicted class names, confidence values, and any applicable detection timestamps.
- Provide a curated sample gallery for reliable demonstrations.
- Keep video processing local and bounded by duration, frame count, resolution, and file size.
- Separate application behavior from model weights so public code does not imply that a trained weight file exists.
- Record dataset provenance and evaluation methodology so the team can demonstrate generalization rather than memorization.

## Non-Goals

- Live webcam or browser screen capture.
- Live RTSP/CCTV ingestion.
- Autonomous decisions about equipment safety or inspection compliance.
- Cloud deployment or Google Photos integration.
- Claiming real-world certification or production readiness.
- Shipping model weights before a separate dataset and evaluation process is approved.

## Anti-Goals

- Silent reuse of demo images or repeated camera frames as independent test results.
- Presenting UI-only examples as trained, independently evaluated detections.
- Reporting a single aggregate score across unlike defect types or datasets.
- Training on a test set or repeatedly tuning the model until a locked test set improves.

## Constraints

- Python 3.12; Windows development environment.
- Ultralytics YOLO and OpenCV available as the inference stack.
- YOLOv8 remains the target model family unless a future design explicitly changes it.
- No credentials, raw datasets, model weights, or uploaded media may be committed to Git.
- The demo must clearly identify whether each result came from a real model or an unavailable/unconfigured model.
- A valid run with no detections is a successful result, not an application error.
- The interface and README must stay accurate and aligned in Turkish and English.

## Approaches Considered

### A. Image/video demo web app — selected

Use a small Python web application with a browser UI, local file upload, a sample gallery, YOLO inference, and frame sampling for videos.

Trade-offs:
- Smallest useful scope for a team demo.
- Predictable behavior in presentations.
- Requires honest handling of model availability and evaluation limits.

### B. Live webcam and screen capture

Continuously capture webcam or browser screen content and infer frames.

Trade-offs:
- Stronger real-time impression.
- Adds hardware, permission, lighting, frame-rate, and privacy variables.
- Not needed for the initial proof and would complicate reliable testing.

### C. Combined single-model detector

Train one YOLO model with cracks, rust, and missing-part classes.

Trade-offs:
- One deployment artifact and one inference path.
- One source domain may dominate others; negative/missing-part behavior is harder to label and evaluate.
- Keep the interface compatible now, but leave task/model composition configurable for later experiments.

The selected approach is A. The user-facing demo will support image and short-video input; model task composition remains configurable and starts with one optional fine-tuned YOLO model, not a guaranteed pre-trained defect model.

## Builder’s Parts — Decided

### Technology

- Backend: Flask.
- Frontend: server-rendered Jinja templates with vanilla JavaScript and CSS.
- Inference: Ultralytics YOLO, invoked through a small predictor service.
- Video decoding: OpenCV.
- Tests: pytest and Ruff.
- Local execution: Python virtual environment and `python -m` entry points.

Flask is selected over FastAPI because this initial application is primarily an interactive local web demo. FastAPI would add API-first machinery that the first team milestone does not need.

### Project Structure

- `src/yolo_field_ops/app.py`: Flask application factory and routes.
- `src/yolo_field_ops/predictor.py`: model loading and single-image inference.
- `src/yolo_field_ops/video.py`: frame sampling and video result aggregation.
- `src/yolo_field_ops/config.py`: limits and environment configuration.
- `src/yolo_field_ops/templates/`: HTML templates.
- `src/yolo_field_ops/static/`: CSS and browser JavaScript.
- `tests/test_predictor.py`: predictor contract and validation tests.
- `tests/test_routes.py`: upload and result-route tests.
- `tests/test_video.py`: bounded sampling and frame-handling tests.
- `tests/test_config.py`: limits and environment tests.
- `data/README.md`: dataset provenance and approved-split guidance.
- `docs/superpowers/specs/`: approved designs.
- `docs/superpowers/plans/`: implementation plans.

### User Flow

A screen contains:

1. A file upload control for images or a short video.
2. A curated sample gallery.
3. A preview and run action.
4. An annotated preview.
5. A result panel with class, confidence, box position, and video timestamp where applicable.
6. A clear “model not configured” or “no detections” state.

The interface must not display success or a safety result when the model is missing.

### Supported Inputs

- Images: JPEG and PNG initially.
- Video: MP4 initially.
- Maximum image size: 10 MB.
- Maximum video size: 50 MB.
- Maximum video duration: 30 seconds.
- Maximum video frame resolution: 1920 × 1080 for processing; larger inputs are scaled down.
- Maximum sampled frames: 90.

These limits are defaults and must be centralized rather than duplicated in UI and backend code.

### Model Contract

- Model path comes from `YOLO_FIELD_MODEL` or `--model` configuration.
- If no model is configured or the file is unavailable, inference returns an explicit configuration error.
- The predictor accepts a decoded image and returns normalized detection records: class ID, class name, confidence, and `x1/y1/x2/y2` in image pixels.
- The UI never hardcodes a defect class as confirmed without a model-produced record.
- Detection threshold and IOU threshold are configurable; defaults are 0.25 and 0.45.

### Video Contract

- Decode the uploaded video with OpenCV.
- Sample frames with a configurable stride, then analyze at most 90 frames.
- Preserve original-frame timestamps in milliseconds or seconds.
- Merge results without cross-frame identity tracking in the first release.
- Render only representative annotated frames and a timestamped detection summary.

### Evaluation and Memorization Controls

- Every dataset record is tagged with source, source license, acquisition date, capture conditions, and object-group ID.
- Group IDs prevent similar images or frames from one source/group crossing train and test splits.
- Training and validation are separate from a locked test set.
- At least one independent set of images captured outside the public datasets must be used before claiming evidence of field-like robustness.
- Report precision, recall, mAP50, mAP50-95, false-positive examples, false-negative examples, and per-class counts.
- For videos, split at the video/source level, not at the frame level.

### Legal and Disclosure

- README and UI must state that this is an educational/demonstration system.
- The UI must not call detections “definitive,” “certified,” or “compliant.”
- Third-party licenses and model/data provenance must be documented before use.
- This design does not create or remove legal responsibility; any future deployment requires separate legal review.

## Builder-Left Decisions

A builder may choose:

- Exact template/component structure within the listed responsibilities.
- CSS implementation and visual details that preserve accessibility.
- Internal helper names and local cache implementation.
- Whether video is stored in the system temp directory or in a bounded application upload directory.

A builder may not:

- Make webcam or cloud storage part of the first release.
- Bundle or claim real defect weights without approved provenance and evaluation.
- Change bilingual README maintenance requirements.
- Present planned behavior as implemented.

## Verification

- Upload a valid JPEG and confirm a configured model run produces the original and annotated preview.
- Upload a valid image with no detections and confirm the no-detection state.
- Upload unsupported and oversized files and confirm they are rejected.
- Upload a short MP4 and confirm sampled timestamps and summary are returned.
- Verify that a missing model produces an explicit configuration error.
- Run `pytest` and Ruff after implementation.
- Review Turkish and English README sections against the actual implemented features.
