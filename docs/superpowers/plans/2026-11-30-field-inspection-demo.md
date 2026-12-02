# Field Inspection Demo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans or superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Create a local Flask demo that accepts images and short videos, runs a configurable YOLO model, and presents bilingual evidence-oriented results.

**Architecture:** A small Flask application factory exposes upload, sample-gallery, and result routes. A predictor service loads one configured YOLO model and returns normalized detections; a video service samples bounded frames and returns timestamped detections. Templates and tests remain independent from real model weights, while `YOLO_FIELD_MODEL` controls optional inference.

**Tech Stack:** Python 3.12, Flask, Ultralytics YOLO, OpenCV, Jinja, vanilla JavaScript/CSS, pytest, Ruff.

**Spec:** `docs/superpowers/specs/2026-11-30-field-inspection-demo-design.md`

## Global Constraints

- Keep Python 3.12 compatibility.
- Do not commit datasets, uploaded media, model weights, secrets, or local environment files.
- Use `YOLO_FIELD_MODEL` or `--model` for model configuration; no missing model may appear as a successful detection.
- Support JPEG/PNG image uploads and MP4 video uploads in the first implementation.
- Enforce 10 MB images, 50 MB videos, 30-second video duration, 1920×1080 processing resolution, and 90 sampled frames.
- No webcam, Google Photos API, RTSP/CCTV, cloud deployment, or certification claim.
- Keep `README.md` bilingual and aligned in the same change.
- Update setup, dependencies, features, limitations, and project status in both README languages.

## Review Focus

- Missing model: every route must return an explicit configuration state instead of empty detections masquerading as success. Verify the configured model path exists as a local file before calling Ultralytics so weights are never silently downloaded into the workspace.
- Unsupported or oversized upload: reject before decoding or temp-file processing using `MAX_CONTENT_LENGTH` (custom 413 page), size caps, extension/MIME checks, and magic-byte signature verification (JPEG/PNG/MP4).
- Invalid or corrupt video: return a bounded error and never let OpenCV block or consume unbounded resources (guard against invalid FPS/frame counts and always release captures in `finally:` blocks).
- No detections: return HTTP success plus an explicit no-detection state.
- Video frame leakage: preserve timestamps, never show more than 90 processed frames, render representative annotated frames without persisting user uploads to disk, and never expose duplicate frame artifacts.
- Bilingual UI alignment: expose a `TR | EN` language switcher (defaulting to Turkish) backed by a unified localization catalog so every label, status banner, error, and disclaimer stays aligned.

---

### Task 1: Add Flask and Test Dependencies

**Files:**
- Modify: `requirements.txt`
- Modify: `requirements-dev.txt`
- Create: `tests/conftest.py`
- Create: `pyproject.toml`

**Interfaces:**
- Consumes: existing Python 3.12 virtual environment.
- Produces: pytest and Flask importability; a test environment fixture for later tasks.

- [ ] **Step 1: Add runtime dependencies**

Change `requirements.txt` to contain Ultralytics, OpenCV, Flask, and a WSGI server dependency only if deployment is needed by the next task.

- [ ] **Step 2: Add test and formatting dependencies**

Change `requirements-dev.txt` to include Flask testing support through Flask itself, pytest, pytest-cov, and Ruff.

- [ ] **Step 3: Create the project configuration**

Create `pyproject.toml` with setuptools `src` package discovery, pytest `pythonpath = ["src"]`, Python 3.12 target, and a source-only Ruff configuration.

- [ ] **Step 4: Install dependencies, editable package, and run a dependency check**

Run: `python -m pip install -r requirements-dev.txt`
Run: `python -m pip install -e . --no-build-isolation --no-deps`
Expected: dependencies and local package install successfully so `python -m yolo_field_ops` works directly.

Run: `python -m pip check`
Expected: `No broken requirements found.`

- [ ] **Step 5: Add a smoke test fixture**

Create `tests/conftest.py` with a placeholder fixture for a future Flask app; no route implementation yet.

- [ ] **Step 6: Commit**

Run: `git add requirements.txt requirements-dev.txt pyproject.toml tests/conftest.py`
Run: `git commit -m "chore: add Flask test dependencies"`

### Task 2: Add Configuration and Upload Validation

**Files:**
- Create: `src/yolo_field_ops/__init__.py`
- Create: `src/yolo_field_ops/config.py`
- Create: `tests/test_config.py`

**Interfaces:**
- Consumes: environment variables and CLI configuration.
- Produces: `AppConfig` with model path, thresholds, upload limits, and sampled-frame limits.

- [ ] **Step 1: Write failing configuration tests**

Create `tests/test_config.py` asserting:
- Image limit is 10 MB.
- Video limit is 50 MB.
- Video duration limit is 30 seconds.
- Max processing resolution is 1920×1080.
- Max sampled frames is 90.
- Default confidence is 0.25 and IOU is 0.45.
- `YOLO_FIELD_MODEL` supplies the model path.

- [ ] **Step 2: Run tests and verify they fail**

Run: `pytest tests/test_config.py -q`
Expected: fail because `AppConfig` and `src/yolo_field_ops/config.py` do not exist.

- [ ] **Step 3: Implement configuration**

Create `src/yolo_field_ops/config.py` with immutable defaults and environment override support for model path and thresholds.

- [ ] **Step 4: Add file validation helpers**

Implement `validate_image_upload(filename, size, mime_type, header_bytes=None)` and `validate_video_upload(filename, size, mime_type, header_bytes=None)` with allowed JPEG, PNG, and MP4 values, centralized size limits, and magic-byte signature checks.

- [ ] **Step 5: Run tests and verify pass**

Run: `pytest tests/test_config.py -q`
Expected: all configuration tests pass.

- [ ] **Step 6: Commit**

Run: `git add src/yolo_field_ops/config.py tests/test_config.py`
Run: `git commit -m "feat: add app configuration and upload validation"`

### Task 3: Add Predictor Contract

**Files:**
- Create: `src/yolo_field_ops/predictor.py`
- Create: `tests/test_predictor.py`
- Modify: `requirements.txt`

**Interfaces:**
- Consumes: NumPy image, model path, confidence and IOU thresholds.
- Produces: list of `Detection` records and an explicit `PredictorUnavailable` error.

- [ ] **Step 1: Write failing predictor tests**

Create tests for:
- Missing model path raises `PredictorUnavailable`.
- Valid Ultralytics result objects are converted to normalized detection records.
- No boxes becomes an empty detection list.
- Confidence and class names are preserved.

- [ ] **Step 2: Run tests and verify they fail**

Run: `pytest tests/test_predictor.py -q`
Expected: fail because predictor module does not exist.

- [ ] **Step 3: Implement predictor**

Create `src/yolo_field_ops/predictor.py` with lazy YOLO model loading and conversion to a dataclass or typed dictionary.

- [ ] **Step 4: Run tests and verify pass**

Run: `pytest tests/test_predictor.py -q`
Expected: all predictor contract tests pass.

- [ ] **Step 5: Commit**

Run: `git add src/yolo_field_ops/predictor.py tests/test_predictor.py requirements.txt`
Run: `git commit -m "feat: add YOLO predictor contract"`

### Task 4: Add Bounded Video Sampling

**Files:**
- Create: `src/yolo_field_ops/video.py`
- Create: `tests/test_video.py`

**Interfaces:**
- Consumes: uploaded MP4 path and predictor.
- Produces: at most 90 `VideoFrameResult` records with timestamps and detections.

- [ ] **Step 1: Write failing video tests**

Create tests for:
- 31-second videos are rejected.
- Sampling never returns more than 90 frames.
- Frame timestamps are present and monotonic.
- A corrupt video returns `VideoProcessingError`.
- Resolution above 1920×1080 is scaled down before inference.

- [ ] **Step 2: Run tests and verify they fail**

Run: `pytest tests/test_video.py -q`
Expected: fail because video module does not exist.

- [ ] **Step 3: Implement video sampling**

Create `src/yolo_field_ops/video.py` with OpenCV decoding, bounded sampling, timestamp calculation, and resolution scaling.

- [ ] **Step 4: Run tests and verify pass**

Run: `pytest tests/test_video.py -q`
Expected: all video tests pass.

- [ ] **Step 5: Commit**

Run: `git add src/yolo_field_ops/video.py tests/test_video.py`
Run: `git commit -m "feat: add bounded video inference"`

### Task 5: Create Flask Application and Routes

**Files:**
- Create: `src/yolo_field_ops/app.py`
- Create: `tests/test_routes.py`
- Create: `src/yolo_field_ops/templates/base.html`
- Create: `src/yolo_field_ops/templates/index.html`
- Create: `src/yolo_field_ops/templates/result.html`
- Create: `src/yolo_field_ops/static/style.css`
- Create: `src/yolo_field_ops/static/app.js`

**Interfaces:**
- Consumes: multipart form uploads and configured predictor/video service.
- Produces: browser pages and JSON-independent server-rendered result states.

- [ ] **Step 1: Write failing route tests**

Create tests for:
- `GET /` renders upload controls.
- Unsupported image MIME is rejected.
- Oversized file is rejected.
- Missing model configuration renders an explicit unavailable state.
- Valid image with no detections renders no-detection state.
- Valid short MP4 renders a timestamp summary.

- [ ] **Step 2: Run tests and verify they fail**

Run: `pytest tests/test_routes.py -q`
Expected: fail because Flask app factory and routes do not exist.

- [ ] **Step 3: Implement application factory**

Create `src/yolo_field_ops/app.py` with a Flask factory, `MAX_CONTENT_LENGTH` 413 handling, `/health` status endpoint, `TR | EN` localization support (defaulting to Turkish), optional bounded conf/IOU controls, in-memory annotated preview rendering, and routes for gallery, upload, image result, and video result.

- [ ] **Step 4: Implement bilingual server templates**

Create accessible HTML templates with Turkish and English labels without duplicating inconsistent feature claims.

- [ ] **Step 5: Implement CSS and small browser behavior**

Create local-only CSS and JavaScript for upload preview and submit-state behavior.

- [ ] **Step 6: Run tests and verify pass**

Run: `pytest tests/test_routes.py -q`
Expected: all route tests pass.

- [ ] **Step 7: Commit**

Run: `git add src/yolo_field_ops/app.py src/yolo_field_ops/templates src/yolo_field_ops/static tests/test_routes.py`
Run: `git commit -m "feat: add Flask demo interface"`

### Task 6: Add Sample Gallery and Data Governance

**Files:**
- Create: `data/README.md`
- Create: `src/yolo_field_ops/templates/index.html` modifications
- Create: `tests/test_gallery.py`
- Modify: `.gitignore`

**Interfaces:**
- Consumes: curated sample metadata.
- Produces: clearly labeled demo samples and provenance data.

- [ ] **Step 1: Write failing gallery tests**

Create tests for:
- Every sample has a source and license field.
- Every sample has an evaluation/test-status field.
- Gallery contains no unapproved “trained model result” label.

- [ ] **Step 2: Run tests and verify they fail**

Run: `pytest tests/test_gallery.py -q`
Expected: fail because gallery metadata does not exist.

- [ ] **Step 3: Implement provenance structure**

Create `data/README.md` and a small metadata structure for future sample images/videos. Do not add images or weights yet.

- [ ] **Step 4: Connect gallery state**

Update the index template to show a “No samples configured” state until real metadata is approved.

- [ ] **Step 5: Run tests and verify pass**

Run: `pytest tests/test_gallery.py -q`
Expected: all gallery tests pass.

- [ ] **Step 6: Commit**

Run: `git add data/README.md src/yolo_field_ops/templates/index.html tests/test_gallery.py .gitignore`
Run: `git commit -m "docs: add data provenance and gallery policy"`

### Task 7: Add CLI Entry Point and Run Instructions

**Files:**
- Create: `src/yolo_field_ops/__main__.py`
- Create: `tests/test_cli.py`
- Modify: `README.md`

**Interfaces:**
- Consumes: CLI `--host`, `--port`, `--model`, and environment values.
- Produces: local development server.

- [ ] **Step 1: Write failing CLI tests**

Create tests for default host/port and model override behavior.

- [ ] **Step 2: Run tests and verify they fail**

Run: `pytest tests/test_cli.py -q`
Expected: fail because `__main__.py` does not exist.

- [ ] **Step 3: Implement CLI entry point**

Create `python -m yolo_field_ops --host 127.0.0.1 --port 5000 --model path/to/model.pt` behavior.

- [ ] **Step 4: Update README bilingually**

Document setup, run command, model configuration, upload limits, current status, and disclaimer in Turkish and English.

- [ ] **Step 5: Run tests and verify pass**

Run: `pytest tests/test_cli.py -q`
Expected: all CLI tests pass.

- [ ] **Step 6: Commit**

Run: `git add src/yolo_field_ops/__main__.py tests/test_cli.py README.md`
Run: `git commit -m "feat: add local demo entry point"`

### Task 8: Run Full Verification

**Files:**
- Modify: `README.md` if verification changes status.

- [ ] **Step 1: Run complete test suite**

Run: `pytest -q`
Expected: 0 failures.

- [ ] **Step 2: Run lint**

Run: `ruff check src tests`
Expected: 0 lint errors.

- [ ] **Step 3: Run dependency check**

Run: `python -m pip check`
Expected: `No broken requirements found.`

- [ ] **Step 4: Verify Git state**

Run: `git status --short --branch`
Expected: current branch and no unexpected untracked files.

- [ ] **Step 5: Final README consistency review**

Confirm Turkish and English sections accurately describe the implementation and no unverified behavior is presented as complete.

- [ ] **Step 6: Commit final documentation corrections**

Run: `git add README.md`
Run: `git commit -m "docs: align demo status documentation"`

- [ ] **Step 7: Live local smoke test (no remote push)**

Start the local server (`python -m yolo_field_ops`), verify `GET /`, `GET /?lang=en`, and `GET /health`, then stop cleanly. Keep all commits local on `main` (do not run `git push`).
