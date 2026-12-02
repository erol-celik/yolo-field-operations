(function () {
    "use strict";

    const form = document.getElementById("upload-form");
    if (!form) {
        return;
    }

    const fileInput = document.getElementById("media-input");
    const dropZone = document.getElementById("drop-zone");
    const warningEl = document.getElementById("client-warning");
    const previewEmpty = document.getElementById("preview-empty");
    const previewImg = document.getElementById("preview-image");
    const previewVideo = document.getElementById("preview-video");
    const previewMeta = document.getElementById("preview-meta");
    const submitBtn = document.getElementById("submit-btn");
    const confInput = document.getElementById("conf-input");
    const confValue = document.getElementById("conf-value");
    const iouInput = document.getElementById("iou-input");
    const iouValue = document.getElementById("iou-value");

    const maxImageBytes = Number(form.dataset.maxImageBytes || 0);
    const maxVideoBytes = Number(form.dataset.maxVideoBytes || 0);
    const runningLabel = form.dataset.runningLabel || "Processing...";

    let activeObjectUrl = null;

    function revokePreviewUrl() {
        if (activeObjectUrl) {
            URL.revokeObjectURL(activeObjectUrl);
            activeObjectUrl = null;
        }
    }

    function showWarning(message) {
        if (!warningEl) return;
        warningEl.textContent = message;
        warningEl.hidden = !message;
    }

    function formatSize(bytes) {
        if (bytes >= 1024 * 1024) {
            return (bytes / (1024 * 1024)).toFixed(2) + " MB";
        }
        return (bytes / 1024).toFixed(1) + " KB";
    }

    function updatePreview(file) {
        revokePreviewUrl();
        showWarning("");

        if (!file) {
            previewImg.hidden = true;
            previewVideo.hidden = true;
            previewMeta.hidden = true;
            previewEmpty.hidden = false;
            return;
        }

        const lowerName = file.name.toLowerCase();
        const isImage =
            lowerName.endsWith(".jpg") ||
            lowerName.endsWith(".jpeg") ||
            lowerName.endsWith(".png");
        const isVideo = lowerName.endsWith(".mp4");

        if (!isImage && !isVideo) {
            showWarning(form.dataset.errUnsupported || "Unsupported file format.");
            previewImg.hidden = true;
            previewVideo.hidden = true;
            previewMeta.hidden = true;
            previewEmpty.hidden = false;
            return;
        }

        if (isImage && maxImageBytes > 0 && file.size > maxImageBytes) {
            showWarning(form.dataset.errImageSize || "Image exceeds size limit.");
        } else if (isVideo && maxVideoBytes > 0 && file.size > maxVideoBytes) {
            showWarning(form.dataset.errVideoSize || "Video exceeds size limit.");
        }

        activeObjectUrl = URL.createObjectURL(file);
        previewEmpty.hidden = true;
        previewMeta.textContent = file.name + " (" + formatSize(file.size) + ")";
        previewMeta.hidden = false;

        if (isImage) {
            previewVideo.hidden = true;
            previewVideo.removeAttribute("src");
            previewImg.src = activeObjectUrl;
            previewImg.hidden = false;
        } else {
            previewImg.hidden = true;
            previewImg.removeAttribute("src");
            previewVideo.src = activeObjectUrl;
            previewVideo.hidden = false;
        }
    }

    if (fileInput) {
        fileInput.addEventListener("change", function () {
            const selected = fileInput.files && fileInput.files[0];
            updatePreview(selected || null);
        });
    }

    if (dropZone && fileInput) {
        ["dragenter", "dragover"].forEach(function (evt) {
            dropZone.addEventListener(evt, function (e) {
                e.preventDefault();
                dropZone.classList.add("drag-over");
            });
        });

        ["dragleave", "drop"].forEach(function (evt) {
            dropZone.addEventListener(evt, function (e) {
                e.preventDefault();
                dropZone.classList.remove("drag-over");
            });
        });

        dropZone.addEventListener("drop", function (e) {
            if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length > 0) {
                fileInput.files = e.dataTransfer.files;
                updatePreview(e.dataTransfer.files[0]);
            }
        });
    }

    if (confInput && confValue) {
        confInput.addEventListener("input", function () {
            confValue.textContent = Number(confInput.value).toFixed(2);
        });
    }

    if (iouInput && iouValue) {
        iouInput.addEventListener("input", function () {
            iouValue.textContent = Number(iouInput.value).toFixed(2);
        });
    }

    form.addEventListener("submit", function () {
        if (submitBtn) {
            submitBtn.disabled = true;
            submitBtn.textContent = runningLabel;
        }
    });

    window.addEventListener("beforeunload", revokePreviewUrl);
})();
