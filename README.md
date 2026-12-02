# YOLO Field Operations

Local-first Flask inspection demo for detecting cracks, rust, and missing parts in images and short videos with YOLOv8.

---

## Türkçe

Sahada çekilen görsellerde ve kısa videolarda çatlak, pas ve eksik parça tespiti için yerel çalışan YOLOv8 + Flask tabanlı demo uygulaması.

### Uygulanan Özellikler

- **İki dilli web arayüzü (`TR | EN`):** Varsayılan olarak Türkçe açılır; üst menüden tek tıkla İngilizceye geçilebilir.
- **Görsel inceleme:** JPEG/PNG yüklemelerini doğrular, gerekirse en fazla `1920×1080` çözünürlüğe ölçekler, orijinal ve işaretli (annotated) önizlemeleri sınıf/güven/kutu tablosuyla birlikte diske kullanıcı dosyası bırakmadan gösterir.
- **Sınırlı kısa video incelemesi:** MP4 videoları OpenCV ile okur, en fazla `30` saniye ve `90` örnek kare sınırını uygular, zaman damgalı özet tablosu ve temsili işaretli kareler üretir.
- **Dürüst model ve sonuç durumları:** Model yapılandırılmadığında veya yerel `.pt` dosyası bulunamadığında bunu açıkça bildirir (eksik ağırlığı asla boş tespit olarak göstermez ve internetten otomatik ağırlık indirmez). Geçerli çalıştırmada tespit çıkmaması ayrı bir başarılı "Tespit Bulunamadı" durumu olarak sunulur.
- **Örnek galeri yönetişimi:** `data/manifest.json` ve `data/README.md` üzerinden kaynak, lisans, grup kimliği ve değerlendirme durumu doğrulaması yapar; onaylı medya eklenene kadar boş galeri durumunu gösterir.
- **Durum uç noktası:** `GET /health` ile model durumu ve aktif sınırlar JSON olarak sorgulanabilir.

### Gereksinimler

- Python 3.12
- Git

### Kurulum (Windows / PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
pip install -e . --no-build-isolation --no-deps
```

VS Code, `.venv` ortamını varsayılan yorumlayıcı olarak kullanır. CUDA/GPU'ya özel PyTorch kurulumu, hedef donanım netleştiğinde belirlenecektir.

### Yerel Uygulamayı Çalıştırma

Model ağırlığı olmadan arayüzü ve doğrulama akışını incelemek için:

```powershell
python -m yolo_field_ops --host 127.0.0.1 --port 5000
```

Yerel bir YOLOv8 `.pt` ağırlık dosyasıyla çıkarım çalıştırmak için `--model` parametresini veya `YOLO_FIELD_MODEL` ortam değişkenini kullanın:

```powershell
python -m yolo_field_ops --host 127.0.0.1 --port 5000 --model weights\your_model.pt
```

```powershell
$env:YOLO_FIELD_MODEL = "weights\your_model.pt"
python -m yolo_field_ops
```

Tarayıcıdan `http://127.0.0.1:5000` adresini açın. İsteğe bağlı ortam değişkenleri `.env.example` dosyasında listelenmiştir (`YOLO_FIELD_CONF`, `YOLO_FIELD_IOU`, `YOLO_FIELD_HOST`, `YOLO_FIELD_PORT`).

### Desteklenen Girdiler ve Sınırlar

- **Görsel:** JPEG (`.jpg`, `.jpeg`), PNG (`.png`) — en fazla **10 MB**
- **Video:** MP4 (`.mp4`) — en fazla **50 MB**, **30 saniye**
- **İşleme çözünürlüğü:** En fazla **1920×1080** (daha büyük girdiler orantılı küçültülür)
- **Video örnekleme:** En fazla **90 kare**
- **Varsayılan eşikler:** Güven (`conf`) `0.25`, IOU `0.45` (ortam değişkeni, CLI veya arayüz üzerinden ayarlanabilir)

### Test ve Kod Kalitesi

```powershell
pytest -q
ruff check src tests
python -m pip check
```

### Sınırlamalar ve Kapsam Dışı Öğeler

- Canlı web kamerası, ekran yakalama, RTSP/CCTV akışı, Google Photos entegrasyonu veya bulut dağıtımı içermez.
- Depoda eğitilmiş kusur modeli ağırlığı veya onaylı saha örnek medyası yer almaz; veri kümeleri ve `.pt` dosyaları `.gitignore` ile dışarıda tutulur.

### Ekip Geliştirme

1. Depoyu klonlayıp yukarıdaki ortam kurulumunu tamamlayın.
2. Değişiklikleri ayrı bir özellik dalında geliştirin.
3. Veri kümelerini, model ağırlıklarını, yüklenen medyaları ve yerel ayarları Git'e eklemeyin.
4. Örnek medya ve değerlendirme kuralları için `data/README.md` dosyasını izleyin.

**Mevcut durum:** Yerel Flask demo uygulaması, yükleme doğrulaması, YOLO predictor sözleşmesi, sınırlı video örnekleme, örnek galeri yönetişimi ve otomatik test paketi uygulanmış ve doğrulanmıştır. Eğitilmiş kusur ağırlıkları ve onaylı örnek saha medyası ayrı değerlendirme sürecinden sonra eklenecektir.

**Uyarı:** Bu proje eğitim ve demo amaçlıdır; resmî veya sertifikalı bir denetim aracı değildir. Tespit sonuçlarının doğruluğu garanti edilmez ve uyumluluk kanıtı yerine geçmez. Güvenlik açısından kritik değerlendirmelerde tek başına kullanılmamalıdır. Proje "olduğu gibi" sunulur; kullanım riski kullanıcıya aittir.

---

## English

A local-first YOLOv8 + Flask demonstration web application for inspecting cracks, rust, and missing parts in uploaded field images and short videos.

### Implemented Features

- **Bilingual web UI (`TR | EN`):** Opens in Turkish by default with a top-bar switcher to English.
- **Image inspection:** Validates JPEG/PNG uploads, scales inputs down to at most `1920×1080` when needed, and renders original and annotated previews with class, confidence, and bounding-box tables without persisting user uploads to disk.
- **Bounded short-video inspection:** Decodes MP4 files with OpenCV, enforces a `30`-second duration cap and `90`-frame sampling ceiling, and produces a timestamped summary plus representative annotated frames.
- **Honest model and result states:** Clearly reports when no model is configured or the local `.pt` file is missing (never disguising missing weights as empty detections and never auto-downloading weights from the internet). A valid run with zero detections renders an explicit "No detections found" success state.
- **Sample gallery governance:** Enforces source, license, group ID, and evaluation-status metadata in `data/manifest.json` (documented in `data/README.md`), displaying an empty gallery state until approved samples are added.
- **Health endpoint:** `GET /health` returns JSON with model configuration state and active limits.

### Requirements

- Python 3.12
- Git

### Setup (Windows / PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
pip install -e . --no-build-isolation --no-deps
```

VS Code uses `.venv` as the default interpreter. CUDA/GPU-specific PyTorch installation will be decided once the target hardware is known.

### Running the Local Demo

To inspect the UI and upload validation flow without a model file:

```powershell
python -m yolo_field_ops --host 127.0.0.1 --port 5000
```

To run inference with a local YOLOv8 `.pt` weights file, pass `--model` or set `YOLO_FIELD_MODEL`:

```powershell
python -m yolo_field_ops --host 127.0.0.1 --port 5000 --model weights\your_model.pt
```

```powershell
$env:YOLO_FIELD_MODEL = "weights\your_model.pt"
python -m yolo_field_ops
```

Open `http://127.0.0.1:5000` in your browser. Optional environment variables are documented in `.env.example` (`YOLO_FIELD_CONF`, `YOLO_FIELD_IOU`, `YOLO_FIELD_HOST`, `YOLO_FIELD_PORT`).

### Supported Inputs and Limits

- **Images:** JPEG (`.jpg`, `.jpeg`), PNG (`.png`) — up to **10 MB**
- **Video:** MP4 (`.mp4`) — up to **50 MB**, **30 seconds**
- **Processing resolution:** Up to **1920×1080** (larger inputs are proportionally downscaled)
- **Video sampling:** At most **90 frames**
- **Default thresholds:** Confidence (`conf`) `0.25`, IOU `0.45` (configurable via environment variables, CLI flags, or UI controls)

### Testing and Quality Checks

```powershell
pytest -q
ruff check src tests
python -m pip check
```

### Limitations and Non-Goals

- No live webcam, browser screen capture, RTSP/CCTV ingestion, Google Photos integration, or cloud deployment.
- No trained defect model weights or curated field media are bundled in this repository; datasets and `.pt` files are excluded via `.gitignore`.

### Team Development

1. Clone the repository and complete the environment setup above.
2. Make changes on a separate feature branch.
3. Do not commit datasets, model weights, uploaded media, or local settings.
4. Follow `data/README.md` before registering curated samples or reporting evaluation results.

**Current status:** The local Flask demo application, upload validation, YOLO predictor contract, bounded video sampling, sample gallery governance, and automated test suite are implemented and verified. Trained defect weights and approved field samples will be added only after a separate dataset and evaluation process.

**Disclaimer:** This project is for educational and demonstration purposes; it is not an official or certified inspection tool. Detection accuracy is not guaranteed and outputs do not constitute compliance evidence. Do not rely on it alone for safety-critical assessments. The project is provided "as is"; use it at your own risk.
