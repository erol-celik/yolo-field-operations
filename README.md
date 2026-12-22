# YOLO Field Operations

**[English](#english)** · **[Türkçe](#türkçe)**

A local Flask web app that runs YOLOv8 on field photos and short videos to look for cracks, rust and missing parts.

## English

![Upload page with the model status, thresholds and limits](docs/images/home-en.png)

> The app, upload checks, video sampling and tests are done. Trained weights and sample field media are **not** included: you need your own YOLOv8 `.pt` file to get detections.

### What it does

- **Images:** checks JPEG/PNG uploads, scales them down to `1920×1080` if needed, and shows the original and the marked copy with a table of classes, confidence and boxes. Uploads are not kept: images stay in memory, and a video is written to a temporary file that is deleted after processing.
- **Short videos:** samples up to `90` frames from an MP4 of at most `30` seconds and shows a timestamped summary with sample frames.
- **Clear model status:** says so when no model is set or the `.pt` file is missing. It never shows a missing model as "no detections" and never downloads weights by itself.
- **Sample gallery:** lists the entries of `data/manifest.json` after checking their source, license and evaluation status. It is empty for now.
- **Turkish and English interface**, and `GET /health` returns the model status and limits as JSON.

### Setup

You need Python 3.12.

```powershell
git clone https://github.com/erol-celik/yolo-field-operations.git
cd yolo-field-operations
py -3.12 -m venv .venv                # Linux/macOS: python3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e . --no-build-isolation --no-deps
```

### Run

```powershell
python -m yolo_field_ops                                    # without a model: interface and upload checks only
python -m yolo_field_ops --model weights/your_model.pt      # with your own weights
```

Open `http://127.0.0.1:5000`. The model path can also come from `YOLO_FIELD_MODEL`; the other settings are listed in `.env.example`.

### Limits

| | |
|---|---|
| Images | JPEG, PNG, up to 10 MB |
| Video | MP4, up to 50 MB and 30 seconds |
| Processing size | up to 1920×1080 |
| Default thresholds | confidence `0.25`, IOU `0.45` |

There is no live camera, screen capture, RTSP or cloud support.

### Tests

```powershell
pytest -q
ruff check src tests
```

For study and demonstration only; it is not a certified inspection tool, so do not rely on it for safety decisions. All rights reserved.

---

## Türkçe

Saha fotoğraflarında ve kısa videolarda çatlak, pas ve eksik parça aramak için YOLOv8 çalıştıran yerel bir Flask web uygulaması.

![Model durumu, eşikler ve sınırların göründüğü yükleme sayfası](docs/images/home-tr.png)

> Uygulama, yükleme denetimleri, video örnekleme ve testler tamam. Eğitilmiş ağırlık ve örnek saha görüntüsü depoda **yok**: tespit için kendi YOLOv8 `.pt` dosyan gerekir.

### Ne yapıyor

- **Görseller:** yüklenen JPEG/PNG dosyasını denetler, gerekirse `1920×1080` boyutuna küçültür; özgün ve işaretli kopyayı sınıf, güven ve kutu tablosuyla gösterir. Yüklenenler saklanmaz: görseller bellekte işlenir, video geçici bir dosyaya yazılır ve iş bitince silinir.
- **Kısa videolar:** en fazla `30` saniyelik MP4'ten en çok `90` kare örnekler, zaman damgalı özet ve örnek kareler gösterir.
- **Açık model durumu:** model ayarlı değilse ya da `.pt` dosyası yoksa bunu söyler. Eksik modeli "tespit yok" gibi göstermez, kendiliğinden ağırlık indirmez.
- **Örnek galerisi:** `data/manifest.json` kayıtlarını kaynak, lisans ve değerlendirme durumunu denetleyerek listeler. Şu an boş.
- **Türkçe ve İngilizce arayüz**; `GET /health` model durumunu ve sınırları JSON olarak verir.

### Kurulum

Python 3.12 gerekir.

```powershell
git clone https://github.com/erol-celik/yolo-field-operations.git
cd yolo-field-operations
py -3.12 -m venv .venv                # Linux/macOS: python3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e . --no-build-isolation --no-deps
```

### Çalıştırma

```powershell
python -m yolo_field_ops                                    # modelsiz: yalnız arayüz ve yükleme denetimleri
python -m yolo_field_ops --model weights/your_model.pt      # kendi ağırlığınla
```

`http://127.0.0.1:5000` adresini aç. Model yolu `YOLO_FIELD_MODEL` değişkeninden de okunur; öteki ayarlar `.env.example` içinde.

### Sınırlar

| | |
|---|---|
| Görsel | JPEG, PNG, en fazla 10 MB |
| Video | MP4, en fazla 50 MB ve 30 saniye |
| İşleme boyutu | en fazla 1920×1080 |
| Varsayılan eşikler | güven `0.25`, IOU `0.45` |

Canlı kamera, ekran yakalama, RTSP ve bulut desteği yok.

### Testler

```powershell
pytest -q
ruff check src tests
```

Yalnız eğitim ve gösterim içindir; onaylı bir denetim aracı değildir, güvenlik kararlarında tek başına kullanma. Tüm hakları saklıdır.
