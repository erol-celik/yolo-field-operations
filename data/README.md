# Data Provenance and Evaluation Governance / Veri Kaynağı ve Değerlendirme Yönetişimi

---

## Türkçe

Bu klasör, yerel demo arayüzü için onaylı örnek galeri üst verisini (`manifest.json`) ve veri yönetişim kurallarını içerir. Ham veri kümeleri, kullanıcı yüklemeleri ve model ağırlıkları Git deposuna **eklenmez** (`.gitignore` tarafından dışarıda tutulur).

### Zorunlu Üst Veri Alanları

`data/manifest.json` içine eklenecek her örnek kayıt aşağıdaki alanları taşımalıdır:

- `id`: Benzersiz tanımlayıcı (harf/rakam/`-`/`_`)
- `title_tr` / `title_en`: Türkçe ve İngilizce açıklayıcı başlık (sertifika veya kesin sonuç iddiası içeremez)
- `media_type`: `"image"` veya `"video"`
- `relative_path`: `data/` dizinine göreli dosya yolu (`..` içeremez)
- `source`: Verinin alındığı kaynak (ekip çekimi veya açık veri kümesi adı)
- `license`: Kaynağın açık lisans bilgisi (ör. `CC-BY-4.0`, `MIT`)
- `evaluation_status`: İzin verilen durumlardan biri (`demo_only`, `validation_split`, `independent_field_eval`, `unverified_sample`)
- `group_id`: Aynı nesne/sahne/videodan gelen karelerin eğitim ve test kümelerine sızmasını önleyen grup kimliği
- `acquisition_date` / `capture_conditions`: Çekim tarihi ve ortam koşulları (isteğe bağlı ama önerilir)
- `approved`: Galeriye açılması için `true` olmalıdır

### Değerlendirme ve Ezberleme (Memorization) Kontrolleri

1. Eğitim (`train`), doğrulama (`val`) ve kilitli test (`test`) kümelerini kesinlikle ayırın.
2. Videoları kare düzeyinde değil, **video/kaynak düzeyinde** bölün.
3. Benzer görselleri veya aynı nesneye ait çekimleri aynı `group_id` altında tutarak bölünmeler arası veri sızıntısını önleyin.
4. Saha genellemesi iddiasından önce, halka açık veri kümeleri dışında çekilmiş en az bir bağımsız saha görsel kümesi üzerinde değerlendirme yapın.
5. Tek bir karma skor yerine sınıf bazında `precision`, `recall`, `mAP50`, `mAP50-95`, yanlış pozitif (FP) ve yanlış negatif (FN) örnek sayılarını raporlayın.

---

## English

This directory holds curated sample gallery metadata (`manifest.json`) and dataset governance rules for the local demo application. Raw datasets, uploaded user media, and model weights are **not** committed to Git (excluded via `.gitignore`).

### Required Metadata Fields

Every sample entry added to `data/manifest.json` must provide:

- `id`: Unique identifier (alphanumeric, `-`, `_`)
- `title_tr` / `title_en`: Turkish and English titles (must not claim certification or definitive results)
- `media_type`: `"image"` or `"video"`
- `relative_path`: Path relative to `data/` (parent traversal `..` is rejected)
- `source`: Provenance source (team field capture or public dataset name)
- `license`: Explicit source license (e.g., `CC-BY-4.0`, `MIT`)
- `evaluation_status`: One of `demo_only`, `validation_split`, `independent_field_eval`, `unverified_sample`
- `group_id`: Object/scene/video group ID preventing train/test leakage
- `acquisition_date` / `capture_conditions`: Capture date and lighting/environment notes (recommended)
- `approved`: Must be `true` to appear in the UI gallery

### Evaluation and Memorization Controls

1. Keep `train`, `val`, and a locked `test` split strictly separate.
2. Split videos at the **video/source level**, never at the frame level.
3. Assign a shared `group_id` to related captures or burst frames so they never cross train and test splits.
4. Evaluate on at least one independent set captured outside public training datasets before claiming field-like generalization.
5. Report per-class `precision`, `recall`, `mAP50`, `mAP50-95`, class counts, and false-positive / false-negative examples rather than a single blended score.
